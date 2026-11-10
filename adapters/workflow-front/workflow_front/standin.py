"""What a front keeps for its stack between renders.

A workflow server that runs only while work is queued for it cannot answer
for itself the rest of the time, so three things are kept on its behalf,
under this front's own state directory:

* **a snapshot** of the routes a client asks that only the server knows —
  what it has installed — taken beside each batch, every time it comes up;
* **held uploads**: a file a client sends while the stack is stopped waits
  here and is replayed to the stack when it next comes up, before any prompt
  runs;
* **copies of outputs**: each finished prompt's files, fetched through the
  stack's own `/view` before the result is handed on, because once the stack
  stops this copy is the only one a client can reach.

The stack's own directories are never read — a private stack's files are its
tenant's. Everything here is mode 0700, and a job's copies go when vramux
forgets the job.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlencode

import aiohttp

log = logging.getLogger("workflow_front.standin")

# What a client asks for that only the server knows, kept from each run.
# `/models` lists folders; each folder's own list is taken after it.
SNAPSHOT_ROUTES = ("/system_stats", "/object_info", "/embeddings", "/extensions", "/models",
                   "/node_replacements")

# Per request to the stack: a stall of this long between bytes is an error.
# No total — an output is as large as it is — so a slow, live transfer is
# never cut off, and a dead one is.
_SOCK_READ = 60.0


def _stack_timeout(sock_read: float = _SOCK_READ) -> aiohttp.ClientTimeout:
    return aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=sock_read)


# The most a flip waits, under the render hold and before its first prompt,
# for held uploads to reach the stack. A chat request parked behind the hold
# is waiting through it.
UPLOAD_BOUND = 30.0

# How long a snapshot still being taken when the batch ends may finish
# before the stack is stopped under it. The snapshot runs beside the batch,
# never ahead of it. vramux waits a little longer than this for the answer
# to its stop notice.
SNAPSHOT_GRACE = 5.0

# Held uploads: how long one waits for a flip that never comes, and the most
# held at once across every fronted entry. Past the cap an upload is refused
# (413) rather than fill the state directory.
UPLOAD_TTL_S = 24 * 3600.0
UPLOAD_CAP_BYTES = 1 << 30

# Tries per output copy, and the wait between them.
_COPY_ATTEMPTS = 3
_COPY_RETRY_S = 2.0

def default_standin_dir() -> Path:
    override = os.environ.get("VRAMUX_STANDIN_DIR")
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state")
    return Path(base) / "vramux" / "standin"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name) or "_"


def _private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path, 0o700)
    return path


def _open_private(path: Path):
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb")


class _CopyFailed(Exception):
    pass


def _write_private(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def _plain_name(name: str) -> bool:
    return bool(name) and "/" not in name and "\\" not in name and name not in (".", "..")


def _plain_subfolder(sub: str) -> bool:
    return all(part not in ("..",) for part in sub.replace("\\", "/").split("/")) and not sub.startswith("/")


def outputs_of(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every file a finished prompt wrote, with the URL that fetches it.

    The history lists outputs per node, keyed by kind (images, gifs, ...);
    anything with a filename is a file. `view` is the stack's own relative
    URL.
    """
    rows = []
    for node, out in (entry.get("outputs") or {}).items():
        if not isinstance(out, dict):
            continue
        for kind, items in out.items():
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict) or not item.get("filename"):
                    continue
                query = urlencode({
                    "filename": item["filename"],
                    "subfolder": item.get("subfolder", ""),
                    "type": item.get("type", "output"),
                })
                rows.append({
                    "node": str(node), "kind": kind,
                    "filename": item["filename"],
                    "subfolder": item.get("subfolder", ""),
                    "type": item.get("type", "output"),
                    "view": f"/view?{query}",
                })
    return rows


def without_outputs(entry: Dict[str, Any], missing: List[Dict[str, Any]],
                    prompt_id: Optional[str]) -> Dict[str, Any]:
    """A history entry less the outputs that could not be kept, with a status
    message naming them, where a polling client already reads."""
    gone = {(r["filename"], r["subfolder"], r["type"]) for r in missing}
    outputs: Dict[str, Any] = {}
    for node, out in (entry.get("outputs") or {}).items():
        if not isinstance(out, dict):
            outputs[node] = out
            continue
        kept = {}
        for kind, items in out.items():
            if isinstance(items, list):
                items = [i for i in items if not (
                    isinstance(i, dict) and (i.get("filename"), i.get("subfolder", ""),
                                             i.get("type", "output")) in gone)]
            kept[kind] = items
        outputs[node] = kept
    status = dict(entry.get("status") or {})
    status["messages"] = list(status.get("messages") or []) + [["vramux_outputs_missing", {
        "prompt_id": prompt_id,
        "files": [{"filename": r["filename"], "subfolder": r["subfolder"], "type": r["type"]}
                  for r in missing],
        "message": "the workflow finished, but vramux could not keep a copy of these "
                   "outputs before the stack stopped; they are not served here",
    }]]
    return {**entry, "outputs": outputs, "status": status}


class StandIn:
    """What fronted entries keep between flips: snapshots, held uploads, and
    copies of outputs. A front tells it when its stack comes up, hands it
    each finished prompt, and reads from it the rest of the time."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._snapshots: Dict[str, Optional[dict]] = {}
        self._session: Optional[aiohttp.ClientSession] = None
        self._snapshotting: Dict[str, asyncio.Task] = {}
        self._background: set = set()
        if self.root.is_dir():
            self._expire_uploads()

    # ---- lifecycle ------------------------------------------------------------

    def session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            # No total timeout — a proxied download is as long as it is — but
            # a read timeout, so a wedged stack is an error, not a hang.
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=300),
                # Every client's requests to the stack share this session: a
                # cookie the stack set for one must not go with the next's.
                cookie_jar=aiohttp.DummyCookieJar(),
            )
        return self._session

    async def close(self) -> None:
        for task in list(self._snapshotting.values()):
            task.cancel()
        await asyncio.gather(*self._snapshotting.values(), return_exceptions=True)
        self._snapshotting.clear()
        if self._session is not None:
            await self._session.close()
            self._session = None

    def _dir(self, tag: str, *parts: str) -> Path:
        _private_dir(self.root)
        path = _private_dir(self.root / _safe(tag))
        for part in parts:
            path = _private_dir(path / part)
        return path

    # ---- as the stack comes and goes ------------------------------------------

    async def stack_up(self, tag: str, base: str) -> None:
        """The stack has just come up for a render. Held uploads go first,
        bounded by `UPLOAD_BOUND`; the snapshot is taken beside the batch.
        Never raises: what fails is logged, and the render goes ahead."""
        try:
            await asyncio.wait_for(self._replay_uploads(tag, base), timeout=UPLOAD_BOUND)
        except asyncio.TimeoutError:
            log.warning("%s: held uploads not all replayed within %.0fs; the rest wait for "
                        "the next flip", tag, UPLOAD_BOUND)
        except Exception:
            log.exception("%s: replaying held uploads failed", tag)
        stale = self._snapshotting.pop(tag, None)
        if stale is not None and not stale.done():
            stale.cancel()
        self._snapshotting[tag] = asyncio.create_task(self._snapshot_quietly(tag, base))

    async def stack_down(self, tag: str) -> None:
        """The batch is over: give a snapshot in progress `SNAPSHOT_GRACE`,
        then stop waiting for it. What it got by then is kept."""
        task = self._snapshotting.pop(tag, None)
        if task is None or task.done():
            return
        done, _ = await asyncio.wait({task}, timeout=SNAPSHOT_GRACE)
        if not done:
            log.info("%s: snapshot not finished when the batch ended; keeping what it got",
                     tag)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _snapshot_quietly(self, tag: str, base: str) -> None:
        try:
            await self._take_snapshot(tag, base)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("%s: taking a snapshot failed", tag)

    async def keep_outputs(self, tag: str, base: str, job_id: str, index_in_job: int,
                           rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Copy a finished prompt's outputs out through the stack's `/view`.

        `rows` is `outputs_of` its history entry; the copies are filed under
        the job vramux ran it as, so they go when that job is forgotten.
        Returns the rows that could not be kept, after retries. Never raises
        for a copy that failed — the stack finished the render, and a full
        disk here must not turn it into a failed job.
        """
        if not rows:
            return []
        try:
            dest = self._dir(tag, "outputs", _safe(job_id))
        except OSError as exc:
            log.error("%s: cannot keep outputs of job %s: %s", tag, job_id, exc)
            return rows
        index = self._read_index(dest)
        failed = []
        for n, row in enumerate(rows):
            name = f"{index_in_job}-{n}"
            for attempt in range(1, _COPY_ATTEMPTS + 1):
                try:
                    ctype = await self._copy(base + row["view"], dest / name)
                    break
                except (aiohttp.ClientError, asyncio.TimeoutError, OSError, _CopyFailed) as exc:
                    log.warning("%s: copying %s failed (attempt %d of %d): %s", tag,
                                row["filename"], attempt, _COPY_ATTEMPTS, exc)
                    if attempt < _COPY_ATTEMPTS:
                        await asyncio.sleep(_COPY_RETRY_S)
            else:
                failed.append(row)
                continue
            index = [r for r in index if r["file"] != name]
            index.append({
                "filename": row["filename"], "subfolder": row["subfolder"],
                "type": row["type"], "file": name, "content_type": ctype,
            })
        try:
            await asyncio.to_thread(_write_private, dest / "index.json", json.dumps(index).encode())
        except OSError as exc:
            log.error("%s: cannot record the outputs of job %s: %s", tag, job_id, exc)
            return rows
        return failed

    async def _copy(self, url: str, path: Path) -> str:
        """Stream one file to disk, never whole in memory. Its content type."""
        tmp = path.with_name(path.name + ".part")
        try:
            async with self.session().get(url, timeout=_stack_timeout()) as resp:
                if resp.status != 200:
                    raise _CopyFailed(f"the stack answered {resp.status}")
                fh = await asyncio.to_thread(_open_private, tmp)
                try:
                    async for chunk in resp.content.iter_chunked(1 << 20):
                        await asyncio.to_thread(fh.write, chunk)
                finally:
                    await asyncio.to_thread(fh.close)
                ctype = resp.headers.get("Content-Type", "application/octet-stream")
            await asyncio.to_thread(os.replace, tmp, path)
            return ctype
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise

    def forget_job(self, tag: str, job_id: str) -> None:
        """Drop a forgotten job's copies, off the event loop when there is one:
        a job's outputs can be a lot of files."""
        self._forget(self.root / _safe(tag) / "outputs" / _safe(job_id))

    def _forget(self, path: Path) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            shutil.rmtree(path, ignore_errors=True)
            return
        task = loop.create_task(asyncio.to_thread(shutil.rmtree, path, True))
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def sweep(self, kept: Iterable[str], asked: float) -> int:
        """Drop the copies of every job vramux no longer keeps, whichever
        entry it ran on.

        `kept` is the ids of the jobs it does keep, as it listed them at wall
        time `asked`. A copy filed since then belongs to a job that listing
        could not have named yet, and is left alone. Returns how many jobs'
        copies went."""
        if not self.root.is_dir():
            return 0
        kept = {_safe(job_id) for job_id in kept}
        dropped = 0
        for outputs in self.root.glob("*/outputs"):
            try:
                job_dirs = list(outputs.iterdir())
            except OSError as exc:
                log.warning("cannot list %s: %s", outputs, exc)
                continue
            for job_dir in job_dirs:
                if job_dir.name in kept:
                    continue
                try:
                    if job_dir.stat().st_mtime >= asked:
                        continue
                except OSError:
                    continue
                self._forget(job_dir)
                dropped += 1
        return dropped

    # ---- snapshots ------------------------------------------------------------

    async def _take_snapshot(self, tag: str, base: str) -> None:
        routes: Dict[str, Any] = {}
        try:
            for route in SNAPSHOT_ROUTES:
                body = await self._get_json(base + route)
                if body is not None:
                    routes[route] = body
            folders = routes.get("/models")
            if isinstance(folders, list):
                for folder in folders:
                    if isinstance(folder, str) and _plain_name(folder):
                        body = await self._get_json(f"{base}/models/{folder}")
                        if body is not None:
                            routes[f"/models/{folder}"] = body
        finally:
            # Cut short or not, what answered is kept.
            self._keep_snapshot(tag, routes)

    def _keep_snapshot(self, tag: str, routes: Dict[str, Any]) -> None:
        if not routes:
            return
        previous = self.snapshot(tag) or {"routes": {}}
        # A route that did not answer this time keeps its last answer.
        snap = {"taken": time.time(), "routes": {**previous["routes"], **routes}}
        self._snapshots[tag] = snap
        try:
            _write_private(self._dir(tag) / "snapshot.json", json.dumps(snap).encode())
        except OSError as exc:
            log.warning("%s: snapshot not written: %s", tag, exc)
        log.info("%s: snapshot taken (%d route(s))", tag, len(routes))

    async def _get_json(self, url: str) -> Any:
        try:
            async with self.session().get(
                url, timeout=_stack_timeout(),
            ) as resp:
                if resp.status != 200:
                    return None
                return await resp.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            return None

    def snapshot(self, tag: str) -> Optional[dict]:
        if tag not in self._snapshots:
            snap = None
            try:
                snap = json.loads((self.root / _safe(tag) / "snapshot.json").read_text())
                if not isinstance(snap, dict) or not isinstance(snap.get("routes"), dict):
                    snap = None
            except (OSError, ValueError):
                snap = None
            self._snapshots[tag] = snap
        return self._snapshots[tag]

    # ---- uploads --------------------------------------------------------------

    def _expire_uploads(self) -> int:
        """Drop uploads held past `UPLOAD_TTL_S`. Returns the bytes still held."""
        now = time.time_ns()
        total = 0
        for held in self.root.glob("*/uploads/*"):
            try:
                age = (now - int(held.name)) / 1e9
            except ValueError:
                age = UPLOAD_TTL_S + 1
            if age > UPLOAD_TTL_S:
                log.info("dropping held upload %s: no flip came for it in %.0fh",
                         held.name, UPLOAD_TTL_S / 3600)
                shutil.rmtree(held, ignore_errors=True)
                continue
            try:
                total += (held / "data").stat().st_size
            except OSError:
                pass
        return total

    def hold_upload(self, tag: str, kind: str, filename: str, content_type: str,
                    data: bytes, fields: Dict[str, str]) -> bool:
        """Keep an upload for the next flip. False if the cap is reached."""
        if self.root.is_dir() and self._expire_uploads() + len(data) > UPLOAD_CAP_BYTES:
            log.warning("%s: refusing upload %s: %d bytes are already held", tag, filename,
                        UPLOAD_CAP_BYTES)
            return False
        seq = f"{time.time_ns()}"
        held = self._dir(tag, "uploads", seq)
        _write_private(held / "data", data)
        _write_private(held / "meta.json", json.dumps({
            "kind": kind, "filename": filename, "content_type": content_type, "fields": fields,
        }).encode())
        log.info("%s: holding upload %s until the stack next runs", tag, filename)
        return True

    def held_uploads(self, tag: str) -> List[Tuple[Path, dict]]:
        root = self.root / _safe(tag) / "uploads"
        if not root.is_dir():
            return []
        out = []
        for held in sorted(root.iterdir()):
            try:
                out.append((held, json.loads((held / "meta.json").read_text())))
            except (OSError, ValueError):
                continue
        return out

    async def send_upload(self, base: str, meta: dict, data: bytes) -> Tuple[int, bytes, str]:
        """POST one upload to the stack as a client would. (status, body, type)."""
        form = aiohttp.FormData()
        form.add_field("image", data, filename=meta["filename"],
                       content_type=meta.get("content_type") or "application/octet-stream")
        for key, value in (meta.get("fields") or {}).items():
            form.add_field(key, value)
        async with self.session().post(
            f"{base}/upload/{meta['kind']}", data=form,
            timeout=_stack_timeout(),
        ) as resp:
            return resp.status, await resp.read(), resp.headers.get("Content-Type", "application/json")

    async def _replay_uploads(self, tag: str, base: str) -> None:
        for held, meta in self.held_uploads(tag):
            data = (held / "data").read_bytes()
            try:
                status, body, _ = await self.send_upload(base, meta, data)
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                log.warning("%s: upload %s not replayed: %s", tag, meta["filename"], exc)
                continue
            if status != 200:
                log.warning("%s: upload %s refused by the stack (%d): %s — dropped",
                            tag, meta["filename"], status, body[:200])
            else:
                log.info("%s: upload %s replayed", tag, meta["filename"])
            shutil.rmtree(held, ignore_errors=True)

    # ---- files a client may view ----------------------------------------------

    def find_file(self, tag: str, filename: str, subfolder: str, kind: str,
                  kept: Iterable[str]) -> Optional[Tuple[Path, str]]:
        """The copy of an output, or a held upload. Newest wins. `kept` is
        the ids of the jobs vramux still keeps: no other job's copy is
        served."""
        if kind == "input":
            for held, meta in reversed(self.held_uploads(tag)):
                if (meta["filename"] == filename
                        and (meta.get("fields") or {}).get("subfolder", "") == subfolder):
                    return held / "data", meta.get("content_type") or "application/octet-stream"
        root = self.root / _safe(tag) / "outputs"
        if not root.is_dir():
            return None
        kept = {_safe(job_id) for job_id in kept}

        def age(path: Path) -> float:
            try:
                return path.stat().st_mtime
            except OSError:  # removed while we looked
                return 0.0

        found = None
        for job_dir in sorted(root.iterdir(), key=age):
            # A forgotten job's copies are gone the moment vramux forgets
            # it, whenever the removal on disk lands.
            if job_dir.name not in kept:
                continue
            for row in self._read_index(job_dir):
                if (row["filename"], row["subfolder"], row["type"]) == (filename, subfolder, kind):
                    found = (job_dir / row["file"], row["content_type"])
        return found

    @staticmethod
    def _read_index(job_dir: Path) -> List[dict]:
        try:
            rows = json.loads((job_dir / "index.json").read_text())
            return rows if isinstance(rows, list) else []
        except (OSError, ValueError):
            return []

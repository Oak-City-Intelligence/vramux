"""A workflow server's API, answered by vramux while the server is stopped.

An agent that drives an image stack polls it: is it ready, what nodes and
models does it have, where is my prompt, is it done. Every one of those
calls used to either move the card (through `/m/`) or find nothing there (the
stack's own port, stopped). An agent cannot be taught not to ask, so vramux
answers instead — on a front port per entry (`front_port:`), at root paths,
looking like the server itself:

* **stack running** (the scheduler flipped the card to it): requests are
  proxied verbatim, websockets included. Nothing is counted in flight: the
  scheduler alone decides when the stack stops, and a browser's open socket
  must not hold the card for ever. A proxied request cut off by the stop
  falls back to the answers below where it can.
* **stack stopped**: answered from what vramux holds, and nothing starts —
  `system_stats`, `object_info`, `models`, `embeddings`, `extensions` from the
  snapshot taken the last time it ran; `queue` and `history` from the job
  store; `view` from vramux's own copy of each job's outputs, fetched before
  the flip back; `upload/image` and `upload/mask` held, and replayed to the
  stack on the next flip before any prompt runs. Anything else is 503 with
  `Retry-After`.
* `POST /prompt`, either way, is a render job on the existing scheduler. The
  prompt id is minted here (or the client's own is kept), answered at once,
  and sent to the stack with the prompt, so the id the client polls is the
  id the stack's history uses. The stack runs only while work is queued:
  the scheduler stops it after every flip back. A saved graph, as the
  server's editor saves it, is converted to a prompt first (`workflow.py`),
  from the snapshot's node definitions; `POST /workflow/convert` answers the
  converted prompt without queueing it. What the server's validation would
  certainly refuse is refused here at once, in its words (`validate.py`):
  a refusal at the stack costs a swap each way.

Every route is served with and without the `/api` prefix, as the server
itself does. The front checks `allow_uids` on every request, as `/m/` does.

vramux never reads the stack's own directories — a private stack's files are
its tenant's. Its copies live under its own state directory, mode 0700, and
go when the job they belong to is forgotten.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
from aiohttp import web

from .jobs import CANCELLED, DONE, FAILED, PENDING, RUNNING, TERMINAL, Job, JobStore, Workflow
from .peers import describe
from .registry import ModelSpec
from .validate import validate
from .workflow import Refused, convert, is_saved_workflow

log = logging.getLogger("vramux.standin")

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
# never ahead of it.
SNAPSHOT_GRACE = 5.0

# Held uploads: how long one waits for a flip that never comes, and the most
# held at once across every fronted entry. Past the cap an upload is refused
# (413) rather than fill the state directory.
UPLOAD_TTL_S = 24 * 3600.0
UPLOAD_CAP_BYTES = 1 << 30

# Tries per output copy, and the wait between them.
_COPY_ATTEMPTS = 3
_COPY_RETRY_S = 2.0

# Told to a client asking for something only a running stack can answer.
RETRY_AFTER_S = 30

# How often a websocket held open while the stack is stopped looks for it to
# come up, and re-reads the queue it reports.
_WS_POLL = 1.0

# Hop-by-hop headers, and the ones a proxy sets itself.
_PROXY_DROP = frozenset({
    "host", "connection", "keep-alive", "transfer-encoding", "upgrade",
    "proxy-authorization", "proxy-authenticate", "te", "trailer",
    "content-length",
})

_UPLOADS = ("image", "mask")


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


class StandIn:
    """What a fronted entry keeps between flips: snapshots, held uploads, and
    copies of outputs. The scheduler calls `stack_up` and `keep_outputs`;
    the fronts read."""

    def __init__(self, root: Path, store: JobStore) -> None:
        self.root = Path(root)
        self.store = store
        self._snapshots: Dict[str, Optional[dict]] = {}
        self._session: Optional[aiohttp.ClientSession] = None
        self._snapshotting: Dict[str, asyncio.Task] = {}
        self._background: set = set()
        store.on_drop.append(self.forget_job)
        self._sweep()

    # ---- lifecycle ------------------------------------------------------------

    def session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            # No total timeout — a proxied download is as long as it is — but
            # a read timeout, so a wedged stack is an error, not a hang.
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=300),
            )
        return self._session

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    def _dir(self, tag: str, *parts: str) -> Path:
        _private_dir(self.root)
        path = _private_dir(self.root / _safe(tag))
        for part in parts:
            path = _private_dir(path / part)
        return path

    # ---- the scheduler's side -------------------------------------------------

    async def stack_up(self, spec: ModelSpec, base: str) -> None:
        """The stack has just come up for a render. Held uploads go first,
        bounded by `UPLOAD_BOUND`; the snapshot is taken beside the batch.
        Never raises: what fails is logged, and the render goes ahead."""
        try:
            await asyncio.wait_for(self._replay_uploads(spec, base), timeout=UPLOAD_BOUND)
        except asyncio.TimeoutError:
            log.warning("%s: held uploads not all replayed within %.0fs; the rest wait for "
                        "the next flip", spec.tag, UPLOAD_BOUND)
        except Exception:
            log.exception("%s: replaying held uploads failed", spec.tag)
        self._snapshotting[spec.tag] = asyncio.create_task(self._snapshot_quietly(spec, base))

    async def stack_down(self, spec: ModelSpec) -> None:
        """The batch is over: give a snapshot in progress `SNAPSHOT_GRACE`,
        then stop waiting for it. What it got by then is kept."""
        task = self._snapshotting.pop(spec.tag, None)
        if task is None or task.done():
            return
        done, _ = await asyncio.wait({task}, timeout=SNAPSHOT_GRACE)
        if not done:
            log.info("%s: snapshot not finished when the batch ended; keeping what it got",
                     spec.tag)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _snapshot_quietly(self, spec: ModelSpec, base: str) -> None:
        try:
            await self._take_snapshot(spec, base)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("%s: taking a snapshot failed", spec.tag)

    async def keep_outputs(self, spec: ModelSpec, base: str, job: Job, wf: Workflow,
                           entry: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Copy a finished prompt's outputs out through the stack's `/view`.

        Returns the output rows that could not be kept, after retries. Never
        raises for a copy that failed — the stack finished the render, and a
        full disk here must not turn it into a failed job.
        """
        from .scheduler import outputs_of  # the scheduler imports nothing from here

        rows = outputs_of(entry, spec.tag)
        if not rows:
            return []
        try:
            dest = self._dir(spec.tag, "outputs", _safe(job.id))
        except OSError as exc:
            log.error("%s: cannot keep outputs of job %s: %s", spec.tag, job.id, exc)
            return rows
        index = self._read_index(dest)
        failed = []
        for n, row in enumerate(rows):
            name = f"{wf.index}-{n}"
            for attempt in range(1, _COPY_ATTEMPTS + 1):
                try:
                    ctype = await self._copy(base + row["view"], dest / name)
                    break
                except (aiohttp.ClientError, asyncio.TimeoutError, OSError, _CopyFailed) as exc:
                    log.warning("%s: copying %s failed (attempt %d of %d): %s", spec.tag,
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
            log.error("%s: cannot record the outputs of job %s: %s", spec.tag, job.id, exc)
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

    def forget_job(self, job: Job) -> None:
        """Drop a forgotten job's copies, off the event loop when there is one:
        a job's outputs can be a lot of files."""
        path = self.root / _safe(job.model) / "outputs" / _safe(job.id)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            shutil.rmtree(path, ignore_errors=True)
            return
        task = loop.create_task(asyncio.to_thread(shutil.rmtree, path, True))
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _sweep(self) -> None:
        """Copies whose job the store no longer has (forgotten while vramux
        was down) are dropped at startup."""
        if not self.root.is_dir():
            return
        self._expire_uploads()
        if not self.store.loaded:
            # The job file was set aside: its jobs are unknown, not gone.
            log.warning("job file was not loaded; keeping every output copy")
            return
        for outputs in self.root.glob("*/outputs"):
            for job_dir in outputs.iterdir():
                if self.store.get(job_dir.name) is None:
                    shutil.rmtree(job_dir, ignore_errors=True)

    # ---- snapshots ------------------------------------------------------------

    async def _take_snapshot(self, spec: ModelSpec, base: str) -> None:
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
            self._keep_snapshot(spec, routes)

    def _keep_snapshot(self, spec: ModelSpec, routes: Dict[str, Any]) -> None:
        if not routes:
            return
        previous = self.snapshot(spec.tag) or {"routes": {}}
        # A route that did not answer this time keeps its last answer.
        snap = {"taken": time.time(), "routes": {**previous["routes"], **routes}}
        self._snapshots[spec.tag] = snap
        try:
            _write_private(self._dir(spec.tag) / "snapshot.json", json.dumps(snap).encode())
        except OSError as exc:
            log.warning("%s: snapshot not written: %s", spec.tag, exc)
        log.info("%s: snapshot taken (%d route(s))", spec.tag, len(routes))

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

    async def _replay_uploads(self, spec: ModelSpec, base: str) -> None:
        for held, meta in self.held_uploads(spec.tag):
            data = (held / "data").read_bytes()
            try:
                status, body, _ = await self.send_upload(base, meta, data)
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                log.warning("%s: upload %s not replayed: %s", spec.tag, meta["filename"], exc)
                continue
            if status != 200:
                log.warning("%s: upload %s refused by the stack (%d): %s — dropped",
                            spec.tag, meta["filename"], status, body[:200])
            else:
                log.info("%s: upload %s replayed", spec.tag, meta["filename"])
            shutil.rmtree(held, ignore_errors=True)

    # ---- files a client may view ----------------------------------------------

    def find_file(self, tag: str, filename: str, subfolder: str, kind: str) -> Optional[Tuple[Path, str]]:
        """vramux's copy of an output, or a held upload. Newest wins."""
        if kind == "input":
            for held, meta in reversed(self.held_uploads(tag)):
                if (meta["filename"] == filename
                        and (meta.get("fields") or {}).get("subfolder", "") == subfolder):
                    return held / "data", meta.get("content_type") or "application/octet-stream"
        root = self.root / _safe(tag) / "outputs"
        if not root.is_dir():
            return None
        def age(path: Path) -> float:
            try:
                return path.stat().st_mtime
            except OSError:  # removed while we looked
                return 0.0

        found = None
        for job_dir in sorted(root.iterdir(), key=age):
            # A forgotten job's copies are gone the moment the store forgets
            # it, whenever the removal on disk lands.
            if self.store.get(job_dir.name) is None:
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


# ---- the front ----------------------------------------------------------------


def _canonical_uuid(value) -> bool:
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value
    except ValueError:
        return False


def _error(kind: str, message: str, status: int = 400, details: Optional[str] = None,
           extra_info: Optional[dict] = None) -> web.Response:
    """A refusal in the shape the server's own /prompt gives."""
    return web.json_response({
        "error": {"type": kind, "message": message,
                  "details": message if details is None else details,
                  "extra_info": extra_info or {}},
        "node_errors": {},
    }, status=status)


UI_WORKFLOW = ("this is a UI workflow (saved graph), not an API-format prompt; "
               "export it with Export (API)")


def _refuse_graph(graph: dict, snap: Optional[dict]) -> Optional[web.Response]:
    """What the server would certainly refuse, refused here, before the card
    moves for it: a refusal at the flip costs a swap each way and leaves the
    client polling for a failure it could have been told at once. Anything
    the server might yet accept is let through."""
    if "nodes" in graph and "links" in graph:
        return _error("invalid_prompt", UI_WORKFLOW,
                      details=f"{UI_WORKFLOW}. The prompt has the top-level keys "
                              f"{', '.join(sorted(map(str, graph)))}; an API-format prompt "
                              f"maps each node id to {{class_type, inputs}}.")
    routes = (snap or {}).get("routes") or {}
    known = routes.get("/object_info")
    # The server swaps a node it has a replacement for before it looks the
    # class up, so an unknown class is refused only when its replacements
    # are known too.
    swaps = routes.get("/node_replacements")
    check = isinstance(known, dict) and bool(known) and isinstance(swaps, dict)
    for node_id, node in graph.items():
        if not isinstance(node, dict):
            return _error("invalid_prompt", f"Node '#{node_id}' is not an object",
                          details=f"An API-format prompt maps each node id to "
                                  f"{{class_type, inputs}}; node '#{node_id}' is "
                                  f"{type(node).__name__}")
        title = node.get("_meta", {}).get("title") if isinstance(node.get("_meta"), dict) else None
        if "class_type" not in node:
            # The server's own words for it.
            return _error(
                "missing_node_type",
                f"Node '{title or f'ID #{node_id}'}' has no class_type. The workflow may be "
                f"corrupted or a custom node is missing.",
                details=f"Node ID '#{node_id}'",
                extra_info={"node_id": node_id, "class_type": None, "node_title": title})
        class_type = node["class_type"]
        if not isinstance(class_type, str):
            return _error("invalid_prompt", f"Node '#{node_id}' has a class_type that is not a string",
                          details=f"Node ID '#{node_id}'")
        if "inputs" in node and not isinstance(node["inputs"], dict):
            return _error("invalid_prompt", f"Node '#{node_id}' has inputs that are not an object",
                          details=f"Node ID '#{node_id}'")
        if check and class_type not in known and class_type not in swaps:
            return _error(
                "missing_node_type",
                f"Node '{title or class_type}' not found. The custom node may not be installed.",
                details=f"Node ID '#{node_id}'",
                extra_info={"node_id": node_id, "class_type": class_type,
                            "node_title": title or class_type})
    return None


class Front:
    """One fronted entry's routes. Served on its front port, and on
    `/m/{tag}/...` of the main port, which for a fronted entry never loads."""

    def __init__(self, router, tag: str) -> None:
        self.router = router
        self.tag = tag

    # ---- plumbing -------------------------------------------------------------

    @property
    def spec(self) -> Optional[ModelSpec]:
        return self.router.registry.get(self.tag)

    @property
    def scheduler(self):
        return self.router.scheduler

    @property
    def standin(self) -> StandIn:
        return self.scheduler.standin

    @property
    def store(self) -> JobStore:
        return self.scheduler.store

    def up(self) -> Optional[str]:
        """The stack's base URL while the scheduler has it running, else None."""
        from .scheduler import RENDER

        sch = self.scheduler
        arbiter = self.router.arbiter
        if sch.mode != RENDER or sch.render_model != self.tag:
            return None
        loading = arbiter.loading
        if loading is not None and loading.get("tag") == self.tag:
            return None
        resident = next((r for r in arbiter.residents if r.tag == self.tag), None)
        if resident is None or not resident.backend.alive():
            return None
        return arbiter.upstream_for(self.tag)

    def app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_route("*", "/{path:.*}", self.handle)
        return app

    # ---- dispatch -------------------------------------------------------------

    async def handle(self, request: web.Request, path: Optional[str] = None) -> web.StreamResponse:
        spec = self.spec
        if spec is None or spec.front_port is None or self.scheduler is None or \
                self.scheduler.standin is None:
            return web.json_response({"error": f"{self.tag} is not fronted"}, status=404)
        if self.router.hidden(request, spec):
            return self.router.not_found(self.tag)
        rest = "/" + (path if path is not None else request.match_info.get("path", ""))
        route = rest[4:] if rest.startswith("/api/") else rest
        method = request.method
        if route == "/ws" and request.headers.get("Upgrade", "").lower() == "websocket":
            return await self.websocket(request)
        if method == "POST":
            if route == "/prompt":
                resp = await self.post_prompt(request)
                self._log_sender(request, resp, queued=True)
                return resp
            if route == "/workflow/convert":
                resp = await self.convert_workflow(request)
                self._log_sender(request, resp, queued=False)
                return resp
            if route == "/queue":
                return await self.edit_queue(request, rest)
            if route == "/interrupt":
                return await self.interrupt(request, rest)
            if route.startswith("/upload/") and route[len("/upload/"):] in _UPLOADS:
                return await self.upload(request, route[len("/upload/"):])
        base = self.up()
        if method == "GET":
            if route == "/queue":
                return web.json_response(await self.queue(base))
            if route == "/history" or route.startswith("/history/"):
                return await self.history(request, route, base, rest)
            if route == "/view":
                served = self.view(request)
                if served is not None:
                    return served
        if base is not None:
            resp = await self.proxy(request, base, rest)
            if resp is not None:
                return resp
        return self.stopped(request, method, route)

    # ---- answered from the store, either way ----------------------------------

    def _workflows(self) -> List[Tuple[Job, Workflow]]:
        return [(j, w) for j in self.store.all() if j.model == self.tag for w in j.workflows]

    @staticmethod
    def _id(job: Job, wf: Workflow) -> str:
        return wf.front_id or wf.prompt_id or f"{job.id}-{wf.index}"

    def _extra(self, wf: Workflow) -> Dict[str, Any]:
        body = (wf.front or {}).get("body") or {}
        extra = dict(body.get("extra_data") or {}) if isinstance(body.get("extra_data"), dict) else {}
        if body.get("client_id"):
            extra["client_id"] = body["client_id"]
        return extra

    def _row(self, job: Job, wf: Workflow, graph: bool = True) -> list:
        number = (wf.front or {}).get("number", 0)
        return [number, self._id(job, wf), wf.prompt if graph else {}, self._extra(wf), []]

    async def queue(self, base: Optional[str]) -> Dict[str, list]:
        running = [self._row(j, w) for j, w in self._workflows() if w.state == RUNNING]
        pending = [self._row(j, w) for j, w in self._workflows() if w.state == PENDING]
        if base is None:
            return {"queue_running": running, "queue_pending": pending}
        server = await self.standin._get_json(f"{base}/queue")
        if not isinstance(server, dict):
            return {"queue_running": running, "queue_pending": pending}
        out = {
            "queue_running": list(server.get("queue_running") or []),
            "queue_pending": list(server.get("queue_pending") or []),
        }
        on_server = {row[1] for rows in out.values() for row in rows
                     if isinstance(row, list) and len(row) > 1}
        # Jobs queued here that the stack has not been handed yet.
        out["queue_pending"] += [r for r in pending if r[1] not in on_server]
        return out

    def history_entries(self) -> Dict[str, dict]:
        """Finished prompts, oldest first, in the shape of the server's own."""
        done = [(j, w) for j, w in self._workflows()
                if w.state in TERMINAL and w.state != CANCELLED]
        done.sort(key=lambda jw: jw[0].finished or jw[0].created)
        out = {}
        for job, wf in done:
            kept = wf.history or {}
            out[self._id(job, wf)] = {
                "prompt": self._row(job, wf, graph=False),
                "outputs": kept.get("outputs") if "outputs" in kept else self._outputs(wf),
                "status": kept.get("status") or self._status(job, wf),
                "meta": kept.get("meta") or {},
            }
        return out

    @staticmethod
    def _outputs(wf: Workflow) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for row in wf.outputs:
            out.setdefault(row["node"], {}).setdefault(row["kind"], []).append(
                {"filename": row["filename"], "subfolder": row["subfolder"], "type": row["type"]})
        return out

    def _status(self, job: Job, wf: Workflow) -> Dict[str, Any]:
        if wf.state == DONE:
            return {"status_str": "success", "completed": True, "messages": []}
        # Failed before the stack ran it — refused at validation, or lost:
        # said where a polling client already looks for a failure.
        return {"status_str": "error", "completed": False, "messages": [
            ["execution_error", {
                "prompt_id": self._id(job, wf), "node_id": None, "node_type": None,
                "exception_message": wf.error or "failed", "exception_type": "vramux",
                "traceback": [], "current_inputs": {}, "current_outputs": {},
            }],
        ]}

    async def history(self, request: web.Request, route: str, base: Optional[str],
                      rest: str) -> web.StreamResponse:
        ours = self.history_entries()
        if route.startswith("/history/"):
            pid = route[len("/history/"):]
            if pid in ours:
                return web.json_response({pid: ours[pid]})
            if base is not None:
                resp = await self.proxy(request, base, rest)
                if resp is not None:
                    return resp
            return web.json_response({})
        merged = dict(ours)
        if base is not None:
            server = await self.standin._get_json(f"{base}{rest}")
            if isinstance(server, dict):
                for pid, entry in server.items():
                    merged.setdefault(pid, entry)
        try:
            most = int(request.query.get("max_items", 0))
        except ValueError:
            most = 0
        if most > 0:
            merged = dict(list(merged.items())[-most:])
        return web.json_response(merged)

    def view(self, request: web.Request) -> Optional[web.StreamResponse]:
        q = request.query
        filename, subfolder = q.get("filename", ""), q.get("subfolder", "")
        if not _plain_name(filename) or not _plain_subfolder(subfolder):
            return None
        found = self.standin.find_file(self.tag, filename, subfolder, q.get("type", "output"))
        if found is None:
            return None
        path, ctype = found
        return web.FileResponse(path, headers={"Content-Type": ctype})

    # ---- changing the queue ---------------------------------------------------

    def _log_sender(self, request: web.Request, resp: web.Response, queued: bool) -> None:
        """One line naming who sent a prompt or a conversion, and what came
        of it. Ids only: what the prompt holds is the caller's business."""
        who = describe(self.router.identity.uid_of(request))
        if not queued:
            log.info("%s: workflow convert (HTTP %d, nothing queued) from %s",
                     self.tag, resp.status, who)
            return
        found = None
        if resp.status == 200:
            pid = json.loads(resp.body).get("prompt_id")
            found = self.store.find_prompt(self.tag, pid)
        if found is None:
            log.info("%s: prompt refused (HTTP %d) from %s", self.tag, resp.status, who)
            return
        how = ", converted from a saved graph" if request.get("saved_graph") else ""
        log.info("%s: prompt %s (job %s%s) from %s", self.tag, pid, found[0].id, how, who)

    async def post_prompt(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return _error("invalid_prompt", "the body is not JSON")
        if not isinstance(body, dict):
            return _error("invalid_prompt", "the body is not a JSON object")
        graph = body.get("prompt")
        if not isinstance(graph, dict) or not graph:
            return _error("no_prompt", "No prompt provided")
        if is_saved_workflow(graph):
            converted = self._convert(graph)
            if isinstance(converted, web.Response):
                return converted
            graph = converted
            request["saved_graph"] = True
        refused = _refuse_graph(graph, self.standin.snapshot(self.tag))
        if refused is not None:
            return refused
        node_errors = {}
        if body.get("validate") is not False:
            verdict = self._validate(graph, body.get("partial_execution_targets"))
            if verdict is not None and not verdict.ok:
                return web.json_response(verdict.body(), status=400)
            node_errors = verdict.node_errors if verdict is not None else {}
        pid = body.get("prompt_id")
        if pid is None:
            pid = str(uuid.uuid4())
        elif not _canonical_uuid(pid):
            # As the server itself requires: it compares ids verbatim
            # everywhere, and refuses any other spelling.
            return _error("invalid_prompt_id", "prompt_id must be a valid UUID")
        elif self.store.find_prompt(self.tag, pid):
            return _error("invalid_prompt_id", "prompt_id is already in use")
        number = self.store.next_number()
        kept = {k: v for k, v in body.items()
                if k not in ("prompt", "prompt_id", "number", "front", "validate")}
        self.store.submit(self.tag, [graph], fronts=[
            {"prompt_id": pid, "number": number, "body": kept},
        ], uid=self.router.identity.uid_of(request))
        self.scheduler.wake()
        return web.json_response({"prompt_id": pid, "number": number,
                                  "node_errors": node_errors})

    def _validate(self, graph: dict, targets: Any = None):
        """The server's certain verdict on a prompt, from the snapshot, or None.
        A refusal here costs no swap; the snapshot's model lists are those of
        the server's last run, so `"validate": false` on `/prompt` skips it
        (a model installed since)."""
        routes = (self.standin.snapshot(self.tag) or {}).get("routes") or {}
        verdict = validate(graph, routes, targets)
        if verdict is not None and not verdict.ok:
            log.info("%s: prompt refused before queueing: %s", self.tag,
                     verdict.error["details"].replace("\n", "; ") or verdict.error["message"])
        return verdict

    def _convert(self, graph: dict):
        """A saved graph as the prompt the editor would queue, or the answer
        that says why not. Converted from the last snapshot's node
        definitions: nothing is asked of the stack."""
        routes = (self.standin.snapshot(self.tag) or {}).get("routes") or {}
        defs = routes.get("/object_info")
        if not isinstance(defs, dict) or not defs:
            return web.json_response(
                {"error": "a saved workflow is converted with the server's node definitions, "
                          "and vramux has none yet: they are kept the first time the server "
                          "runs. Send an API-format prompt, or retry after it has run.",
                 "retry_after_s": RETRY_AFTER_S},
                status=503, headers={"Retry-After": str(RETRY_AFTER_S)})
        try:
            return convert(graph, defs)
        except Refused as exc:
            message = f"Cannot convert the saved workflow: {exc}"
            node_errors = {}
            if exc.node_id is not None:
                node_errors[exc.node_id] = {
                    "errors": [{"type": "conversion_failed", "message": exc.reason,
                                "details": message, "extra_info": {}}],
                    "dependent_outputs": [], "class_type": exc.node_type}
            resp = _error("invalid_prompt", message, extra_info={
                "node_id": exc.node_id, "class_type": exc.node_type, "node_title": exc.title,
                "reason": exc.reason})
            body = json.loads(resp.body)
            body["node_errors"] = node_errors
            return web.json_response(body, status=400)

    async def convert_workflow(self, request: web.Request) -> web.Response:
        """`POST /workflow/convert`: the prompt a saved graph converts to, in
        a body `/prompt` takes as it is. Nothing is queued."""
        try:
            body = await request.json()
        except Exception:
            return _error("invalid_prompt", "the body is not JSON")
        graph = body
        if isinstance(body, dict) and not is_saved_workflow(body):
            graph = body.get("workflow", body.get("prompt"))
        if not is_saved_workflow(graph):
            return _error("invalid_prompt", "the body is not a saved workflow (top-level nodes "
                                            "and links), bare or under \"workflow\"")
        converted = self._convert(graph)
        if isinstance(converted, web.Response):
            return converted
        if isinstance(body, dict) and body.get("validate") is True:
            # The answer `/prompt` would give for it, and nothing queued.
            verdict = self._validate(converted)
            if verdict is not None and not verdict.ok:
                return web.json_response({**verdict.body(), "prompt": converted}, status=400)
            return web.json_response({"prompt": converted, "node_errors":
                                      verdict.node_errors if verdict is not None else {}})
        return web.json_response({"prompt": converted})

    def _cancel(self, pid: str) -> bool:
        found = self.store.find_prompt(self.tag, pid)
        if found is None:
            return False
        return self.store.cancel_workflow(*found)

    async def _read_json(self, request: web.Request) -> Any:
        if not request.can_read_body:
            return {}
        try:
            return json.loads(await request.read() or b"{}")
        except ValueError:
            return {}

    async def edit_queue(self, request: web.Request, rest: str) -> web.StreamResponse:
        """`{delete: [ids]}` and `{clear: true}` cancel what has not started
        here; while the stack runs, the same request goes on to it for what
        it already has."""
        body = await self._read_json(request)
        if isinstance(body, dict):
            base = self.up()
            server = await self.standin._get_json(f"{base}/queue") if base else None
            # What the stack will drop: its pending rows, never its running one.
            on_stack = {row[1] for row in (server or {}).get("queue_pending") or []
                        if isinstance(row, list) and len(row) > 1}
            named = {p for p in body.get("delete") or [] if isinstance(p, str)}
            for job, wf in self._workflows():
                pid = self._id(job, wf)
                if not (body.get("clear") or pid in named or wf.prompt_id in named):
                    continue
                if wf.state == PENDING:
                    self.store.cancel_workflow(job, wf)
                elif wf.state == RUNNING and (pid in on_stack or wf.prompt_id in on_stack):
                    wf.withdrawn = True
                    self.store.changed()
        self.scheduler.wake()
        return await self._pass_on(request, rest)

    async def interrupt(self, request: web.Request, rest: str) -> web.StreamResponse:
        """A pending prompt named by id is cancelled here. Anything else is
        the running prompt's business, which only a running stack has."""
        body = await self._read_json(request)
        pid = body.get("prompt_id") if isinstance(body, dict) else None
        if pid:
            if isinstance(pid, str) and self._cancel(pid):
                return web.Response(status=200)
            # Named, and not pending here: only the executing prompt is
            # interrupted, never whatever happens to run. A server that
            # ignores the id would stop the wrong one, so it is not asked.
            base = self.up()
            server = await self.standin._get_json(f"{base}/queue") if base else None
            running = {row[1] for row in (server or {}).get("queue_running") or []
                       if isinstance(row, list) and len(row) > 1}
            if pid not in running:
                return web.Response(status=200)
        return await self._pass_on(request, rest)

    async def _pass_on(self, request: web.Request, rest: str) -> web.StreamResponse:
        base = self.up()
        if base is not None:
            resp = await self.proxy(request, base, rest)
            if resp is not None:
                return resp
        return web.Response(status=200)

    async def upload(self, request: web.Request, kind: str) -> web.StreamResponse:
        try:
            form = await request.post()
        except Exception:
            return web.Response(status=400, text="the body is not a form")
        image = form.get("image")
        if not isinstance(image, web.FileField):
            return web.Response(status=400)
        filename = image.filename or ""
        fields = {k: v for k, v in form.items() if k != "image" and isinstance(v, str)}
        subfolder = fields.get("subfolder", "")
        if not _plain_name(filename) or not _plain_subfolder(subfolder):
            return web.Response(status=400, text="the file name must be a plain name")
        data = image.file.read()
        ctype = image.content_type or "application/octet-stream"
        meta = {"kind": kind, "filename": filename, "content_type": ctype, "fields": fields}
        base = self.up()
        if base is not None:
            try:
                status, body, rtype = await self.standin.send_upload(base, meta, data)
                return web.Response(status=status, body=body, headers={"Content-Type": rtype})
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass  # stopped under us: hold it like any other
        if not self.standin.hold_upload(self.tag, kind, filename, ctype, data, fields):
            return web.json_response(
                {"error": "too many uploads are waiting for the stack to run"}, status=413)
        return web.json_response({
            "name": filename, "subfolder": subfolder, "type": fields.get("type", "input"),
        })

    # ---- stopped --------------------------------------------------------------

    def stopped(self, request: web.Request, method: str, route: str) -> web.Response:
        snap = self.standin.snapshot(self.tag)
        routes = (snap or {}).get("routes") or {}
        if method == "GET":
            if route == "/system_stats":
                stats = dict(routes.get("/system_stats") or {"system": {}, "devices": []})
                # Beside the server's own keys, where no client looks: how old
                # this answer is, and why it is not live.
                stats["vramux"] = {
                    "stack": "stopped",
                    "snapshot_age_s": round(time.time() - snap["taken"]) if snap else None,
                }
                return web.json_response(stats)
            if route == "/prompt":
                pending = sum(1 for _j, w in self._workflows() if w.state in (PENDING, RUNNING))
                return web.json_response({"exec_info": {"queue_remaining": pending}})
            if route.startswith("/object_info/") and "/object_info" in routes:
                node = route[len("/object_info/"):]
                info = routes["/object_info"].get(node) if isinstance(routes["/object_info"], dict) else None
                return web.json_response({node: info} if info is not None else {})
            if route in routes:
                return web.json_response(routes[route])
            if route.startswith("/models/") and "/models" in routes:
                # A folder the server did not list has nothing in it.
                return web.json_response([])
            if route == "/view":
                return web.json_response({"error": "no such file"}, status=404)
        return web.json_response(
            {"error": "the workflow server is stopped and starts only to run queued "
                      "prompts; vramux answers its read-only routes meanwhile",
             "retry_after_s": RETRY_AFTER_S},
            status=503, headers={"Retry-After": str(RETRY_AFTER_S)},
        )

    # ---- proxied --------------------------------------------------------------

    async def proxy(self, request: web.Request, base: str, rest: str) -> Optional[web.StreamResponse]:
        """Forward verbatim. None if the stack could not be reached at all —
        the caller then answers as if it were stopped."""
        url = base + rest
        if request.query_string:
            url += f"?{request.query_string}"
        headers = {k: v for k, v in request.headers.items() if k.lower() not in _PROXY_DROP}
        body = await request.read()
        try:
            upstream = await self.standin.session().request(
                request.method, url, headers=headers, data=body or None, allow_redirects=False,
            )
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            log.info("%s: proxying %s failed (%s); answering as stopped", self.tag, rest, exc)
            return None
        async with upstream:
            out = {k: v for k, v in upstream.headers.items() if k.lower() not in _PROXY_DROP}
            resp = web.StreamResponse(status=upstream.status, headers=out)
            await resp.prepare(request)
            try:
                async for chunk in upstream.content.iter_any():
                    await resp.write(chunk)
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass  # the stack stopped mid-answer; the client sees it cut short
            await resp.write_eof()
            return resp

    async def websocket(self, request: web.Request) -> web.WebSocketResponse:
        """The progress socket, kept open across flips.

        While the stack runs it is bridged to the stack's own socket under
        the same client id; while it is stopped it reports the queue and
        waits. The client's socket outlives each bridge, so a browser left
        open sees each render as it happens and holds nothing in flight.
        """
        ws = web.WebSocketResponse(heartbeat=30)
        await ws.prepare(request)
        sid = request.query.get("clientId") or uuid.uuid4().hex
        try:
            while not ws.closed:
                base = self.up()
                if base is not None:
                    await self._bridge(ws, base, sid, request.query_string)
                else:
                    await self._hold(ws, sid)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            if not ws.closed:
                await ws.close()
        return ws

    async def _hold(self, ws: web.WebSocketResponse, sid: str) -> None:
        """Report the queue until the stack comes up or the client leaves."""
        last = None
        while not ws.closed and self.up() is None:
            remaining = sum(1 for _j, w in self._workflows() if w.state in (PENDING, RUNNING))
            if remaining != last:
                last = remaining
                await ws.send_json({"type": "status", "data": {
                    "status": {"exec_info": {"queue_remaining": remaining}}, "sid": sid}})
            try:
                msg = await ws.receive(timeout=_WS_POLL)
            except asyncio.TimeoutError:
                continue
            if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING,
                            aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                return

    async def _bridge(self, ws: web.WebSocketResponse, base: str, sid: str, query: str) -> None:
        qs = query if "clientId=" in query else "&".join(p for p in (query, f"clientId={sid}") if p)
        try:
            upstream = await self.standin.session().ws_connect(f"{base}/ws?{qs}", heartbeat=30)
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            log.info("%s: the stack's socket would not open (%s)", self.tag, exc)
            await self._hold_briefly(ws)
            return

        async def to_client() -> None:
            async for msg in upstream:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    await ws.send_str(msg.data)
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    await ws.send_bytes(msg.data)
                else:
                    break

        async def to_stack() -> None:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    await upstream.send_str(msg.data)
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    await upstream.send_bytes(msg.data)
                else:
                    break

        async def stack_gone() -> None:
            # The stop closes the stack's socket, but the bridge does not
            # rely on it: the scheduler stopping the stack ends it.
            while self.up() is not None:
                await asyncio.sleep(_WS_POLL)

        tasks = [asyncio.create_task(to_client()), asyncio.create_task(to_stack()),
                 asyncio.create_task(stack_gone())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await upstream.close()

    async def _hold_briefly(self, ws: web.WebSocketResponse) -> None:
        try:
            msg = await ws.receive(timeout=_WS_POLL)
        except asyncio.TimeoutError:
            return
        if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING,
                        aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
            await ws.close()

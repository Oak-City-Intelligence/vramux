"""Check the converter against the editor itself, on every saved graph found.

`workflow_front/workflow.py` ports the editor's Export (API) step by step. This runs
the real thing beside it: the editor build a stack serves is loaded in a
headless browser, its API answered from a stand-in snapshot (so no workflow
server runs and nothing touches the card), each saved graph found under the
given roots (`.json` files, and the graph a saved `.png` carries) is loaded
into it, and its own export is compared with `convert()`'s, input by input.

    python tools/editor_parity/parity.py \\
        --editor-static <the editor package's static dir, the build the stack runs> \\
        --snapshot <stand-in state dir>/<tag>/snapshot.json \\
        --nodes <the stack's custom nodes dir> \\
        --mount /some-route=some-pack/its-web-dir --module /pack/config.js=pack/cfg.json:cfg \\
        --out report.json  <root> [<root> ...]

`--mount` and `--module` stand in for static routes and generated modules
custom nodes register on the server, which their scripts import.

Each graph ends as EQUAL, DIFF (both converted, outputs differ), or a
refusal / editor error. Exit status 1 when any graph is DIFF or the
converter crashed: a refusal is the converter declining, by name, which is
allowed; a difference is a wrong prompt, which is not.

Needs aiohttp, and node with the `playwright` package and its chromium
(PLAYWRIGHT_DIR names where node should resolve it from).
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from aiohttp import web  # noqa: E402

from workflow_front.workflow import Refused, convert, is_saved_workflow  # noqa: E402

SKIP_DIRS = {"node_modules", ".git", ".cache", "__pycache__", ".venv", "venv"}


# ---- the corpus ------------------------------------------------------------------


def png_text(path: str) -> dict:
    """The text chunks before a PNG's image data."""
    out = {}
    with open(path, "rb") as f:
        if f.read(8) != b"\x89PNG\r\n\x1a\n":
            return out
        while True:
            head = f.read(8)
            if len(head) < 8:
                break
            n, kind = struct.unpack(">I4s", head)
            if kind in (b"IDAT", b"IEND"):
                break
            data = f.read(n)
            f.read(4)
            if kind == b"tEXt":
                k, _, v = data.partition(b"\0")
                out[k.decode("latin-1")] = v.decode("latin-1")
            elif kind == b"iTXt":
                k, _, rest = data.partition(b"\0")
                compressed, rest = rest[0], rest[2:]
                _, _, rest = rest.partition(b"\0")
                _, _, rest = rest.partition(b"\0")
                out[k.decode("latin-1")] = (zlib.decompress(rest) if compressed
                                            else rest).decode("utf-8", "replace")
    return out


def collect(roots):
    seen, items = set(), []
    for root in roots:
        for dirpath, dirs, files in os.walk(root, onerror=lambda e: None):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for name in files:
                path = os.path.join(dirpath, name)
                low = name.lower()
                try:
                    if low.endswith(".json") and os.path.getsize(path) < 20_000_000:
                        with open(path) as f:
                            wf = json.load(f)
                    elif low.endswith(".png"):
                        text = png_text(path)
                        if "workflow" not in text:
                            continue
                        wf = json.loads(text["workflow"])
                    else:
                        continue
                except (OSError, ValueError, struct.error, zlib.error):
                    continue
                if not is_saved_workflow(wf):
                    continue
                key = hashlib.sha1(json.dumps(wf, sort_keys=True).encode()).hexdigest()
                if key not in seen:
                    seen.add(key)
                    items.append({"id": key[:12], "path": path, "workflow": wf})
    return items


# ---- the editor's server, stood in for ------------------------------------------


def make_app(static: str, routes: dict, nodes: str, mounts, modules) -> web.Application:
    def web_dir(pack: str) -> str:
        try:
            with open(os.path.join(nodes, pack, "__init__.py")) as f:
                m = re.search(r'^WEB_DIRECTORY\s*=\s*["\']([^"\']+)', f.read(), re.M)
        except OSError:
            m = None
        return os.path.join(nodes, pack, m.group(1) if m else "web")

    def inside(base: str, rel: str):
        path = os.path.normpath(os.path.join(base, rel))
        return path if path.startswith(os.path.normpath(base)) and os.path.isfile(path) else None

    async def api(request):
        path = "/" + request.match_info["tail"]
        if path in routes:
            return web.json_response(routes[path])
        canned = {
            "/users": {"storage": "server", "migrated": True, "users": {"parity": "parity"}},
            "/settings": {}, "/features": {}, "/i18n": {}, "/history": {},
            "/queue": {"queue_running": [], "queue_pending": []},
        }
        if path in canned:
            return web.json_response(canned[path])
        if path.startswith("/settings") or path.startswith("/i18n"):
            return web.json_response({})
        if path.startswith("/userdata") and "dir" in request.query:
            return web.json_response([])
        return web.Response(status=404)

    async def extension(request):
        tail = request.match_info["tail"]
        if tail.startswith("core/"):
            found = inside(os.path.join(static, "extensions"), tail)
        else:
            pack, _, rest = tail.partition("/")
            found = inside(web_dir(pack), rest) or inside(os.path.join(nodes, pack, "js"), rest)
        return web.FileResponse(found) if found else web.Response(status=404)

    async def ws(request):
        sock = web.WebSocketResponse()
        await sock.prepare(request)
        await sock.send_json({"type": "status", "data": {
            "status": {"exec_info": {"queue_remaining": 0}}, "sid": "parity"}})
        async for _ in sock:
            pass
        return sock

    async def index(request):
        return web.FileResponse(os.path.join(static, "index.html"))

    app = web.Application()
    app.router.add_get("/ws", ws)
    app.router.add_route("*", "/api/{tail:.*}", api)
    app.router.add_get("/extensions/{tail:.*}", extension)
    for url, spec in modules:
        rel, _, export = spec.rpartition(":")

        async def module(request, rel=rel, export=export):
            with open(os.path.join(nodes, rel)) as f:
                text = "\n".join(line for line in f.read().splitlines()
                                 if not line.strip().startswith("//"))
            return web.Response(text=f"export const {export} = {json.dumps(json.loads(text))}",
                                content_type="application/javascript")
        app.router.add_get(url, module)
    for prefix, rel in mounts:
        async def mounted(request, base=os.path.join(nodes, rel)):
            found = inside(base, request.match_info["tail"])
            return web.FileResponse(found) if found else web.Response(status=404)
        app.router.add_get(prefix.rstrip("/") + "/{tail:.*}", mounted)
    app.router.add_get("/", index)
    app.router.add_static("/", static)
    return app


def serve(app: web.Application) -> int:
    ready = threading.Event()
    port = []

    def run():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        runner = web.AppRunner(app)
        loop.run_until_complete(runner.setup())
        site = web.TCPSite(runner, "127.0.0.1", 0)
        loop.run_until_complete(site.start())
        port.append(site._server.sockets[0].getsockname()[1])
        ready.set()
        loop.run_forever()

    threading.Thread(target=run, daemon=True).start()
    ready.wait(30)
    return port[0]


# ---- comparing -------------------------------------------------------------------


def _norm(prompt: dict) -> dict:
    return {str(k): {"class_type": v.get("class_type"), "inputs": v.get("inputs", {})}
            for k, v in prompt.items()}


def diff(ours: dict, theirs: dict) -> list:
    out = []
    for k in sorted(set(ours) | set(theirs)):
        if k not in ours:
            out.append(f"{k}: only in the editor's ({theirs[k]['class_type']})")
        elif k not in theirs:
            out.append(f"{k}: only in vramux's ({ours[k]['class_type']})")
        elif ours[k]["class_type"] != theirs[k]["class_type"]:
            out.append(f"{k}: {ours[k]['class_type']} vs {theirs[k]['class_type']}")
        else:
            a, b = ours[k]["inputs"], theirs[k]["inputs"]
            for name in sorted(set(a) | set(b)):
                if a.get(name, "<absent>") != b.get(name, "<absent>"):
                    out.append(f"{k} {ours[k]['class_type']}.{name}: "
                               f"vramux={json.dumps(a.get(name, '<absent>'))[:100]} "
                               f"editor={json.dumps(b.get(name, '<absent>'))[:100]}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--editor-static", required=True)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--nodes", default="/nonexistent")
    ap.add_argument("--mount", action="append", default=[], metavar="/ROUTE=DIR")
    ap.add_argument("--module", action="append", default=[], metavar="/URL=FILE:NAME")
    ap.add_argument("--batch", type=int, default=120)
    ap.add_argument("--out")
    ap.add_argument("roots", nargs="+")
    args = ap.parse_args(argv)

    with open(args.snapshot) as f:
        routes = json.load(f)["routes"]
    defs = routes["/object_info"]
    items = collect(args.roots)
    print(f"{len(items)} distinct saved graph(s)", flush=True)

    split = lambda pairs: [tuple(p.split("=", 1)) for p in pairs]  # noqa: E731
    port = serve(make_app(args.editor_static, routes, args.nodes, split(args.mount),
                          split(args.module)))
    editor: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        for start in range(0, len(items), args.batch):
            batch = [{"id": i["id"], "workflow": i["workflow"]}
                     for i in items[start:start + args.batch]]
            src, dst = os.path.join(tmp, "in.json"), os.path.join(tmp, "out.json")
            with open(src, "w") as f:
                json.dump(batch, f)
            subprocess.run(["node", os.path.join(HERE, "export.mjs"),
                            f"http://127.0.0.1:{port}/", src, dst], check=True)
            with open(dst) as f:
                editor.update(json.load(f))

    rows, tally = [], collections.Counter()
    for item in items:
        row = {"path": item["path"]}
        try:
            ours = _norm(convert(item["workflow"], defs))
        except Refused as exc:
            ours, row["vramux"] = None, f"refused: {exc}"
        except Exception as exc:  # noqa: BLE001 - a crash is a finding
            ours, row["vramux"] = None, f"CRASH {type(exc).__name__}: {exc}"
        theirs = editor.get(item["id"], {"error": "not run"})
        if "error" in theirs:
            row["editor"] = f"error: {theirs['error']}"
        if ours is not None and "output" in theirs:
            row["diff"] = diff(ours, _norm(theirs["output"]))
            row["verdict"] = "DIFF" if row["diff"] else "EQUAL"
        elif str(row.get("vramux", "")).startswith("CRASH"):
            row["verdict"] = "CRASH"
        else:
            row["verdict"] = ("refused" if ours is None else "converted") + " / " + \
                ("editor error" if "error" in theirs else "editor exported")
        tally[row["verdict"]] += 1
        rows.append(row)
        if row["verdict"] in ("DIFF", "CRASH"):
            print(row["verdict"], item["path"], *(row.get("diff") or [row.get("vramux")])[:6],
                  sep="\n  ")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1)
    for verdict, n in sorted(tally.items()):
        print(f"{n:6d}  {verdict}")
    return 1 if tally["DIFF"] or tally["CRASH"] else 0


if __name__ == "__main__":
    sys.exit(main())

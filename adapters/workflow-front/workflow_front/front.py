"""A workflow server's API, answered on a front port whether it runs or not.

An agent that drives an image stack polls it: is it ready, what nodes and
models does it have, where is my prompt, is it done. An agent cannot be
taught not to ask, and the stack is not there to answer most of the time, so
this front answers instead, at root paths, looking like the server itself:

* **stack running** (vramux's scheduler has flipped the card to it):
  requests are forwarded verbatim, websockets included. Nothing is counted
  in flight: the scheduler alone decides when the stack stops, and a
  browser's open socket must not hold the card for ever. A forwarded request
  cut off by the stop falls back to the answers below where it can.
* **stack stopped**: answered from what is held, and nothing starts —
  `system_stats`, `object_info`, `models`, `embeddings`, `extensions` from the
  snapshot taken the last time it ran; `queue` and `history` from vramux's
  job routes; `view` from the copy kept of each job's outputs; `upload/image`
  and `upload/mask` held, and replayed to the stack when it next comes up,
  before any prompt runs. Anything else is 503 with `Retry-After`.
* `POST /prompt`, either way, is a render job on vramux. The prompt id is
  minted here (or the client's own is kept), answered at once, and handed to
  vramux with the prompt, so the id the client polls is the id the stack's
  history uses. A saved graph, as the server's editor saves it, is converted
  to a prompt first (`workflow.py`), from the snapshot's node definitions;
  `POST /workflow/convert` answers the converted prompt without queueing it.
  What the server's validation would certainly refuse is refused here at
  once, in its words (`validate.py`): a refusal at the stack costs a swap
  each way.

Every route is served with and without the `/api` prefix, as the server
itself does. Who may be answered is vramux's to say: each request is put to
it in its caller's name before anything is answered (`core.py`).

Beside its port, each entry's front listens on a socket file only its own
user can open (`private.py`). That is vramux's way in, and nobody else's.
`/m/{tag}/...` arrives there, handed on with the name of whoever asked
vramux, and is answered as on the port. And vramux's scheduler reaches the
stack through it (`/vramux/stack`), which is how this front sees every prompt
go in and every result come out: held uploads are replayed before the first,
and a finished prompt's outputs are copied before its history entry is
handed back, so vramux never calls a prompt done whose files are not kept.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import yarl
from aiohttp import web

from .core import SELF, Away, Core
from .peers import FOR_UID, PeerUids, describe, named_uid
from .private import private
from .standin import StandIn, _plain_name, _plain_subfolder, outputs_of, without_outputs
from .validate import validate
from .workflow import Refused, convert, is_saved_workflow

log = logging.getLogger("workflow_front.front")

# A job's states, as vramux's job routes spell them.
PENDING = "pending"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"
TERMINAL = (DONE, FAILED, CANCELLED)

# Told to a client asking for something only a running stack can answer.
RETRY_AFTER_S = 30

# How often a websocket held open while the stack is stopped looks for it to
# come up, and re-reads the queue it reports.
_WS_POLL = 1.0

# The scheduler's side, on the socket file, as vramux's scheduler spells it:
# `GET` asks whether this front is there, `DELETE` says the stack is about
# to stop, and anything below it is for the stack itself. Each request names
# the stack's address and the moment its render began.
FRONT_STACK = "/vramux/stack"
UPSTREAM_HEADER = "X-Vramux-Upstream"
SINCE_HEADER = "X-Vramux-Since"

# How long the scheduler's read of a finished prompt waits for its outputs
# to be copied before it is told the prompt is still running, to ask again.
# Short of the scheduler's own timeout: a large output must not read as a
# stack that stopped answering.
KEEP_WAIT = 20.0

# Hop-by-hop headers, the ones a proxy sets itself, and the ones meant for
# this front and not for the stack.
_PROXY_DROP = frozenset({
    "host", "connection", "keep-alive", "transfer-encoding", "upgrade",
    "proxy-authorization", "proxy-authenticate", "te", "trailer",
    "content-length",
    FOR_UID.lower(), UPSTREAM_HEADER.lower(), SINCE_HEADER.lower(),
})

_UPLOADS = ("image", "mask")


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


# ---- a job, as vramux lists it ---------------------------------------------------


def _id(job: dict, wf: dict) -> str:
    """The id a workflow's client knows it by."""
    return ((wf.get("front") or {}).get("prompt_id") or wf.get("prompt_id")
            or f"{job['id']}-{wf['index']}")


def _extra(wf: dict) -> Dict[str, Any]:
    body = (wf.get("front") or {}).get("body") or {}
    extra = dict(body.get("extra_data") or {}) if isinstance(body.get("extra_data"), dict) else {}
    if body.get("client_id"):
        extra["client_id"] = body["client_id"]
    return extra


def _row(job: dict, wf: dict, graph: bool = True) -> list:
    number = (wf.get("front") or {}).get("number", 0)
    return [number, _id(job, wf), (wf.get("prompt") or {}) if graph else {}, _extra(wf), []]


def _outputs(wf: dict) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for row in wf.get("outputs") or []:
        out.setdefault(row["node"], {}).setdefault(row["kind"], []).append(
            {"filename": row["filename"], "subfolder": row["subfolder"], "type": row["type"]})
    return out


def _status(job: dict, wf: dict) -> Dict[str, Any]:
    if wf["state"] == DONE:
        return {"status_str": "success", "completed": True, "messages": []}
    # Failed before the stack ran it — refused at validation, or lost:
    # said where a polling client already looks for a failure.
    return {"status_str": "error", "completed": False, "messages": [
        ["execution_error", {
            "prompt_id": _id(job, wf), "node_id": None, "node_type": None,
            "exception_message": wf.get("error") or "failed", "exception_type": "vramux",
            "traceback": [], "current_inputs": {}, "current_outputs": {},
        }],
    ]}


def _mark(extra_data) -> Optional[dict]:
    """The scheduler's mark in a prompt's `extra_data`: which job, and which
    workflow of it, the prompt is. None when there is none to read."""
    mark = extra_data.get("vramux") if isinstance(extra_data, dict) else None
    if isinstance(mark, dict) and isinstance(mark.get("job"), str) \
            and isinstance(mark.get("workflow"), int) and not isinstance(mark["workflow"], bool):
        return mark
    return None


def _ids(rows) -> set:
    """The prompt ids on one of the stack's queue lists."""
    return {row[1] for row in rows or [] if isinstance(row, list) and len(row) > 1}


def _away() -> web.Response:
    return web.json_response(
        {"error": "vramux is not answering, and only it knows what is queued and whether "
                  "the workflow server is running; try again shortly",
         "retry_after_s": 5},
        status=503, headers={"Retry-After": "5"},
    )


_UNSET = object()


class _Ask:
    """One client request: who it is from, and the entry as vramux shows it
    to them."""

    def __init__(self, front: "Front", request: web.Request) -> None:
        self.front = front
        self.request = request
        self._uid: Any = _UNSET
        self.view: Optional[dict] = None
        self.refusal: Tuple[int, Any] = (404, None)
        self.saved_graph = False        # the prompt arrived as a saved graph
        self.job_id: Optional[str] = None   # the job its prompt was queued as

    @property
    def uid(self) -> Optional[int]:
        """The caller's uid, found once.

        On the port, the owner of the socket the request came from, and no
        header is believed. On this front's socket file it is vramux handing
        a request on: the user it names, nobody when what it names is not a
        uid, and vramux's own user — this one — when it names no one."""
        if self._uid is _UNSET:
            if private(self.request):
                named = self.request.headers.get(FOR_UID)
                self._uid = named_uid(named) if named is not None else os.getuid()
            else:
                self._uid = self.front.identity.uid_of(self.request)
        return self._uid

    def who(self) -> Any:
        """Whom a call to vramux for this request is made for: the caller,
        or, for an entry everybody may reach, nobody in particular — the
        socket table is not read for one."""
        if self.front.private is not False or self._uid is not _UNSET:
            return self.uid
        return SELF

    @property
    def base(self) -> Optional[str]:
        """The stack's address when this request was looked at, or None."""
        return (self.view or {}).get("upstream")

    async def look(self) -> Optional[dict]:
        """The entry as vramux shows it to this caller, asked afresh. None
        when vramux refuses it to them; `refusal` is then its answer."""
        front = self.front
        view, status, body = await front.core.front(front.tag, self.who())
        if view is not None and view.get("private") and front.private is False:
            # It answers only the users it lists, and that was asked in the
            # front's own name: ask again in the caller's.
            front.private = True
            view, status, body = await front.core.front(front.tag, self.who())
        if view is not None:
            front.private = bool(view.get("private"))
        self.view, self.refusal = view, (status, body)
        return view

    async def up(self) -> Optional[str]:
        """The stack's base URL while the scheduler has it running, else None."""
        view = await self.look()
        return view.get("upstream") if view else None

    async def workflows(self, **narrow) -> List[Tuple[dict, dict]]:
        """Each (job, workflow) on this entry, oldest job first. Narrowed as
        `Core.jobs` narrows: a client polls, and what it polls for is drawn
        afresh every time, so no more is asked for than the answer needs."""
        jobs = await self.front.core.jobs(self.front.tag, self.who(), **narrow)
        return [(j, w) for j in jobs for w in j.get("workflows") or []]


class Front:
    """One fronted entry's routes, served on its front port. vramux hands
    `/m/{tag}/...` of its own port on to here, so that answers the same."""

    def __init__(self, tag: str, core: Core, standin: StandIn,
                 identity: Optional[PeerUids] = None) -> None:
        self.tag = tag
        self.core = core
        self.standin = standin
        self.identity = identity or PeerUids()
        # Whether vramux tells this entry's callers apart (`allow_uids`).
        # None until it has said; taken as yes till then.
        self.private: Optional[bool] = None
        # The render the stack is up for, as the scheduler names it, and
        # what is known of the prompts it has run in it.
        self._since: Optional[str] = None
        self._meeting = asyncio.Lock()
        self._keeping: Dict[str, asyncio.Task] = {}   # prompt id -> its outputs being copied
        self._kept: Dict[str, dict] = {}              # prompt id -> its entry, as handed back
        self._answered: Dict[str, str] = {}           # the stack's id -> the client's
        self._marks: Dict[str, dict] = {}             # the stack's id -> the job it runs as

    def app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_route("*", "/{path:.*}", self.handle)
        return app

    async def close(self) -> None:
        tasks = list(self._keeping.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._keeping.clear()

    # ---- dispatch -------------------------------------------------------------

    async def handle(self, request: web.Request) -> web.StreamResponse:
        rest = "/" + request.match_info.get("path", "")
        if (rest == FRONT_STACK or rest.startswith(FRONT_STACK + "/")) \
                and private(request) and FOR_UID not in request.headers:
            # vramux's scheduler, speaking for itself. What vramux hands on
            # for somebody else comes named, and is a client's request
            # whatever path it asks for.
            return await self.scheduler_side(request, rest[len(FRONT_STACK):])
        ask = _Ask(self, request)
        try:
            if await ask.look() is None:
                status, body = ask.refusal
                return web.json_response(body, status=status)
            return await self.answer(ask, rest)
        except Away as exc:
            log.warning("%s: vramux is not answering (%s)", self.tag, exc)
            return _away()

    async def answer(self, ask: _Ask, rest: str) -> web.StreamResponse:
        request = ask.request
        route = rest[4:] if rest.startswith("/api/") else rest
        method = request.method
        if route == "/ws" and request.headers.get("Upgrade", "").lower() == "websocket":
            return await self.websocket(ask)
        if method == "POST":
            if route == "/prompt":
                resp = await self.post_prompt(ask)
                self._log_sender(ask, resp, queued=True)
                return resp
            if route == "/workflow/convert":
                resp = await self.convert_workflow(ask)
                self._log_sender(ask, resp, queued=False)
                return resp
            if route == "/queue":
                return await self.edit_queue(ask, rest)
            if route == "/interrupt":
                return await self.interrupt(ask, rest)
            if route.startswith("/upload/") and route[len("/upload/"):] in _UPLOADS:
                return await self.upload(ask, route[len("/upload/"):])
        base = ask.base
        if method == "GET":
            if route == "/queue":
                return web.json_response(await self.queue(ask, base))
            if route == "/history" or route.startswith("/history/"):
                return await self.history(ask, route, base, rest)
            if route == "/view":
                served = await self.view(ask)
                if served is not None:
                    return served
        if base is not None:
            resp = await self.proxy(request, base, rest)
            if resp is not None:
                return resp
        return await self.stopped(ask, method, route)

    # ---- answered from vramux's jobs, either way --------------------------------

    async def queue(self, ask: _Ask, base: Optional[str]) -> Dict[str, list]:
        workflows = await ask.workflows(prompts=True, open=True)
        running = [_row(j, w) for j, w in workflows if w["state"] == RUNNING]
        pending = [_row(j, w) for j, w in workflows if w["state"] == PENDING]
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
        # Jobs queued on vramux that the stack has not been handed yet.
        out["queue_pending"] += [r for r in pending if r[1] not in on_server]
        return out

    @staticmethod
    def history_entries(workflows: List[Tuple[dict, dict]]) -> Dict[str, dict]:
        """Finished prompts, oldest first, in the shape of the server's own."""
        done = [(j, w) for j, w in workflows
                if w["state"] in TERMINAL and w["state"] != CANCELLED]
        done.sort(key=lambda jw: jw[0].get("finished_wall") or jw[0].get("created_wall") or 0.0)
        out = {}
        for job, wf in done:
            kept = wf.get("history") or {}
            out[_id(job, wf)] = {
                "prompt": _row(job, wf, graph=False),
                "outputs": kept.get("outputs") if "outputs" in kept else _outputs(wf),
                "status": kept.get("status") or _status(job, wf),
                "meta": kept.get("meta") or {},
            }
        return out

    async def history(self, ask: _Ask, route: str, base: Optional[str],
                      rest: str) -> web.StreamResponse:
        request = ask.request
        if route.startswith("/history/"):
            pid = route[len("/history/"):]
            ours = self.history_entries(await ask.workflows(prompt_id=pid))
            if pid in ours:
                return web.json_response({pid: ours[pid]})
            if base is not None:
                resp = await self.proxy(request, base, rest)
                if resp is not None:
                    return resp
            return web.json_response({})
        try:
            most = int(request.query.get("max_items", 0))
        except ValueError:
            most = 0
        # Asked for the last few, only the last few jobs are drawn: whatever
        # of ours is among the last `most` entries is in the last `most` jobs
        # that settled, each of which has at least one entry.
        merged = self.history_entries(
            await ask.workflows(settled=most) if 0 < most < 10**9 else await ask.workflows())
        if base is not None:
            server = await self.standin._get_json(f"{base}{rest}")
            if isinstance(server, dict):
                for pid, entry in server.items():
                    merged.setdefault(pid, entry)
        if most > 0:
            merged = dict(list(merged.items())[-most:])
        return web.json_response(merged)

    async def view(self, ask: _Ask) -> Optional[web.StreamResponse]:
        q = ask.request.query
        filename, subfolder = q.get("filename", ""), q.get("subfolder", "")
        if not _plain_name(filename) or not _plain_subfolder(subfolder):
            return None
        # Only a job vramux still keeps has copies to serve.
        jobs = await self.core.jobs(self.tag, ask.who(), ids=True)
        found = self.standin.find_file(self.tag, filename, subfolder, q.get("type", "output"),
                                       [j["id"] for j in jobs])
        if found is None:
            return None
        path, ctype = found
        return web.FileResponse(path, headers={"Content-Type": ctype})

    # ---- changing the queue ---------------------------------------------------

    def _log_sender(self, ask: _Ask, resp: web.Response, queued: bool) -> None:
        """One line naming who sent a prompt or a conversion, and what came
        of it. Ids only: what the prompt holds is the caller's business."""
        who = describe(ask.uid)
        if not queued:
            log.info("%s: workflow convert (HTTP %d, nothing queued) from %s",
                     self.tag, resp.status, who)
            return
        if resp.status != 200 or ask.job_id is None:
            log.info("%s: prompt refused (HTTP %d) from %s", self.tag, resp.status, who)
            return
        pid = json.loads(resp.body).get("prompt_id")
        how = ", converted from a saved graph" if ask.saved_graph else ""
        log.info("%s: prompt %s (job %s%s) from %s", self.tag, pid, ask.job_id, how, who)

    async def post_prompt(self, ask: _Ask) -> web.Response:
        try:
            body = await ask.request.json()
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
            ask.saved_graph = True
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
        # The client's own submit fields go with the prompt; this front's
        # own keys stay here.
        kept = {k: v for k, v in body.items()
                if k not in ("prompt", "prompt_id", "number", "front", "validate")}
        status, answer = await self.core.submit(
            self.tag, ask.uid, [{**kept, "prompt": graph, "prompt_id": pid}])
        if status == 409:
            return _error("invalid_prompt_id", "prompt_id is already in use")
        try:
            number = answer["workflows"][0]["number"]
            ask.job_id = answer["id"]
        except (KeyError, IndexError, TypeError):
            number = None
        if status != 202 or number is None:
            if status in (400, 404) and isinstance(answer, dict) \
                    and "not found" in str(answer.get("error")):
                # Refused to this caller since the request was looked at.
                return web.json_response({"error": f"model '{self.tag}' not found"}, status=404)
            raise Away(f"vramux answered {status} to the submit: {answer}")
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

    async def convert_workflow(self, ask: _Ask) -> web.Response:
        """`POST /workflow/convert`: the prompt a saved graph converts to, in
        a body `/prompt` takes as it is. Nothing is queued."""
        try:
            body = await ask.request.json()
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

    async def _cancel(self, ask: _Ask, pid: str) -> bool:
        """Cancel the prompt a client knows as `pid` if it has not started."""
        for job, wf in await ask.workflows(prompt_id=pid):
            front = wf.get("front") or {}
            if pid in (front.get("prompt_id"), wf.get("prompt_id")):
                if wf["state"] != PENDING:
                    return False
                row = await self.core.cancel(job["id"], wf["index"], ask.who())
                return row is not None and row.get("state") == CANCELLED
        return False

    async def _read_json(self, request: web.Request) -> Any:
        if not request.can_read_body:
            return {}
        try:
            return json.loads(await request.read() or b"{}")
        except ValueError:
            return {}

    async def _stack_queue(self, base: Optional[str]) -> dict:
        server = await self.standin._get_json(f"{base}/queue") if base else None
        return server if isinstance(server, dict) else {}

    async def edit_queue(self, ask: _Ask, rest: str) -> web.StreamResponse:
        """`{delete: [ids]}` and `{clear: true}` cancel what has not started
        on vramux; while the stack runs, the same request goes on to it for
        what it already has."""
        body = await self._read_json(ask.request)
        if isinstance(body, dict):
            named = {p for p in body.get("delete") or [] if isinstance(p, str)}
            on_stack: Optional[set] = None
            for job, wf in await ask.workflows(open=True):
                pid = _id(job, wf)
                if not (body.get("clear") or pid in named or wf.get("prompt_id") in named):
                    continue
                state, stack_id = wf["state"], wf.get("prompt_id")
                if state == PENDING:
                    row = await self.core.cancel(job["id"], wf["index"], ask.who())
                    if row is not None and row.get("state") == RUNNING:
                        # Handed to the stack between the listing and the
                        # cancel: it is the stack's now, and what the stack
                        # has is read again, after the handing over.
                        state, stack_id, on_stack = RUNNING, row.get("prompt_id"), None
                if state == RUNNING:
                    if on_stack is None:
                        # What the stack will drop: its pending rows, never
                        # its running one.
                        on_stack = _ids((await self._stack_queue(await ask.up()))
                                        .get("queue_pending"))
                    if pid in on_stack or stack_id in on_stack:
                        await self.core.cancel(job["id"], wf["index"], ask.who(), withdrawn=True)
        return await self._pass_on(ask, rest)

    async def interrupt(self, ask: _Ask, rest: str) -> web.StreamResponse:
        """A pending prompt named by id is cancelled on vramux. Anything else
        is the running prompt's business, which only a running stack has."""
        body = await self._read_json(ask.request)
        pid = body.get("prompt_id") if isinstance(body, dict) else None
        if pid:
            if isinstance(pid, str) and await self._cancel(ask, pid):
                return web.Response(status=200)
            # Named, and not pending here: only the executing prompt is
            # interrupted, never whatever happens to run. A server that
            # ignores the id would stop the wrong one, so it is not asked.
            base = await ask.up()
            running = _ids((await self._stack_queue(base)).get("queue_running"))
            if pid not in running:
                return web.Response(status=200)
        return await self._pass_on(ask, rest)

    async def _pass_on(self, ask: _Ask, rest: str) -> web.StreamResponse:
        base = await ask.up()
        if base is not None:
            resp = await self.proxy(ask.request, base, rest)
            if resp is not None:
                return resp
        return web.Response(status=200)

    async def upload(self, ask: _Ask, kind: str) -> web.StreamResponse:
        try:
            form = await ask.request.post()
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
        base = await ask.up()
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

    async def _remaining(self, ask: _Ask) -> int:
        """Prompts queued or running on this entry."""
        return sum(1 for _j, w in await ask.workflows(open=True)
                   if w["state"] in (PENDING, RUNNING))

    async def stopped(self, ask: _Ask, method: str, route: str) -> web.Response:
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
                return web.json_response(
                    {"exec_info": {"queue_remaining": await self._remaining(ask)}})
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

    # ---- forwarded ------------------------------------------------------------

    async def proxy(self, request: web.Request, base: str, rest: str,
                    under: str = "") -> Optional[web.StreamResponse]:
        """Forward verbatim: the request's path below `under`, and its query.
        None if the stack could not be reached at all — the caller then
        answers as if it were stopped."""
        # The path and query as they were sent, not as they decode: `rest` is
        # the decoded path, for routing on, and a `%23` or `%26` in a file
        # name would reach the stack as a fragment or a new parameter.
        sent = request.rel_url.raw_path[len(under):]
        if request.rel_url.raw_query_string:
            sent += "?" + request.rel_url.raw_query_string
        url = yarl.URL(base + sent, encoded=True)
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

    async def _up(self, ask: _Ask) -> Optional[str]:
        """`ask.up()` for a socket already open: vramux being away for a
        moment reads as the stack being stopped, not as an error."""
        try:
            return await ask.up()
        except Away:
            return None

    async def websocket(self, ask: _Ask) -> web.WebSocketResponse:
        """The progress socket, kept open across flips.

        While the stack runs it is bridged to the stack's own socket under
        the same client id; while it is stopped it reports the queue and
        waits. The client's socket outlives each bridge, so a browser left
        open sees each render as it happens and holds nothing in flight.
        """
        request = ask.request
        ws = web.WebSocketResponse(heartbeat=30)
        await ws.prepare(request)
        sid = request.query.get("clientId") or uuid.uuid4().hex
        try:
            while not ws.closed:
                base = await self._up(ask)
                if base is not None:
                    await self._bridge(ask, ws, base, sid, request.rel_url.raw_query_string)
                else:
                    await self._hold(ask, ws, sid)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            if not ws.closed:
                await ws.close()
        return ws

    async def _hold(self, ask: _Ask, ws: web.WebSocketResponse, sid: str) -> None:
        """Report the queue until the stack comes up or the client leaves."""
        last = None
        while not ws.closed and await self._up(ask) is None:
            try:
                remaining = await self._remaining(ask)
            except Away:
                remaining = last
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

    async def _bridge(self, ask: _Ask, ws: web.WebSocketResponse, base: str, sid: str,
                      query: str) -> None:
        qs = query if "clientId=" in query else "&".join(p for p in (query, f"clientId={sid}") if p)
        try:
            upstream = await self.standin.session().ws_connect(
                yarl.URL(f"{base}/ws?{qs}", encoded=True), heartbeat=30)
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
            # rely on it: the scheduler stopping the stack ends it. vramux
            # not answering says nothing either way, and ends nothing.
            while True:
                try:
                    if await ask.up() is None:
                        return
                except Away:
                    pass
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

    # ---- the scheduler's side ---------------------------------------------------

    async def scheduler_side(self, request: web.Request, sub: str) -> web.StreamResponse:
        """vramux's scheduler, reaching the stack through this front.

        Its requests are forwarded as they are, with three things done on
        the way: what is held for the stack goes to it the first time the
        scheduler touches it in a render; a finished prompt's outputs are
        copied before its history entry goes back; and a prompt whose copy
        is still being made stays on the queue the scheduler reads.
        """
        if sub in ("", "/"):
            if request.method == "DELETE":
                await self._stack_down()
                return web.json_response({"model": self.tag, "stopping": True})
            return web.json_response({"model": self.tag, "front": "workflow"})
        upstream = (request.headers.get(UPSTREAM_HEADER) or "").rstrip("/")
        since = request.headers.get(SINCE_HEADER)
        if not upstream or not since:
            # Not something the stack said, so not a verdict on a prompt:
            # without both there is no stack to reach and no render to tell
            # from the last.
            log.error("%s: a scheduler request named no %s", self.tag,
                      UPSTREAM_HEADER if not upstream else SINCE_HEADER)
            return self._unreached()
        await self._stack_up(upstream, since)
        method = request.method
        if method == "POST" and sub == "/prompt":
            return await self._prompt_in(request, upstream)
        if method == "GET" and sub.startswith("/history/"):
            return await self._history_out(upstream, sub[len("/history/"):])
        if method == "GET" and sub == "/queue":
            return await self._queue_out(upstream)
        resp = await self.proxy(request, upstream, sub, under=FRONT_STACK)
        return resp if resp is not None else self._unreached()

    @staticmethod
    def _unreached() -> web.Response:
        """The stack did not answer. A gateway's status, which the scheduler
        reads as a stack it could not reach, never as the stack's verdict."""
        return web.json_response({"error": "the stack did not answer"}, status=502)

    async def _stack_up(self, upstream: str, since: str) -> None:
        """The scheduler's first touch of the stack in a render: held uploads
        go to it before anything else does, and a snapshot is begun."""
        async with self._meeting:
            if since == self._since:
                return
            self._forget_render()
            self._since = since
            await self.standin.stack_up(self.tag, upstream)

    async def _stack_down(self) -> None:
        async with self._meeting:
            self._forget_render()
            self._since = None
            await self.standin.stack_down(self.tag)

    def _forget_render(self) -> None:
        for task in self._keeping.values():
            task.cancel()
        self._keeping.clear()
        self._kept.clear()
        self._answered.clear()
        self._marks.clear()

    async def _stack_json(self, method: str, url: str, **kw) -> Optional[Tuple[int, bytes, Any]]:
        """(status, raw body, parsed body or None), or None if unreachable."""
        try:
            async with self.standin.session().request(method, url, **kw) as resp:
                raw = await resp.read()
                status = resp.status
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            log.info("%s: the stack did not answer the scheduler's %s %s (%s)",
                     self.tag, method, url, exc)
            return None
        try:
            return status, raw, json.loads(raw)
        except ValueError:
            return status, raw, None

    @staticmethod
    def _relay(status: int, raw: bytes) -> web.Response:
        return web.Response(status=status, body=raw, content_type="application/json")

    async def _prompt_in(self, request: web.Request, upstream: str) -> web.Response:
        raw = await request.read()
        try:
            sent = json.loads(raw)
        except ValueError:
            sent = None
        got = await self._stack_json("POST", f"{upstream}/prompt", data=raw,
                                     headers={"Content-Type": "application/json"})
        if got is None:
            return self._unreached()
        status, body, answer = got
        if status == 200 and isinstance(answer, dict) and answer.get("prompt_id") \
                and isinstance(sent, dict):
            pid = str(answer["prompt_id"])
            if isinstance(sent.get("prompt_id"), str):
                # The id its client was answered with, should the stack have
                # queued it under another.
                self._answered[pid] = sent["prompt_id"]
            mark = _mark(sent.get("extra_data"))
            if mark is not None:
                self._marks[pid] = mark
        return self._relay(status, body)

    async def _history_out(self, upstream: str, pid: str) -> web.Response:
        if pid in self._kept:
            return web.json_response({pid: self._kept[pid]})
        task = self._keeping.get(pid)
        if task is None:
            got = await self._stack_json("GET", f"{upstream}/history/{pid}")
            if got is None:
                return self._unreached()
            status, raw, body = got
            if status != 200 or not isinstance(body, dict) or not isinstance(body.get(pid), dict):
                return self._relay(status, raw)
            task = self._keeping[pid] = asyncio.create_task(self._keep(upstream, pid, body[pid]))
        done, _ = await asyncio.wait({task}, timeout=KEEP_WAIT)
        if not done:
            # Still copying: not finished yet, as far as the scheduler is
            # to know. The queue below keeps naming it meanwhile.
            return web.json_response({})
        if self._keeping.get(pid) is task:
            del self._keeping[pid]
        if task.cancelled():
            return web.json_response({})
        self._kept[pid] = task.result()
        return web.json_response({pid: self._kept[pid]})

    async def _keep(self, upstream: str, pid: str, entry: dict) -> dict:
        """A finished prompt's history entry, its outputs copied: once the
        stack stops, this front's copy is the only one a client can reach.
        What could not be kept is not claimed, and the entry says so."""
        rows = outputs_of(entry)
        if not rows:
            return entry
        # The scheduler's mark on the prompt says which job it ran as: seen
        # going in, and, for a prompt that went in before this process
        # started, read back from the stack's own record of it.
        row = entry.get("prompt")
        mark = self._marks.get(pid) or _mark(
            row[3] if isinstance(row, list) and len(row) > 3 else None)
        if mark is None:
            log.warning("%s: prompt %s does not say which job it is; its outputs are not kept",
                        self.tag, pid)
            missing = rows
        else:
            try:
                missing = await self.standin.keep_outputs(
                    self.tag, upstream, mark["job"], mark["workflow"], rows)
            except Exception:
                log.exception("%s: keeping the outputs of prompt %s failed", self.tag, pid)
                missing = rows
        if missing:
            entry = without_outputs(entry, missing, self._answered.get(pid, pid))
        return entry

    async def _queue_out(self, upstream: str) -> web.Response:
        got = await self._stack_json("GET", f"{upstream}/queue")
        if got is None:
            return self._unreached()
        status, raw, body = got
        if status != 200 or not isinstance(body, dict) or not self._keeping:
            return self._relay(status, raw)
        listed = {pid for rows in body.values() if isinstance(rows, list) for pid in _ids(rows)}
        running = list(body.get("queue_running") or [])
        # Finished on the stack, its outputs still being copied: running, to
        # the scheduler, until its history entry can be handed over.
        running += [[0, pid, {}, {}, []] for pid in self._keeping if pid not in listed]
        return web.json_response({**body, "queue_running": running})

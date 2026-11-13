"""Ollama-compatible HTTP router on top of the residency arbiter.

Implements the subset of ollama's REST API that the callers on this machine
actually use: /api/tags, /api/show, /api/chat, /api/generate, /api/embeddings,
plus pass-through for /v1/chat/completions etc.

Routing only. The OpenAI↔ollama wire translation lives in `translate.py`; what
is resident on the card is `residency.py`'s business. This file's job is to
turn a request into (spec, upstream URL, payload) and stream the answer back.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp
import yarl
from aiohttp import web

from . import env
from .observer import known_cost_mb
from .lease import (
    DEFAULT_TTL,
    Broker,
    CardUnreadable,
    Closing,
    InvalidRequest,
    LeaseError,
    NoRoom,
    NotGrantable,
    UnknownLease,
)
from .jobs import DONE, FAILED, PENDING, RUNNING
from .peers import FOR_UID, PeerUids, describe, name_uid, named_uid
from .private import front_socket, ours, private
from .registry import ModelRegistry
from .residency import BackendLoading, ClientGone, ResidencyArbiter
from .scheduler import Scheduler
from .translate import (
    _JSON_GRAMMAR,
    _is_load_request,
    _is_unload_request,
    _ollama_messages_to_openai,
    _ollama_options_to_openai,
    _openai_chat_to_ollama,
    _sse_chat_to_ollama_lines,
    _sse_generate_to_ollama_lines,
    _strip_thinking,
    _ts,
)

log = logging.getLogger("vramux.router")


# Longest gap tolerated between bytes from an upstream server. Generous enough
# for a long prefill on a big context, short enough that a wedged backend
# surfaces as an error instead of an unbounded hang.
UPSTREAM_READ_TIMEOUT = env.get_float("UPSTREAM_READ_TIMEOUT", 300.0)

# How often the state feed reads the card while somebody is watching. One
# reading serves every subscriber, so this is a cost per *router*, not per
# console. Nothing samples at all when nobody is subscribed.
EVENT_INTERVAL = max(0.1, env.get_float("EVENT_INTERVAL", 1.0))

# A comment line every this many seconds when nothing has changed, so a dead
# socket surfaces as a write error instead of a console that looks alive and
# is watching a card it lost sight of ten minutes ago.
EVENT_KEEPALIVE = max(EVENT_INTERVAL, env.get_float("EVENT_KEEPALIVE", 15.0))

# How far back `/gpu/history` looks when nobody says, and the most rows it will
# ever return. The cap is a bound on the response, not on the file: a console
# asking for a month of five-minute samples wants a shape, and eight thousand
# points is a shape drawn at a resolution no screen has.
HISTORY_DEFAULT_MINUTES = 60.0
HISTORY_MAX_POINTS = 2000

# How long `GET /gpu/jobs/{id}?wait=1` holds the response when the caller does
# not say, and the most it will hold whatever the caller says. Either way the
# body is the job as it stands, so a client loops rather than tunes this.
JOB_WAIT_DEFAULT = 300.0
JOB_WAIT_MAX = 3600.0

# What a submitter may choose for a prompt id. The stack is handed the prompt
# under it and asked for its history by it, so it is a plain token that
# begins with a letter or a digit: an id that could be read as a path, as
# two, or as `..`, would wedge every render behind it.
_PROMPT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")

# How a workflow with no id of its own is known: by its place in its job.
# Nobody may choose an id of that shape, or one job could answer to another's.
_PLACE_ID = re.compile(r"[0-9a-f]{32}-[0-9]+")

# Seconds a front has to accept a connection on its socket file. It is a
# process on this machine: one that has not taken it by then is not there.
FRONT_CONNECT_TIMEOUT = 5.0


ROUTER: "web.AppKey[Router]" = web.AppKey("router")


class StateFeed:
    """One sampler, many watchers.

    The console streams rather than polls, and streaming is only worth the
    extra endpoint if it costs less than the polling did. That means the card
    is read once per tick no matter how many consoles are attached — a second
    watcher must not double the number of `nvidia-smi` calls this box makes.
    Nothing samples at all while nobody is subscribed, so an idle router is
    exactly as quiet as it was before this existed.

    Subscribers get a one-slot queue and the newest reading wins: a console
    that stalled for ten seconds wants the state of the card now, not ten
    stale frames of what it missed.
    """

    def __init__(self, build, interval: float = EVENT_INTERVAL) -> None:
        self._build = build
        self.interval = interval
        self._subscribers: List[asyncio.Queue] = []
        self._task: Optional[asyncio.Task] = None
        self._last: Optional[dict] = None

    @property
    def watchers(self) -> int:
        return len(self._subscribers)

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=1)
        self._subscribers.append(queue)
        if self._task is None:
            self._task = asyncio.create_task(self._run())
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        if queue in self._subscribers:
            self._subscribers.remove(queue)
        if not self._subscribers and self._task is not None:
            self._task.cancel()
            self._task = None
            # The next subscriber gets a fresh reading rather than whatever the
            # card looked like when the last console quit.
            self._last = None

    async def close(self) -> None:
        task, self._task = self._task, None
        self._subscribers.clear()
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    async def sample_once(self) -> Optional[dict]:
        """Build a payload and hand it to every watcher if it differs.

        Returns what was published, or None when the reading was unchanged.
        Split out from the loop so a test can drive one tick without a timer.
        """
        try:
            payload = await self._build()
        except Exception as exc:  # a feed that dies takes every console with it
            log.debug("state feed sample failed: %s", exc)
            payload = {"error": str(exc)}
        if payload is None:
            payload = {"error": "no GPU visible"}
        if payload == self._last:
            return None
        self._last = payload
        for queue in list(self._subscribers):
            # Drop what the watcher has not read yet: only the newest state is
            # worth delivering, and a slow reader must not stall the sampler.
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                pass
        return payload

    async def _run(self) -> None:
        while True:
            await self.sample_once()
            await asyncio.sleep(self.interval)


class Router:
    def __init__(
        self,
        registry: ModelRegistry,
        arbiter: ResidencyArbiter,
        broker: Optional[Broker] = None,
        scheduler: Optional[Scheduler] = None,
        identity: Optional[PeerUids] = None,
    ) -> None:
        self.registry = registry
        self.arbiter = arbiter
        self.broker = broker
        self.scheduler = scheduler
        # Who is calling, for entries with `allow_uids`. Read only when a
        # route names such an entry, or lists entries while one exists.
        self.identity = identity or PeerUids()
        self._client_session: Optional[aiohttp.ClientSession] = None
        # One session per front, on its socket file. Apart from the session
        # the backends share, so a front that stops answering holds up only
        # what was sent to it.
        self._front_sessions: Dict[int, aiohttp.ClientSession] = {}
        self.feed = StateFeed(self.state_payload)

    async def startup(self, _app: web.Application) -> None:
        # No total timeout — a long generation is legitimate — but a read
        # timeout is essential: a wedged upstream that accepts the connection
        # and then never writes would otherwise hang the caller forever.
        self._client_session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=UPSTREAM_READ_TIMEOUT),
            # Every caller's requests share this session: a cookie a backend
            # set for one of them must not ride along with the next one's.
            cookie_jar=aiohttp.DummyCookieJar(),
        )
        await self.arbiter.reconcile(self.registry.all())
        if self.broker is not None:
            # Expiry only becomes a guarantee once something is sweeping.
            self.broker.start()
        if self.scheduler is not None:
            # After reconcile: the stack a previous process left up is down,
            # so a restored running workflow is looked up on a fresh stack.
            self.scheduler.start()

    async def cleanup(self, _app: web.Application) -> None:
        await self.feed.close()
        if self.scheduler is not None:
            await self.scheduler.close()
        for session in self._front_sessions.values():
            await session.close()
        self._front_sessions.clear()
        if self._client_session:
            await self._client_session.close()
        if self.broker is not None:
            await self.broker.close()
        await self.arbiter.stop()

    # ---- who may see what ------------------------------------------------------

    def caller(self, request) -> Optional[int]:
        """The uid a request is answered as.

        On the port, the owner of the socket it came from, read from the
        kernel's table, and no header is believed. On vramux's socket file
        (`private.py`), which only a process of vramux's own user can open,
        a front names the user it forwards for in `X-Vramux-For-Uid` and is
        answered as them — as nobody when what it names is not a uid, and as
        vramux's own user when it names no one.
        """
        if request is None:
            return None
        if not private(request):
            return self.identity.uid_of(request)
        try:
            return request["vramux_uid"]
        except (KeyError, TypeError):
            pass
        named = request.headers.get(FOR_UID)
        uid = named_uid(named) if named is not None else os.getuid()
        try:
            request["vramux_uid"] = uid
        except TypeError:
            pass
        return uid

    @staticmethod
    def own(request) -> bool:
        """Whether this is vramux's own user speaking for itself: on the
        socket file, naming nobody."""
        return request is not None and private(request) and FOR_UID not in request.headers

    def allowed(self, request, spec) -> bool:
        """Whether this request's caller may reach `spec`.

        An entry without `allow_uids` is everybody's. One with it answers the
        uids it lists and nobody else: a caller whose uid cannot be found is
        refused, and root is not implicitly allowed.
        """
        if spec is None or not spec.allow_uids:
            return True
        uid = self.caller(request)
        ok = uid is not None and uid in spec.allow_uids
        if not ok:
            log.info("refused a caller (uid %s) on %s", uid, spec.tag)
        return ok

    def visible(self, request):
        """A predicate on tags: what this caller may see in a listing."""
        if not any(s.allow_uids for s in self.registry.all()):
            return lambda _tag: True
        uid = self.caller(request)

        def ok(tag) -> bool:
            spec = self.registry.get(tag) if tag else None
            return (spec is None or not spec.allow_uids
                    or (uid is not None and uid in spec.allow_uids))

        return ok

    @staticmethod
    def fronted(spec) -> web.Response:
        """A fronted stack is started by the scheduler and nothing else."""
        return web.json_response({
            "error": f"{spec.tag} runs only for queued work: send prompts to its front "
                     f"(127.0.0.1:{spec.front_port}), or hold it for a person with "
                     f"POST /gpu/jobs/window",
        }, status=409)

    def hidden(self, request, spec) -> bool:
        """True when `spec` must look, to this caller, like a name that does
        not exist: every route then answers exactly as it would for a missing
        one, so a refusal does not tell a stranger the entry is there."""
        return spec is not None and not self.allowed(request, spec)

    def names_hidden(self, visible):
        """A predicate on free text: does it name an entry this caller may
        not see? For what carries a tag only inside a string — a lease's
        owner, which its holder chose."""
        hidden = [s.tag for s in self.registry.all() if s.allow_uids and not visible(s.tag)]
        return lambda text: bool(hidden) and isinstance(text, str) and any(t in text for t in hidden)

    @staticmethod
    def not_found(name: str) -> web.Response:
        return web.json_response({"error": f"model '{name}' not found"}, status=404)

    def _visible_state(self, payload: Optional[dict], visible) -> Optional[dict]:
        """`/gpu/state` with every row a caller may not see taken out.

        The card is shared, so its memory figures stay whole; what goes is
        which entry holds what. A process a hidden entry owns stays on the
        list — its memory is real — with its owner reading "private".
        """
        if payload is None or "residents" not in payload:
            return payload
        out = dict(payload)
        out["residents"] = [t for t in payload["residents"] if visible(t)]
        out["resident_detail"] = [
            r for r in payload.get("resident_detail") or [] if visible(r.get("tag"))
        ]
        loading = payload.get("loading")
        if loading is not None:
            if not visible(loading.get("tag")):
                out["loading"] = None
            elif loading.get("behind") and self.arbiter.render_hold and not visible(
                    self.arbiter.render_hold):
                out["loading"] = {**loading, "behind": "render jobs"}
        out["costs"] = {
            k: v for k, v in (payload.get("costs") or {}).items()
            if not isinstance(v, dict) or visible(v.get("tag"))
        }
        out["processes"] = [
            p if p.get("owner") is None or visible(p["owner"]) else {**p, "owner": "private"}
            for p in payload.get("processes") or []
        ]
        out["unlocated_owners"] = [o for o in payload.get("unlocated_owners") or [] if visible(o)]
        names = self.names_hidden(visible)
        out["leases"] = [l for l in payload.get("leases") or [] if not names(l.get("owner"))]
        if self.scheduler is not None:
            out["scheduler"] = self.scheduler.state(visible)
        return out

    # ---- ollama API surface ---------------------------------------------------

    async def health(self, _request: web.Request) -> web.Response:
        return web.Response(text="Ollama is running")

    async def list_tags(self, request: web.Request) -> web.Response:
        visible = self.visible(request)
        models = [spec.to_ollama_tag_entry() for spec in self.registry.all() if visible(spec.tag)]
        return web.json_response({"models": models})

    async def models(self, request: web.Request) -> web.Response:
        """OpenAI-compatible `/v1/models` — lets a client verify the endpoint and
        enumerate available models. ollama exposes this too."""
        visible = self.visible(request)
        data = [
            {"id": spec.tag, "object": "model", "created": 0, "owned_by": "vramux"}
            for spec in self.registry.all() if visible(spec.tag)
        ]
        # Synthetic "auto" id: resolves to whatever model is currently loaded.
        # Lets side-task callers (auxiliary agent tasks) target the live model
        # without forcing a swap, and keeps endpoint-verification probes happy.
        data.append({"id": "auto", "object": "model", "created": 0, "owned_by": "vramux"})
        return web.json_response({"object": "list", "data": data})

    async def show(self, request: web.Request) -> web.Response:
        body = await request.json()
        name = body.get("name") or body.get("model") or ""
        spec = self._resolve_spec(name, request)
        if not spec or self.hidden(request, spec):
            return self.not_found(name)
        return web.json_response({
            "modelfile": f"FROM {spec.gguf_path or spec.weights_dir or spec.tag}\n",
            "parameters": f"num_ctx {spec.ctx_size}\n",
            "template": "",
            "details": spec.to_ollama_tag_entry()["details"],
            "model_info": {"general.architecture": spec.family or ""},
        })

    async def version(self, _request: web.Request) -> web.Response:
        return web.json_response({"version": "vramux-1"})

    async def ps(self, request: web.Request) -> web.Response:
        """Mimic ollama's `/api/ps` — every model currently loaded.

        A list because admission is no longer one: reporting only the hottest
        resident would tell a client the card is free of a model that is very
        much on it.
        """
        models = []
        visible = self.visible(request)
        for spec in self.arbiter.current_specs:
            if not visible(spec.tag):
                continue
            entry = spec.to_ollama_tag_entry()
            entry["size_vram"] = entry["size"]
            entry["expires_at"] = "0001-01-01T00:00:00Z"
            models.append(entry)
        return web.json_response({"models": models})

    async def gpu_state(self, request: web.Request) -> web.Response:
        """What is on the card right now, with ownership resolved.

        Read-only, and it is the only place ownership can be resolved: the
        observer that knows which PIDs vramux started lives in this process.
        A CLI asking from outside would see every process as foreign.
        """
        if self.arbiter.observer is None:
            return web.json_response({"error": "observation disabled"}, status=503)
        payload = self._visible_state(await self.state_payload(), self.visible(request))
        if payload is None:
            return web.json_response({"error": "no GPU visible"}, status=503)
        return web.json_response(payload)

    async def gpu_events(self, request: web.Request) -> web.StreamResponse:
        """The same state, pushed, for `vramux top`.

        Server-sent events rather than a websocket: this is one-way, and a
        console that can be read with `curl` is a console that can be debugged
        without writing a client first. Every watcher shares one sampler — see
        `StateFeed` — so the second console costs a socket, not a second read
        of the card.
        """
        if self.arbiter.observer is None:
            return web.json_response({"error": "observation disabled"}, status=503)
        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                # Nothing sits in front of this today, but an SSE stream through
                # a buffering proxy arrives in one lump at the end, which reads
                # as a hung console rather than as a proxy problem.
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)
        visible = self.visible(request)
        queue = self.feed.subscribe()
        try:
            # The first frame is the current state, not the next *change*: a
            # console that attaches to an idle card must draw something.
            first = self._visible_state(await self.state_payload(), visible)
            await _sse_write(resp, first if first is not None else {"error": "no GPU visible"})
            last_write = time.monotonic()
            while True:
                try:
                    payload = await asyncio.wait_for(
                        queue.get(), timeout=EVENT_KEEPALIVE
                    )
                except asyncio.TimeoutError:
                    payload = None
                if payload is None:
                    if time.monotonic() - last_write >= EVENT_KEEPALIVE:
                        await resp.write(b": keepalive\n\n")
                        last_write = time.monotonic()
                    continue
                await _sse_write(resp, self._visible_state(payload, visible))
                last_write = time.monotonic()
        except (ConnectionResetError, asyncio.CancelledError):
            # A console quitting is the normal end of this handler, not a fault.
            pass
        finally:
            self.feed.unsubscribe(queue)
        return resp

    async def gpu_history(self, request: web.Request) -> web.Response:
        """What the card has looked like, so a console can draw a shape.

        Read off disk, never off the device: a page redrawing its sparkline
        costs a file read and no `nvidia-smi` call, which is the same argument
        `StateFeed` makes for streaming. It is also why this is a separate
        endpoint rather than a field on `/gpu/state` — history changes once a
        sample interval, and shipping it in every frame would put kilobytes of
        unchanged rows on the wire once a second.

        `interval_s` is returned with the rows because the two are only
        meaningful together: at the default five minutes an hour is twelve
        points, and a caller that does not know the spacing will draw a smooth
        line through data it does not have.
        """
        observer = self.arbiter.observer
        if observer is None:
            return web.json_response({"error": "observation disabled"}, status=503)
        try:
            minutes = float(request.query.get("minutes", HISTORY_DEFAULT_MINUTES))
            limit = int(request.query.get("limit", HISTORY_MAX_POINTS))
        except ValueError:
            return web.json_response(
                {"error": "minutes and limit must be numbers"}, status=400
            )
        if minutes <= 0 or limit <= 0:
            return web.json_response(
                {"error": "minutes and limit must be positive"}, status=400
            )
        rows = observer.history.recent(
            minutes=minutes, limit=min(limit, HISTORY_MAX_POINTS)
        )
        return web.json_response({
            "interval_s": self.broker.sample_interval if self.broker else None,
            "minutes": minutes,
            "rows": rows,
        })

    async def gpu_console(self, _request: web.Request) -> web.Response:
        """The same console as `vramux top`, for a browser.

        One static file, read from disk on each request — it is a few
        kilobytes, and a page that reloads when the file changes is worth more
        than a cached string during the only time anybody edits it. Serving it
        adds no API surface: everything it knows it learns from `/gpu/events`,
        exactly as the terminal console does.
        """
        page = Path(__file__).with_name("console.html")
        try:
            body = page.read_text(encoding="utf-8")
        except OSError as exc:
            log.warning("console page missing at %s: %s", page, exc)
            return web.json_response({"error": "console page not installed"}, status=404)
        return web.Response(text=body, content_type="text/html")

    async def state_payload(self) -> Optional[dict]:
        """The `/gpu/state` body, or None when the card cannot be read.

        One builder for both the poll and the stream. Two would drift, and the
        one that drifted would be the one the console draws from.
        """
        observer = self.arbiter.observer
        if observer is None:
            return None
        snap = await observer.snapshot()
        if snap is None:
            return None
        leases = []
        budget = None
        if self.broker is not None:
            leases = await self.broker.views(snap)
            budget = (await self.broker.budget(snap)).to_json()
        return {
            "device": {
                "index": snap.device.index,
                "name": snap.device.name,
                "total_mb": snap.device.total_mb,
                "used_mb": snap.device.used_mb,
                "free_mb": snap.device.free_mb,
                "unattributed_mb": snap.device.unattributed_mb,
            },
            "recognised_mb": snap.recognised_mb,
            "foreign_mb": snap.foreign_mb,
            "processes": [
                {"pid": a.process.pid, "used_mb": a.process.used_mb,
                 "name": a.process.name, "owner": a.owner}
                for a in snap.attributions
            ],
            "unlocated_owners": snap.unlocated_owners,
            "residents": [r.tag for r in self.arbiter.residents],
            # The same residents with what the console needs to draw a row.
            # Additive: `residents` stays a list of tags because clients on
            # this machine already read it that way.
            "resident_detail": _resident_detail(self.arbiter, observer.cache),
            # A load in progress, so a slow cold container reads as a wait
            # rather than as a card that has stopped answering.
            # Requests parked behind a scheduled render read the same way.
            "loading": self.arbiter.loading or self.arbiter.parked_view,
            "costs": observer.cache.all(),
            # Grants outstanding, and the arithmetic behind them. Residents are
            # accounted for by what the device reports them using, not by a
            # lease — nothing requires a grant to serve a model yet.
            "leases": leases,
            "budget": budget,
            # The card's two tenants: which one holds it, what is queued for
            # the other, the typed bounds, and what a handover costs.
            "scheduler": self.scheduler.state() if self.scheduler else None,
        }

    # ---- render jobs ----------------------------------------------------------

    def _jobs_disabled(self) -> Optional[web.Response]:
        if self.scheduler is None:
            return web.json_response({"error": "render jobs are not enabled"}, status=503)
        return None

    def _job_body(self, job, open_prompts: bool = False) -> dict:
        body = job.to_json(open_prompts=open_prompts)
        body["position"] = self.scheduler.store.position(job)
        return body

    def _submit_bodies(self, spec, prompts):
        """`prompts`, checked: (graphs, what each was submitted with), or the
        refusal. Each is a whole submit body as the workflow server's own
        `/prompt` takes one: the graph under `prompt`, and beside it whatever
        should reach the stack with it. A `prompt_id` is the submitter's to
        choose and is minted when it gives none; either way it is the id the
        stack is handed the prompt under, and it is refused while a job on
        the same model still answers to it."""
        def bad(why: str, status: int = 400) -> web.Response:
            return web.json_response({"error": why}, status=status)

        if not isinstance(prompts, list) or not prompts:
            return bad("prompts must be a non-empty list")
        store = self.scheduler.store
        number = store.next_number()
        graphs, sent, seen = [], [], set()
        for i, item in enumerate(prompts):
            graph = item.get("prompt") if isinstance(item, dict) else None
            if not isinstance(graph, dict) or not graph:
                return bad(f"prompt {i} must be a submit body: a JSON object whose "
                           f"`prompt` is a non-empty JSON object (an API-format prompt)")
            pid = item.get("prompt_id")
            if pid is None:
                pid = str(uuid.uuid4())
            elif not isinstance(pid, str) or not _PROMPT_ID.fullmatch(pid) \
                    or _PLACE_ID.fullmatch(pid):
                return bad(f"prompt {i}: prompt_id must be 1 to 128 letters, digits, "
                           f"dots, dashes or underscores, beginning with a letter or a "
                           f"digit, and not a job id followed by a workflow's number")
            if pid in seen or store.find_prompt(spec.tag, pid):
                return bad(f"prompt_id {pid} is already in use", status=409)
            seen.add(pid)
            graphs.append(graph)
            sent.append({
                "prompt_id": pid, "number": number + i,
                "body": {k: v for k, v in item.items()
                         if k not in ("prompt", "prompt_id", "number")},
            })
        return graphs, sent

    async def job_submit(self, request: web.Request) -> web.Response:
        """Queue a batch of workflows and answer at once, whatever holds the card.

        Submitting never waits on the card: the scheduler decides when the
        batch runs, and `GET /gpu/jobs/{id}?wait=1` is where a caller waits.
        """
        if (refusal := self._jobs_disabled()) is not None:
            return refusal
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "body must be JSON"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "body must be a JSON object"}, status=400)
        model = body.get("model") or ""
        if not isinstance(model, str):
            return web.json_response({"error": "model must be a string"}, status=400)
        spec = self.registry.get(model)
        if spec is None or self.hidden(request, spec):
            return web.json_response({"error": f"model '{model}' not found"}, status=400)
        if not spec.jobs:
            return web.json_response(
                {"error": f"{spec.tag} does not take jobs (no `jobs:` in its config)"},
                status=400,
            )
        workflows = body.get("workflows")
        if workflows is None and "workflow" in body:
            workflows = [body["workflow"]]
        sent = None
        if "prompts" in body:
            if workflows is not None:
                return web.json_response(
                    {"error": "give workflows or prompts, not both"}, status=400,
                )
            checked = self._submit_bodies(spec, body["prompts"])
            if isinstance(checked, web.Response):
                return checked
            workflows, sent = checked
        if not isinstance(workflows, list) or not workflows:
            return web.json_response(
                {"error": "workflows must be a non-empty list"}, status=400,
            )
        for i, wf in enumerate(workflows):
            if not isinstance(wf, dict) or not wf:
                return web.json_response(
                    {"error": f"workflow {i} must be a non-empty JSON object "
                              f"(an API-format prompt)"},
                    status=400,
                )
        uid = self.caller(request)
        job = self.scheduler.store.submit(spec.tag, workflows, fronts=sent, uid=uid)
        log.info("%s: job %s (%d workflow(s)) from %s",
                 spec.tag, job.id, len(workflows), describe(uid))
        self.scheduler.wake()
        answer = {"id": job.id, "state": job.state,
                  "position": self.scheduler.store.position(job)}
        if sent is not None:
            # What each submit body was given, for the submitter to answer
            # its own client with.
            answer["workflows"] = [
                {"index": i, "prompt_id": row["prompt_id"], "number": row["number"]}
                for i, row in enumerate(sent)
            ]
        return web.json_response(answer, status=202)

    async def job_list(self, request: web.Request) -> web.Response:
        """Every job the caller may see, oldest first. Narrowed by:

        - `?model=TAG`: one model's
        - `?open=1`: those with work left
        - `?settled=1`: those with a result, a workflow that finished or
          failed; `&last=N` keeps the N that settled most recently (a job
          with work left counts from when it was queued)
        - `?prompt_id=ID`: the one holding the prompt known by that id — the
          submitter's, the stack's, or `{job id}-{index}` for a workflow
          that has neither
        - `?prompts=1`: adds the graph of each workflow that has not finished
        - `?ids=1`: ids only, for a caller that keeps something beside each

        `model`, `open` and `prompts` together are a model's queue as its
        own API would list it.
        """
        if (refusal := self._jobs_disabled()) is not None:
            return refusal
        visible = self.visible(request)
        query = request.query

        def on(name: str) -> bool:
            return query.get(name) not in (None, "", "0", "false")

        model = query.get("model")
        if model:
            spec = self.registry.get(model)
            model = spec.tag if spec is not None else model
        pid = query.get("prompt_id")

        def holds(job) -> bool:
            return any(
                pid in (w.front_id, w.prompt_id)
                or (not w.front_id and not w.prompt_id and pid == f"{job.id}-{w.index}")
                for w in job.workflows
            )

        jobs = [
            j for j in self.scheduler.store.all()
            if visible(j.model) and (not model or j.model == model)
            and (not on("open") or not j.terminal)
            and (not pid or holds(j))
        ]
        if on("settled"):
            jobs = [j for j in jobs
                    if any(w.state in (DONE, FAILED) for w in j.workflows)]
            last = query.get("last", "")
            if last.isascii() and last.isdigit() and len(last) <= 9:
                # In the order they settled, which is the order a history
                # lists them in; then as every listing is, oldest first.
                recent = sorted(jobs, key=lambda j: j.finished or j.created)[-int(last):] \
                    if int(last) else []
                jobs = [j for j in jobs if j in recent]
        if on("ids"):
            return web.json_response({"jobs": [{"id": j.id, "model": j.model} for j in jobs]})
        return web.json_response(
            {"jobs": [self._job_body(j, open_prompts=on("prompts")) for j in jobs]})

    async def job_get(self, request: web.Request) -> web.Response:
        if (refusal := self._jobs_disabled()) is not None:
            return refusal
        store = self.scheduler.store
        job = store.get(request.match_info["job_id"])
        if job is None or self.hidden(request, self.registry.get(job.model)):
            return web.json_response({"error": "no such job"}, status=404)
        if request.query.get("wait") not in (None, "", "0", "false"):
            try:
                timeout = float(request.query.get("timeout", JOB_WAIT_DEFAULT))
            except ValueError:
                return web.json_response({"error": "timeout must be a number"}, status=400)
            deadline = time.monotonic() + min(max(0.0, timeout), JOB_WAIT_MAX)
            gone = _gone(request)
            while not job.terminal:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if gone is not None and gone():
                    return _client_gone()
                # Woken by every change, and at least once a second to look
                # for a client that has left.
                await store.wait_for_change(min(remaining, 1.0))
        return web.json_response(self._job_body(job))

    async def job_cancel(self, request: web.Request) -> web.Response:
        """Cancel what has not started. A prompt already on the stack runs to
        the end — interrupting it would interrupt whatever the stack is
        running, which need not be ours — and its outputs are kept.

        `?workflow=N` cancels one workflow of the batch instead of all of
        it. With `&withdrawn=1` a workflow already handed to the stack is
        marked withdrawn: its client deleted it from the stack's own queue,
        so when it vanishes from there it is cancelled, not submitted again.
        """
        if (refusal := self._jobs_disabled()) is not None:
            return refusal
        store = self.scheduler.store
        job = store.get(request.match_info["job_id"])
        if job is None or self.hidden(request, self.registry.get(job.model)):
            return web.json_response({"error": "no such job"}, status=404)
        index = request.query.get("workflow")
        if index is None:
            store.cancel(job)
        else:
            if not (index.isascii() and index.isdigit() and len(index) <= 9) \
                    or int(index) >= len(job.workflows):
                return web.json_response({"error": "no such workflow"}, status=404)
            wf = job.workflows[int(index)]
            if wf.state == PENDING:
                store.cancel_workflow(job, wf)
            elif wf.state == RUNNING and \
                    request.query.get("withdrawn") not in (None, "", "0", "false"):
                wf.withdrawn = True
                store.changed()
        self.scheduler.wake()
        return web.json_response(self._job_body(job))

    # ---- fronts ----------------------------------------------------------------

    def _front_view(self, spec) -> dict:
        upstream = self.scheduler.serving(spec.tag) if self.scheduler is not None else None
        return {
            "model": spec.tag,
            "port": spec.front_port,
            # Whether callers are told apart at all: a front need not look
            # its clients up for an entry everybody may reach.
            "private": bool(spec.allow_uids),
            # Where the stack answers while a render has it up, and when
            # that render began. Both None while it is stopped.
            "upstream": upstream,
            "since": self.scheduler.render_since if upstream is not None else None,
        }

    async def front_list(self, request: web.Request) -> web.Response:
        """Every entry with a front: what a front process reads to learn
        which ports to answer on, and for which model.

        A caller is shown the fronts of the entries they may see. vramux's
        own user, on the socket file, is shown all of them, and with them
        `jobs`: the id of every job vramux still keeps — ids only — so a
        front can drop what it kept beside one vramux has forgotten.
        `jobs_loaded` false means the job file could not be read at
        startup: the ids are not all there ever was."""
        if (refusal := self._jobs_disabled()) is not None:
            return refusal
        own = self.own(request)
        visible = self.visible(request)
        body: Dict[str, Any] = {"fronts": [
            self._front_view(s) for s in self.registry.all()
            if s.front_port is not None and (own or visible(s.tag))
        ]}
        if own:
            store = self.scheduler.store
            body["jobs"] = [j.id for j in store.all()]
            body["jobs_loaded"] = store.loaded
        return web.json_response(body)

    async def front_get(self, request: web.Request) -> web.Response:
        """One fronted entry, as its caller may see it: 404, exactly as for
        a missing name, for a caller the entry does not answer."""
        tag = request.match_info["tag"]
        spec = self.registry.get(tag)
        if spec is None or self.hidden(request, spec):
            return self.not_found(tag)
        if spec.front_port is None or self.scheduler is None:
            return web.json_response({"error": f"{tag} is not fronted"}, status=404)
        return web.json_response(self._front_view(spec))

    async def window_open(self, request: web.Request) -> web.Response:
        """Hold render mode for a human at the stack's own UI.

        `jobs: N` holds until N prompts complete (the stack's history grows by
        N); `minutes: T` until its queue has sat empty for T minutes.
        """
        if (refusal := self._jobs_disabled()) is not None:
            return refusal
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "body must be JSON"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "body must be a JSON object"}, status=400)
        model = body.get("model") or ""
        if not isinstance(model, str):
            return web.json_response({"error": "model must be a string"}, status=400)
        spec = self.scheduler.job_spec(model)
        if spec is None or self.hidden(request, spec):
            return web.json_response(
                {"error": f"model '{model}' is not a model that takes jobs"}, status=400,
            )
        if spec.front_port is not None and not await self.scheduler.front_answers(spec):
            # The window is for somebody at the stack's own UI, which is the
            # front's address. Held open with no front, it would keep every
            # other render waiting and move the card whenever one appeared.
            return web.json_response(
                {"error": f"the front of {spec.tag} (127.0.0.1:{spec.front_port}) is not "
                          f"answering, and the stack does not start without it"},
                status=503, headers={"Retry-After": "5"},
            )
        jobs, minutes = body.get("jobs"), body.get("minutes")
        try:
            if (jobs is None) == (minutes is None):
                raise ValueError("give exactly one of jobs or minutes")
            if jobs is not None:
                if isinstance(jobs, bool) or int(jobs) != jobs or jobs < 1:
                    raise ValueError("jobs must be a positive whole number")
                jobs = int(jobs)
            else:
                if isinstance(minutes, bool) or float(minutes) <= 0:
                    raise ValueError("minutes must be a positive number")
                minutes = float(minutes)
        except (TypeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(self.scheduler.open_window(spec, jobs, minutes))

    async def window_close(self, request: web.Request) -> web.Response:
        if (refusal := self._jobs_disabled()) is not None:
            return refusal
        window = self.scheduler.window
        if window is not None:
            if self.hidden(request, self.registry.get(window["model"])):
                # As if no window were open.
                return web.json_response({"closed": False})
        return web.json_response({"closed": self.scheduler.close_window()})

    # ---- leases ---------------------------------------------------------------

    async def lease_acquire(self, request: web.Request) -> web.Response:
        """Grant memory, or say honestly why not.

        `413` is "never, on this card" and `408` is "not within the time you
        gave me". Conflating them would make a misconfigured request wait two
        minutes before failing the way it was always going to.
        """
        if self.broker is None:
            return web.json_response({"error": "leasing disabled"}, status=503)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "body must be JSON"}, status=400)
        pids = body.get("pids") or []
        if body.get("pid") is not None:
            pids = [body["pid"], *pids]
        try:
            lease = await self.broker.acquire(
                mb=body.get("mb"),
                owner=body.get("owner", ""),
                ttl=body.get("ttl", DEFAULT_TTL),
                priority=int(body.get("priority", 5)),
                pids=pids,
                wait=float(body.get("wait", 0) or 0),
            )
        except LeaseError as exc:
            return _lease_error(exc)
        except (TypeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(await self.broker.view(lease))

    async def lease_release(self, request: web.Request) -> web.Response:
        if self.broker is None:
            return web.json_response({"error": "leasing disabled"}, status=503)
        try:
            lease = await self.broker.release(request.match_info["lease_id"])
        except LeaseError as exc:
            return _lease_error(exc)
        return web.json_response({"lease": lease.id, "released": True})

    async def lease_revoke(self, request: web.Request) -> web.Response:
        """Dump a lease by id or owner: stop its holder, then drop it."""
        if self.broker is None:
            return web.json_response({"error": "leasing disabled"}, status=503)
        try:
            result = await self.broker.revoke(request.match_info["lease_id"])
        except LeaseError as exc:
            return _lease_error(exc)
        return web.json_response(result)

    async def lease_dump(self, _request: web.Request) -> web.Response:
        """Revoke every lease, whoever holds it."""
        if self.broker is None:
            return web.json_response({"error": "leasing disabled"}, status=503)
        return web.json_response({"revoked": await self.broker.dump()})

    async def lease_renew(self, request: web.Request) -> web.Response:
        if self.broker is None:
            return web.json_response({"error": "leasing disabled"}, status=503)
        ttl = None
        if request.can_read_body:
            try:
                ttl = (await request.json()).get("ttl")
            except Exception:
                ttl = None
        try:
            lease = await self.broker.renew(request.match_info["lease_id"], ttl)
        except LeaseError as exc:
            return _lease_error(exc)
        return web.json_response(await self.broker.view(lease))

    async def lease_list(self, request: web.Request) -> web.Response:
        if self.broker is None:
            return web.json_response({"error": "leasing disabled"}, status=503)
        names = self.names_hidden(self.visible(request))
        try:
            leases = [l for l in await self.broker.views() if not names(l.get("owner"))]
            return web.json_response({"leases": leases})
        except LeaseError as exc:
            return _lease_error(exc)

    async def evict(self, request: web.Request) -> web.Response:
        """Drop a named resident by hand. Idle models unload themselves; this
        is for the times you want the card back now."""
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "body must be JSON"}, status=400)
        tag = body.get("tag") or ""
        if not tag:
            return web.json_response({"error": "tag is required"}, status=400)
        if self.hidden(request, self.registry.get(tag)):
            return web.json_response({"error": f"{tag} is not resident"}, status=404)
        if self._scheduler_holds(tag):
            # Evicting it would stop a render mid-workflow after the drain
            # timeout; the scheduler gives the card back when the batch ends.
            return self._held(tag)
        evicted = await self.arbiter.evict(tag)
        if not evicted:
            return web.json_response({"error": f"{tag} is not resident"}, status=404)
        return web.json_response({"tag": tag, "evicted": True})

    async def pull(self, _request: web.Request) -> web.Response:
        # Models are managed out-of-band (GGUFs are local files). No-op success.
        return web.json_response({"status": "success"})

    async def delete(self, _request: web.Request) -> web.Response:
        return web.json_response({"status": "success"})

    def _resolve_spec(self, model: str, request=None):
        """Map a request's model name to a ModelSpec.

        The sentinel ``"auto"`` means "serve with whatever model is currently
        loaded, without forcing a swap." Auxiliary/side-task callers
        (compression, title-gen, session-search) use it so they ride the live
        model instead of thrashing the card. When the server is idle (nothing
        loaded) it falls back to the first registered model — which is the
        small/fast one by convention, a sensible default for side tasks.

        Never a fronted stack — it is the scheduler's to start, and mid-render
        it is the hottest resident — and never an entry this caller may not
        see. Either would turn a side task into a refusal instead of a park
        behind the render."""
        if model == "auto":
            def usable(spec) -> bool:
                return spec.front_port is None and not self.hidden(request, spec)

            for cur in self.arbiter.current_specs:
                if usable(cur):
                    return cur
            return next((s for s in self.registry.all() if usable(s)), None)
        return self.registry.get(model)

    def _scheduler_holds(self, tag: str) -> bool:
        """Whether the render scheduler holds `tag` on the card right now."""
        if self.arbiter.render_hold == tag:
            return True
        return any(r.tag == tag and r.scheduled for r in self.arbiter.residents)

    @staticmethod
    def _held(tag: str) -> web.Response:
        return web.json_response(
            {"error": f"{tag} is running render jobs; it is stopped when they finish — "
                      f"try again then"},
            status=409, headers={"Retry-After": "30"},
        )

    async def chat(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        model = body.get("model", "")
        spec = self._resolve_spec(model, request)
        if not spec or self.hidden(request, spec):
            return self.not_found(model)
        if _is_unload_request(body):
            return await self._handle_unload(model, spec)
        if spec.front_port is not None:
            return self.fronted(spec)
        if _is_load_request(body):
            return await self._handle_load(model, spec, request)
        try:
            await self.arbiter.acquire(spec, gone=_gone(request))
        except BackendLoading as exc:
            return _still_loading(exc)
        except ClientGone:
            return _client_gone()
        try:
            stream = bool(body.get("stream", True))
            upstream_payload = {
                "model": spec.served_name,
                "messages": _ollama_messages_to_openai(body.get("messages", [])),
                "stream": stream,
                **_ollama_options_to_openai(body.get("options") or {}),
            }
            if body.get("format") == "json":
                upstream_payload["response_format"] = {"type": "json_object"}
            # ollama's `think: false` disables qwen3-style thinking mode. llama-server
            # exposes this via the chat template's `enable_thinking` kwarg (qwen3
            # templates honor it); forward unconditionally when the caller asks.
            if body.get("think") is False:
                upstream_payload["chat_template_kwargs"] = {"enable_thinking": False}
            tools = body.get("tools")
            if tools:
                upstream_payload["tools"] = tools

            upstream_url = f"{self.arbiter.upstream_for(spec.tag)}/v1/chat/completions"
            return await self._proxy_openai_chat(request, upstream_url, upstream_payload, spec.tag, stream)
        finally:
            self.arbiter.release(spec.tag)

    async def generate(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        model = body.get("model", "")
        spec = self._resolve_spec(model, request)
        if not spec or self.hidden(request, spec):
            return self.not_found(model)
        if _is_unload_request(body):
            return await self._handle_unload(model, spec)
        if spec.front_port is not None:
            return self.fronted(spec)
        if _is_load_request(body):
            return await self._handle_load(model, spec, request)
        try:
            await self.arbiter.acquire(spec, gone=_gone(request))
        except BackendLoading as exc:
            return _still_loading(exc)
        except ClientGone:
            return _client_gone()
        try:
            stream = bool(body.get("stream", True))
            want_json = body.get("format") == "json"
            upstream_payload = {
                "model": spec.served_name,
                "prompt": body.get("prompt", ""),
                "stream": stream,
                **_ollama_options_to_openai(body.get("options") or {}),
            }
            if want_json:
                # /v1/completions doesn't accept response_format; constrain via GBNF.
                upstream_payload["grammar"] = _JSON_GRAMMAR
            upstream_url = f"{self.arbiter.upstream_for(spec.tag)}/v1/completions"
            return await self._proxy_openai_generate(
                request, upstream_url, upstream_payload, spec.tag, stream, strip_thinking=want_json,
            )
        finally:
            self.arbiter.release(spec.tag)

    async def embeddings(self, request: web.Request) -> web.Response:
        body = await request.json()
        model = body.get("model", "")
        spec = self._resolve_spec(model, request)
        if not spec or self.hidden(request, spec):
            return self.not_found(model)
        if spec.front_port is not None:
            return self.fronted(spec)
        try:
            await self.arbiter.acquire(spec, gone=_gone(request))
        except BackendLoading as exc:
            return _still_loading(exc)
        except ClientGone:
            return _client_gone()
        try:
            inp = body.get("prompt") or body.get("input") or ""
            upstream_payload = {"model": spec.served_name, "input": inp}
            assert self._client_session is not None
            async with self._client_session.post(f"{self.arbiter.upstream_for(spec.tag)}/v1/embeddings", json=upstream_payload) as resp:
                data = await resp.json()
            # ollama shape: {"embedding": [...]}  (single)  or {"embeddings": [[...]]}
            if isinstance(data.get("data"), list) and data["data"]:
                first = data["data"][0].get("embedding", [])
                return web.json_response({"embedding": first, "embeddings": [d.get("embedding", []) for d in data["data"]]})
            return web.json_response({"embedding": [], "embeddings": []})
        finally:
            self.arbiter.release(spec.tag)

    async def _handle_load(self, model: str, spec, request=None) -> web.Response:
        """Load one model and answer — ollama's empty-prompt warm-up.

        Admission runs in full: room is made, the backend comes up, health is
        waited on. Nothing is sent upstream, so this is also the load path for
        a backend that speaks no chat API at all: what it does answer to is
        reached on its own port afterwards, or through `/m/{tag}/...`.
        """
        try:
            await self.arbiter.acquire(spec, gone=_gone(request))
        except BackendLoading as exc:
            return _still_loading(exc)
        except ClientGone:
            return _client_gone()
        self.arbiter.release(spec.tag)
        return web.json_response({
            "model": model,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "response": "",
            "done": True,
            "done_reason": "load",
        })

    async def _handle_unload(self, model: str, spec=None) -> web.Response:
        """Unload one model — ollama's `keep_alive: 0`. Returns ollama's shape.

        Named, not "everything". With one resident the two were the same
        thing; with two, tearing the card down because a client finished with
        one of them takes the other model out from under whoever was using it.
        A tag that is not resident is a no-op that still answers `done`, which
        is what a client asking for memory it is not holding should hear.
        """
        if spec is not None and self._scheduler_holds(spec.tag):
            return self._held(spec.tag)
        if spec is None:
            await self.arbiter.stop()
        else:
            await self.arbiter.evict(spec.tag)
        return web.json_response({
            "model": model,
            "created_at": _ts(),
            "response": "",
            "done": True,
            "done_reason": "unload",
        })

    # ---- OpenAI passthrough (some callers use /v1 directly) -------------------

    async def openai_passthrough(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        model = body.get("model", "")
        spec = self._resolve_spec(model, request)
        if not spec or self.hidden(request, spec):
            return self.not_found(model)
        if spec.front_port is not None:
            return self.fronted(spec)
        try:
            await self.arbiter.acquire(spec, gone=_gone(request))
        except BackendLoading as exc:
            return _still_loading(exc)
        except ClientGone:
            return _client_gone()
        try:
            body["model"] = spec.served_name

            upstream_url = f"{self.arbiter.upstream_for(spec.tag)}{request.path}"
            assert self._client_session is not None
            async with self._client_session.post(upstream_url, json=body) as upstream:
                resp = web.StreamResponse(status=upstream.status, headers={"Content-Type": upstream.headers.get("Content-Type", "application/json")})
                await resp.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await resp.write(chunk)
                await resp.write_eof()
                return resp
        finally:
            self.arbiter.release(spec.tag)

    # ---- generic per-model proxy ----------------------------------------------

    # Hop-by-hop headers, and the ones the proxy sets itself.
    _PROXY_DROP = frozenset({
        "host", "connection", "keep-alive", "transfer-encoding", "upgrade",
        "proxy-authorization", "proxy-authenticate", "te", "trailer",
        "content-length",
    })

    async def model_proxy(self, request: web.Request) -> web.StreamResponse:
        """`/m/{tag}/{path}` — any request, to whatever `tag` serves.

        For a backend whose API is not a chat API (an image stack, say), this
        is the route that makes it a vramux resident like any other: the
        request admits the model, room is made for it, and the request is then
        forwarded verbatim — method, query, headers, body — and the response
        streamed back. In flight, the resident cannot be evicted underneath
        the caller, same as a chat completion.

        Websockets are not proxied; a UI that needs one talks to the backend's
        own port after loading it here or via an empty `/api/generate`.

        A fronted entry is the exception to all of it: the request goes to
        its front, which answers as it does on its own port — nothing is
        admitted, nothing loads, and a websocket is carried.
        """
        tag = request.match_info["tag"]
        spec = self.registry.get(tag)
        if not spec or self.hidden(request, spec):
            return self.not_found(tag)
        if spec.private and not spec.allow_uids:
            return web.json_response(
                {"error": f"{tag} is private: reach it on its own port, not through vramux"},
                status=403,
            )
        if spec.front_port is not None:
            # The same answers as its front port: polling never loads it.
            return await self._to_front(request, spec)
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return web.json_response(
                {"error": "websockets are not proxied; use the backend's own port"},
                status=501,
            )
        try:
            await self.arbiter.acquire(spec, gone=_gone(request))
        except BackendLoading as exc:
            return _still_loading(exc)
        except ClientGone:
            return _client_gone()
        try:
            upstream_url = yarl.URL(
                self.arbiter.upstream_for(spec.tag) + _raw_rest(request), encoded=True)
            headers = {
                k: v for k, v in request.headers.items()
                if k.lower() not in self._PROXY_DROP
            }
            body = await request.read()
            assert self._client_session is not None
            async with self._client_session.request(
                request.method, upstream_url, headers=headers, data=body or None,
            ) as upstream:
                out_headers = {
                    k: v for k, v in upstream.headers.items()
                    if k.lower() not in self._PROXY_DROP
                }
                resp = web.StreamResponse(status=upstream.status, headers=out_headers)
                await resp.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await resp.write(chunk)
                await resp.write_eof()
                return resp
        finally:
            self.arbiter.release(spec.tag)

    def _front_session(self, spec) -> aiohttp.ClientSession:
        session = self._front_sessions.get(spec.front_port)
        if session is None or session.closed:
            session = self._front_sessions[spec.front_port] = aiohttp.ClientSession(
                connector=aiohttp.UnixConnector(path=str(front_socket(spec.front_port))),
                timeout=aiohttp.ClientTimeout(
                    total=None, sock_connect=FRONT_CONNECT_TIMEOUT,
                    sock_read=UPSTREAM_READ_TIMEOUT),
                # One session for every caller's requests: what the front
                # sets for one of them is not sent with the next one's.
                cookie_jar=aiohttp.DummyCookieJar(),
            )
        return session

    async def _to_front(self, request: web.Request, spec) -> web.StreamResponse:
        """Hand a request to `spec`'s front, saying who it is from.

        On the front's socket file, never its port: whoever answers there is
        a process of vramux's own user, and what a caller sent goes to nobody
        else. The front is another process: one that is away is a 502, not a
        load."""
        # The path and query as they were sent, not as they decode: a `%23`
        # in a file name must reach the front as one.
        url = yarl.URL("http://front" + _raw_rest(request), encoded=True)
        who = {FOR_UID: name_uid(self.caller(request))}
        session = self._front_session(spec)
        try:
            if not ours(front_socket(spec.front_port)):
                # No file, or one that is not this user's in a directory
                # closed to everybody else: nothing there is a front of ours.
                raise OSError("no socket file of its own to reach it on")
            if request.headers.get("Upgrade", "").lower() == "websocket":
                return await self._front_socket(request, session, url, who)
            # A caller's own word on who it is, or on where a stack is, goes
            # no further: those are vramux's to say to a front.
            headers = {
                k: v for k, v in request.headers.items()
                if k.lower() not in self._PROXY_DROP and not k.lower().startswith("x-vramux-")
            }
            body = await request.read()
            upstream = await session.request(
                request.method, url, headers={**headers, **who}, data=body or None,
                allow_redirects=False,
            )
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
            log.warning("%s: its front (127.0.0.1:%d) is not answering: %s",
                        spec.tag, spec.front_port, exc)
            return web.json_response(
                {"error": f"the front of {spec.tag} (127.0.0.1:{spec.front_port}) "
                          f"is not answering"},
                status=502, headers={"Retry-After": "5"},
            )
        async with upstream:
            out_headers = {
                k: v for k, v in upstream.headers.items()
                if k.lower() not in self._PROXY_DROP
            }
            if upstream.content_length == 0:
                # An answer with nothing in it goes on as one: streamed, it
                # would gain a content type the front never gave it.
                return web.Response(status=upstream.status, headers=out_headers)
            resp = web.StreamResponse(status=upstream.status, headers=out_headers)
            await resp.prepare(request)
            try:
                async for chunk in upstream.content.iter_any():
                    await resp.write(chunk)
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass  # the front went away mid-answer; the client sees it cut short
            await resp.write_eof()
            return resp

    async def _front_socket(self, request: web.Request, session: aiohttp.ClientSession,
                            url: yarl.URL, who: Dict[str, str]) -> web.StreamResponse:
        """A websocket to a front, carried both ways until either end closes."""
        ws = web.WebSocketResponse(heartbeat=30)
        if not ws.can_prepare(request).ok:
            # Not a handshake the client can finish: nothing is opened for it.
            return web.json_response({"error": "not a websocket handshake"}, status=400)
        try:
            upstream = await session.ws_connect(url, headers=who, heartbeat=30)
        except aiohttp.WSServerHandshakeError as exc:
            # The front answered, and not with a socket: its status stands.
            return web.json_response({"error": exc.message}, status=exc.status)
        try:
            await ws.prepare(request)

            async def pump(src, dst) -> None:
                async for msg in src:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        await dst.send_str(msg.data)
                    elif msg.type == aiohttp.WSMsgType.BINARY:
                        await dst.send_bytes(msg.data)
                    else:
                        break

            tasks = [asyncio.create_task(pump(upstream, ws)),
                     asyncio.create_task(pump(ws, upstream))]
            try:
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            await upstream.close()
            if ws.prepared and not ws.closed:
                await ws.close()
        return ws

    # ---- helpers -------------------------------------------------------------

    async def _proxy_openai_chat(
        self,
        request: web.Request,
        upstream_url: str,
        payload: Dict[str, Any],
        model_tag: str,
        stream: bool,
    ) -> web.StreamResponse:
        assert self._client_session is not None
        if not stream:
            async with self._client_session.post(upstream_url, json=payload) as upstream:
                upstream_data = await upstream.json()
            return web.json_response(_openai_chat_to_ollama(upstream_data, model_tag))

        resp = web.StreamResponse(status=200, headers={"Content-Type": "application/x-ndjson"})
        await resp.prepare(request)
        async with self._client_session.post(upstream_url, json=payload) as upstream:
            async for ollama_line in _sse_chat_to_ollama_lines(upstream.content, model_tag):
                await resp.write(ollama_line)
        await resp.write_eof()
        return resp

    async def _proxy_openai_generate(
        self,
        request: web.Request,
        upstream_url: str,
        payload: Dict[str, Any],
        model_tag: str,
        stream: bool,
        strip_thinking: bool = False,
    ) -> web.StreamResponse:
        assert self._client_session is not None
        if not stream:
            async with self._client_session.post(upstream_url, json=payload) as upstream:
                upstream_data = await upstream.json()
            text = "".join(c.get("text", "") for c in upstream_data.get("choices", []))
            if strip_thinking:
                text = _strip_thinking(text)
            return web.json_response({
                "model": model_tag,
                "created_at": _ts(),
                "response": text,
                "done": True,
                "done_reason": "stop",
            })

        resp = web.StreamResponse(status=200, headers={"Content-Type": "application/x-ndjson"})
        await resp.prepare(request)
        async with self._client_session.post(upstream_url, json=payload) as upstream:
            async for ollama_line in _sse_generate_to_ollama_lines(upstream.content, model_tag):
                await resp.write(ollama_line)
        await resp.write_eof()
        return resp


async def _sse_write(resp: web.StreamResponse, payload: dict) -> None:
    """One server-sent event. Named, so a browser can `addEventListener`."""
    await resp.write(b"event: state\ndata: " + json.dumps(payload).encode() + b"\n\n")


def _resident_detail(arbiter, cache) -> List[dict]:
    """Each resident as the console draws it.

    `last_use` is an absolute timestamp rather than an idle counter on purpose:
    an age recomputed here would tick every second, and a payload that never
    repeats turns "publish only when the state changed" into "publish always".
    The console subtracts it from its own clock — the same clock, since a
    consumer of this endpoint is on the machine the card is in.
    """
    now_mono = time.monotonic()
    now_wall = time.time()

    def wall(mono):
        if not mono:
            return None
        return datetime.fromtimestamp(
            now_wall - (now_mono - mono), timezone.utc
        ).isoformat(timespec="seconds")

    rows = []
    for resident in sorted(arbiter.residents, key=lambda r: -r.last_active):
        rows.append({
            "tag": resident.tag,
            "port": resident.port,
            "inflight": resident.inflight,
            "last_use": wall(resident.last_use),
            # Held by the render scheduler: busy for the whole render, though
            # its prompts never touch `last_use`. Since the flip.
            "rendering": resident.scheduled,
            "render_since": wall(resident.scheduled_since) if resident.scheduled else None,
            # What it is believed to cost — measured or declared. None means
            # nothing knows, which is also why it is being served alone.
            "cost_mb": known_cost_mb(cache, resident.spec),
            # Only when it is not the default build: the exception is the
            # operational fact, and the common case stays quiet.
            "server_bin": str(resident.spec.server_bin) if resident.spec.server_bin else None,
        })
    return rows


def _raw_rest(request: web.Request) -> str:
    """What follows `/m/{tag}`, path and query, as the caller sent them:
    `/m/{tag}/view?filename=a%23b` gives `/view?filename=a%23b`.

    What is passed on is the raw form, never the decoded one: a `%23` or a
    `%26` in a file name decodes to `#` or `&`, which the next hop reads as
    a fragment or a new parameter, and the file cannot be asked for."""
    raw = request.rel_url.raw_path.split("/", 3)
    out = "/" + (raw[3] if len(raw) > 3 else "")
    if request.rel_url.raw_query_string:
        out += "?" + request.rel_url.raw_query_string
    return out


def _gone(request):
    """A callable saying whether `request`'s client has left, or None.

    aiohttp does not cancel a handler when its client disconnects, so a
    request parked behind a render would otherwise wait out the render for
    nobody — and count toward the latency bound while it did.
    """
    if request is None or not hasattr(request, "transport"):
        return None

    def gone() -> bool:
        transport = request.transport
        return transport is None or transport.is_closing()

    return gone


def _client_gone() -> web.Response:
    # Nobody is listening; the status is for the access log.
    return web.json_response({"error": "client went away"}, status=499)


def _still_loading(exc: BackendLoading) -> web.Response:
    """503 with a reason, instead of a socket that never answers.

    `Retry-After` is deliberately short: whatever is loading is nearly always
    about to finish, and the caller should come back rather than fail over.
    """
    log.warning("refusing a request: %s", exc)
    return web.json_response(
        {"error": str(exc)}, status=503, headers={"Retry-After": "10"}
    )


_LEASE_STATUS = {
    InvalidRequest: 400,
    UnknownLease: 404,
    NoRoom: 408,
    NotGrantable: 413,
    CardUnreadable: 503,
    Closing: 503,
}


def _lease_error(exc: LeaseError) -> web.Response:
    status = _LEASE_STATUS.get(type(exc), 400)
    if status >= 500 or status == 408:
        log.warning("lease request refused (%d): %s", status, exc)
    return web.json_response({"error": str(exc)}, status=status)


def make_app(
    registry: ModelRegistry,
    arbiter: ResidencyArbiter,
    broker: Optional[Broker] = None,
    scheduler: Optional[Scheduler] = None,
    identity: Optional[PeerUids] = None,
) -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    r = Router(registry, arbiter, broker, scheduler, identity)
    # Reachable from the app so a test can look at the state feed's watchers
    # without going through a socket to ask.
    app[ROUTER] = r
    app.on_startup.append(r.startup)
    app.on_cleanup.append(r.cleanup)
    app.router.add_get("/", r.health)
    app.router.add_get("/api/version", r.version)
    app.router.add_get("/api/tags", r.list_tags)
    app.router.add_get("/api/ps", r.ps)
    app.router.add_get("/gpu/state", r.gpu_state)
    app.router.add_get("/gpu/events", r.gpu_events)
    app.router.add_get("/gpu/history", r.gpu_history)
    app.router.add_get("/gpu/console", r.gpu_console)
    app.router.add_get("/gpu/lease", r.lease_list)
    app.router.add_post("/gpu/lease", r.lease_acquire)
    app.router.add_delete("/gpu/lease/{lease_id}", r.lease_release)
    app.router.add_post("/gpu/lease/{lease_id}/renew", r.lease_renew)
    app.router.add_post("/gpu/lease/{lease_id}/revoke", r.lease_revoke)
    app.router.add_post("/gpu/dump", r.lease_dump)
    app.router.add_post("/gpu/evict", r.evict)
    # The window routes before `{job_id}`, which would otherwise match them.
    app.router.add_post("/gpu/jobs/window", r.window_open)
    app.router.add_delete("/gpu/jobs/window", r.window_close)
    app.router.add_post("/gpu/jobs", r.job_submit)
    app.router.add_get("/gpu/jobs", r.job_list)
    app.router.add_get("/gpu/jobs/{job_id}", r.job_get)
    app.router.add_delete("/gpu/jobs/{job_id}", r.job_cancel)
    app.router.add_get("/gpu/fronts", r.front_list)
    app.router.add_get("/gpu/fronts/{tag}", r.front_get)
    app.router.add_post("/api/show", r.show)
    app.router.add_post("/api/chat", r.chat)
    app.router.add_post("/api/generate", r.generate)
    app.router.add_post("/api/embeddings", r.embeddings)
    app.router.add_post("/api/embed", r.embeddings)
    app.router.add_post("/api/pull", r.pull)
    app.router.add_delete("/api/delete", r.delete)
    app.router.add_get("/v1/models", r.models)
    app.router.add_post("/v1/chat/completions", r.openai_passthrough)
    app.router.add_post("/v1/completions", r.openai_passthrough)
    app.router.add_post("/v1/embeddings", r.openai_passthrough)
    # Decision models: llama-server scores the caller's options in one pass
    # and answers with probabilities. Same shape as the rest of /v1 — a
    # `model` field to resolve, a JSON body passed through.
    app.router.add_post("/v1/systemone", r.openai_passthrough)
    app.router.add_route("*", "/m/{tag}/{path:.*}", r.model_proxy)
    return app

"""The front: a workflow server's API on a front port, answered while the
stack is stopped and forwarded while vramux's scheduler has it running.

Two programs, as in life: a real vramux app on one socket, and the front on
the entry's `front_port`, which knows vramux only by its address. The
arbiter is the fake one vramux's scheduler tests use, so its event log is
the record of every start and stop; the workflow server is a real aiohttp
app.
"""

from __future__ import annotations

import asyncio
import logging
import os
import pwd
import socket
import stat

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from vramux import jobs as jobs_mod, residency, scheduler as sched_mod
from vramux.jobs import CANCELLED, DONE, PENDING, JobStore
from vramux.router import ROUTER, make_app
from vramux.scheduler import RENDER, Scheduler

from workflow_front import front as front_mod, standin as standin_mod
from workflow_front.core import SELF, Core
from workflow_front.front import FRONT_STACK, Front
from workflow_front.peers import FOR_UID, PeerUids, name_uid
from workflow_front.serve import Fronts
from workflow_front.standin import StandIn

# vramux's own test helpers (its tests directory is on the path): the guard
# that keeps a test away from this machine's configuration and containers,
# and the fakes its scheduler tests drive.
from conftest import no_live_config  # noqa: F401
from test_workflow import DEFS, basic, node
from test_residency import spec
from test_scheduler import STACK, FakeStack, Reg, StackArbiter, stack_spec, until

LLM = "llm:27b"
MINE_ID = "0b6c1f0e-5a1d-4c55-9a1e-6f3d2c1b0a99"
GRAPH = {"3": {"class_type": "KSampler", "inputs": {}}, "9": {"class_type": "SaveImage", "inputs": {}}}


class FrontStack(FakeStack):
    """A workflow server with the routes a client polls, uploads and a socket."""

    def __init__(self) -> None:
        super().__init__()
        self.bodies = []        # every /prompt body, as sent
        self.order = []         # ("upload", name) and ("prompt", id), in arrival order
        self.uploads = {}
        self.passed = []        # (path, body) of /queue and /interrupt posts

    def app(self) -> web.Application:
        app = super().app()
        app.router.add_get("/object_info", self.json({"KSampler": {"name": "KSampler"},
                                                      "SaveImage": {"name": "SaveImage"}}))
        app.router.add_get("/embeddings", self.json(["emb-a"]))
        app.router.add_get("/extensions", self.extensions)
        app.router.add_get("/models", self.json(["checkpoints", "loras"]))
        app.router.add_get("/models/checkpoints", self.json(["sd.safetensors"]))
        app.router.add_get("/models/loras", self.json(["a.safetensors"]))
        app.router.add_get("/view", self.view)
        app.router.add_post("/upload/image", self.upload)
        app.router.add_post("/queue", self.record)
        app.router.add_post("/interrupt", self.record)
        app.router.add_get("/ws", self.ws)
        return app

    async def extensions(self, _request):
        if getattr(self, "snapshot_gate", None) is not None:
            await self.snapshot_gate.wait()
        return web.json_response(["/extensions/core/x.js"])

    @staticmethod
    def json(body):
        async def handler(_request):
            return web.json_response(body)
        return handler

    async def get_stats(self, _request):
        return web.json_response({"system": {"os": "posix"}, "devices": [{"name": "card"}]})

    async def post_prompt(self, request):
        body = await request.json()
        self.bodies.append(body)
        n = self._n
        self._n += 1
        self.prompts.append(body["prompt"])
        if n in self.refuse:
            return web.json_response(
                {"error": {"message": "Prompt outputs failed validation"},
                 "node_errors": {"3": "bad"}}, status=400,
            )
        if n in getattr(self, "crash", ()):
            # What the server's error middleware answers when /prompt raises.
            return web.Response(status=500, text="500 Internal Server Error\n\n"
                                "Server got itself in trouble")
        if n in getattr(self, "garbled", ()):
            return web.Response(status=200, text="queued, probably")
        pid = (None if getattr(self, "ignore_ids", False) else body.get("prompt_id")) or f"p{n}"
        self.order.append(("prompt", pid))
        self.extra[pid] = dict(body.get("extra_data") or {})
        self.queue.append([n, pid])
        asyncio.get_running_loop().create_task(self._render(n, pid))
        return web.json_response({"prompt_id": pid, "number": n, "node_errors": {}})

    async def view(self, request):
        self.view_hits = getattr(self, "view_hits", 0) + 1
        if getattr(self, "view_gate", None) is not None:
            await self.view_gate.wait()
        if request.query["filename"] in getattr(self, "broken_views", ()):
            return web.Response(status=500)
        return web.Response(body=b"png:" + request.query["filename"].encode(),
                            content_type="image/png")

    async def upload(self, request):
        if getattr(self, "upload_gate", None) is not None:
            await self.upload_gate.wait()
        form = await request.post()
        image = form["image"]
        self.uploads[image.filename] = image.file.read()
        self.order.append(("upload", image.filename))
        return web.json_response({"name": image.filename, "subfolder": "", "type": "input"})

    async def record(self, request):
        body = await request.json()
        self.passed.append((request.path, body))
        if request.path == "/queue":
            # As the server does: only pending rows can be deleted.
            gone = set(body.get("delete") or [])
            self.deleted = getattr(self, "deleted", set()) | gone
            self.queue = self.queue[:1] + [row for row in self.queue[1:] if row[1] not in gone]
        return web.Response(status=200)

    async def _render(self, n, pid):
        if self.gate is not None:
            await self.gate.wait()
        if pid in getattr(self, "deleted", ()):
            return
        await asyncio.sleep(self.render_s)
        self.complete(pid, error=n in self.fail)

    async def ws(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"type": "hello", "sid": request.query.get("clientId")})
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                await ws.send_str("echo:" + msg.data)
        return ws


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(residency, "_BUSY_POLL", 0.01)
    monkeypatch.setattr(sched_mod, "_TICK", 0.02)
    monkeypatch.setattr(sched_mod, "_HISTORY_POLL", 0.01)
    monkeypatch.setattr(sched_mod, "_WINDOW_POLL", 0.02)
    monkeypatch.setattr(sched_mod, "_HANDOVER_POLL", 0.01)
    monkeypatch.setattr(sched_mod, "_FLIP_RETRY", 0.1)
    monkeypatch.setattr(front_mod, "_WS_POLL", 0.02)
    # Nothing flips until a test says so.
    monkeypatch.setattr(sched_mod, "QUIET_GRACE", 3600.0)


class Rig:
    pass


class Who:
    """Whom the test's requests are made for.

    The test process is the user vramux and the front run as, so both take
    its word for whom it forwards: a uid, or None for a caller nobody could
    find. Left at `SELF` it names nobody and is answered as itself, its
    socket looked up in the kernel's table like any client's."""

    uid = SELF


class Client:
    """A client of one address that says, on every request, who it is for."""

    def __init__(self, base: str, who: Who) -> None:
        self.base = base
        self.who = who
        self.session = aiohttp.ClientSession()

    def _kw(self, kw):
        if self.who.uid is not SELF:
            kw["headers"] = {**(kw.get("headers") or {}), FOR_UID: name_uid(self.who.uid)}
        return kw

    async def get(self, path, **kw):
        return await self.session.get(self.base + path, **self._kw(kw))

    async def post(self, path, **kw):
        return await self.session.post(self.base + path, **self._kw(kw))

    async def delete(self, path, **kw):
        return await self.session.delete(self.base + path, **self._kw(kw))

    async def ws_connect(self, path, **kw):
        return await self.session.ws_connect(self.base + path, **self._kw(kw))

    async def close(self):
        await self.session.close()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
async def rig(tmp_path, monkeypatch):
    fake = FrontStack()
    stack_server = TestServer(fake.app())
    await stack_server.start_server()
    opened = []

    async def build(allow_uids=None, front=True):
        r = Rig()
        r.fake = fake
        r.arbiter = StackArbiter(str(stack_server.make_url("")).rstrip("/"),
                                 drain_timeout=0.2, startup_timeout=5.0, busy_wait=5.0)

        async def no_reconcile(_specs):
            return None

        r.arbiter.reconcile = no_reconcile
        extra = {"allow_uids": frozenset(allow_uids), "private": True} if allow_uids else {}
        r.port = _free_port()
        r.stack = stack_spec(front_port=r.port, **extra)
        r.store = JobStore(tmp_path / "jobs.json")
        r.sch = Scheduler(Reg(r.stack, spec(LLM)), r.arbiter, r.store)
        # vramux: its own app on its own socket, callers read off the kernel.
        app = make_app(Reg(r.stack, spec(LLM)), r.arbiter, scheduler=r.sch)
        server = TestClient(TestServer(app))
        await server.start_server()
        r.router = app[ROUTER]
        r.caller = Who()
        r.main = Client(str(server.make_url("")).rstrip("/"), r.caller)
        # The front: another program, told nothing but where vramux is.
        r.standin = StandIn(tmp_path / "standin")
        r.fronts = Fronts(Core(r.main.base), r.standin)
        r.front = Client(f"http://127.0.0.1:{r.port}", r.caller)
        opened.extend([r.front, r.main, r.fronts, server])
        r.opened = opened
        if front:
            await r.fronts.sync()
        await r.arbiter.acquire(spec(LLM))
        r.arbiter.release(LLM)
        return r

    yield build
    for thing in opened:
        await thing.close()
    await stack_server.close()


def flip_now(r, monkeypatch):
    """Let the scheduler run what is queued: the language models are quiet."""
    monkeypatch.setattr(sched_mod, "QUIET_GRACE", 0.0)
    r.sch.wake()


async def stopped_after_render(r):
    await until(lambda: r.sch.mode != RENDER and f"stop:{STACK}" in r.arbiter.events
                and STACK not in {x.tag for x in r.arbiter.residents}, timeout=5)


READ_ROUTES = ["/system_stats", "/queue", "/object_info", "/object_info/KSampler", "/models",
               "/models/checkpoints", "/embeddings", "/extensions", "/history", "/history/x",
               "/prompt", "/view?filename=a.png&type=output"]


# ---- stopped: answers, never a start --------------------------------------------


async def test_polling_every_read_route_while_stopped_starts_nothing(rig, caplog):
    r = await rig()
    caplog.set_level(logging.INFO)
    for _ in range(3):
        for route in READ_ROUTES:
            for prefix in ("", "/api"):
                resp = await r.front.get(prefix + route)
                assert resp.status in (200, 404, 503), (route, resp.status)
                if resp.status == 503:
                    assert resp.headers["Retry-After"]
        # The main port's /m/ route answers the same and does not load either.
        assert (await r.main.get(f"/m/{STACK}/system_stats")).status == 200
        assert (await r.main.get(f"/m/{STACK}/queue")).status == 200
    stats = await (await r.front.get("/system_stats")).json()
    assert stats["vramux"]["stack"] == "stopped"
    queue = await (await r.front.get("/api/queue")).json()
    assert queue == {"queue_running": [], "queue_pending": []}
    assert await (await r.front.get("/history")).json() == {}
    unknown = await r.front.get("/some/other/route")
    assert unknown.status == 503 and unknown.headers["Retry-After"]
    # Loading it by hand is refused: only the scheduler starts it.
    assert (await r.main.post("/api/generate", json={"model": STACK})).status == 409
    assert (await r.main.post("/api/chat", json={"model": STACK})).status == 409

    assert r.arbiter.events == [f"start:{LLM}"], "nothing started, nothing stopped"
    assert r.fake.prompts == []
    assert "swapping model" not in caplog.text


async def test_a_prompt_while_stopped_is_queued_and_its_id_runs_end_to_end(rig, monkeypatch):
    r = await rig()
    first = await (await r.front.post("/prompt", json={
        "prompt": GRAPH, "client_id": "agent-1", "extra_data": {"note": "x"}})).json()
    second = await (await r.front.post("/api/prompt", json={
        "prompt": GRAPH, "prompt_id": MINE_ID})).json()
    assert set(first) == {"prompt_id", "number", "node_errors"} and first["node_errors"] == {}
    assert second["prompt_id"] == MINE_ID and second["number"] == first["number"] + 1
    dup = await r.front.post("/prompt", json={"prompt": GRAPH, "prompt_id": MINE_ID})
    assert dup.status == 400
    for bad in ("mine-2", MINE_ID.upper(), 7):
        resp = await r.front.post("/prompt", json={"prompt": GRAPH, "prompt_id": bad})
        assert resp.status == 400 and (await resp.json())["error"]["type"] == "invalid_prompt_id"
    empty = await r.front.post("/prompt", json={"client_id": "a"})
    assert empty.status == 400 and (await empty.json())["error"]["type"] == "no_prompt"

    queue = await (await r.front.get("/queue")).json()
    assert [row[1] for row in queue["queue_pending"]] == [first["prompt_id"], MINE_ID]
    assert queue["queue_pending"][0][3] == {"note": "x", "client_id": "agent-1"}
    assert r.arbiter.events == [f"start:{LLM}"], "queued, nothing moved"

    flip_now(r, monkeypatch)
    await stopped_after_render(r)
    # The stack was handed the same ids and the client's own fields.
    assert [b["prompt_id"] for b in r.fake.bodies] == [first["prompt_id"], MINE_ID]
    assert r.fake.bodies[0]["client_id"] == "agent-1"
    assert r.fake.bodies[0]["extra_data"]["note"] == "x"
    assert set(r.fake.history) == {first["prompt_id"], MINE_ID}

    assert (await (await r.front.get("/queue")).json())["queue_pending"] == []
    one = await (await r.front.get(f"/history/{first['prompt_id']}")).json()
    entry = one[first["prompt_id"]]
    assert entry["status"]["status_str"] == "success" and entry["status"]["completed"]
    assert entry["outputs"]["9"]["images"][0]["filename"] == f"{first['prompt_id']}.png"
    assert entry["prompt"][1] == first["prompt_id"]
    every = await (await r.front.get("/api/history")).json()
    assert list(every) == [first["prompt_id"], MINE_ID]
    assert list(await (await r.front.get("/history?max_items=1")).json()) == [MINE_ID]


async def test_a_prompt_the_server_would_refuse_is_refused_at_once_and_queues_nothing(rig):
    r = await rig()
    no_class = await (await r.front.post("/prompt", json={"prompt": {
        "3": {"inputs": {}, "_meta": {"title": "Sampler"}}}})).json()
    assert no_class["error"] == {
        "type": "missing_node_type",
        "message": "Node 'Sampler' has no class_type. The workflow may be corrupted or a "
                   "custom node is missing.",
        "details": "Node ID '#3'",
        "extra_info": {"node_id": "3", "class_type": None, "node_title": "Sampler"}}
    for bad in ({"3": 7}, {"3": {"class_type": 7, "inputs": {}}},
                {"3": {"class_type": "KSampler", "inputs": [1]}}):
        resp = await r.front.post("/prompt", json={"prompt": bad})
        assert resp.status == 400 and (await resp.json())["error"]["type"] == "invalid_prompt"

    # An unknown class: let through until both what is installed and what
    # the server would swap in for it are known.
    odd = {"5": {"class_type": "Gone", "inputs": {}}, **GRAPH}
    assert (await r.front.post("/prompt", json={"prompt": odd})).status == 200
    r.standin._keep_snapshot(STACK, {"/object_info": {"KSampler": {}, "SaveImage": {}},
                                       "/node_replacements": {"Old": [{}]}})
    missing = await r.front.post("/prompt", json={"prompt": odd})
    assert missing.status == 400
    assert (await missing.json()) == {"error": {
        "type": "missing_node_type",
        "message": "Node 'Gone' not found. The custom node may not be installed.",
        "details": "Node ID '#5'",
        "extra_info": {"node_id": "5", "class_type": "Gone", "node_title": "Gone"}},
        "node_errors": {}}
    swapped = {"5": {"class_type": "Old", "inputs": {}}, **GRAPH}
    assert (await r.front.post("/prompt", json={"prompt": swapped})).status == 200

    assert len(r.store.all()) == 2, "only what the server might accept was queued"
    assert r.arbiter.events == [f"start:{LLM}"], "the card never moved"


async def test_one_flip_runs_the_batch_and_stops_the_stack_after(rig, monkeypatch, caplog):
    r = await rig()
    caplog.set_level(logging.INFO)
    for _ in range(3):
        await r.front.post("/prompt", json={"prompt": GRAPH})
    flip_now(r, monkeypatch)
    await stopped_after_render(r)
    assert all(j.state == DONE for j in r.store.all())
    assert r.arbiter.events == [
        f"start:{LLM}", f"stop:{LLM}", f"start:{STACK}",   # one flip to render
        f"stop:{STACK}",                                    # stopped at the flip back
    ]
    # Nothing brings it back: polling, idling, the next chat request.
    for route in READ_ROUTES:
        await r.front.get(route)
    await r.arbiter.acquire(spec(LLM))
    r.arbiter.release(LLM)
    await asyncio.sleep(0.2)
    assert r.arbiter.events[-2:] == [f"stop:{STACK}", f"start:{LLM}"]
    assert caplog.text.count("swapping model") == 1


async def test_a_prompt_submitted_mid_render_rides_the_same_flip(rig, monkeypatch):
    r = await rig()
    r.fake.gate = asyncio.Event()
    await r.front.post("/prompt", json={"prompt": GRAPH})
    flip_now(r, monkeypatch)
    await until(lambda: r.fake.bodies)
    await r.front.post("/prompt", json={"prompt": GRAPH})
    r.fake.gate.set()
    await stopped_after_render(r)
    assert len(r.fake.bodies) == 2
    assert r.arbiter.events.count(f"start:{STACK}") == 1


async def test_outputs_are_served_after_the_stack_stops(rig, monkeypatch, tmp_path):
    r = await rig()
    pid = (await (await r.front.post("/prompt", json={"prompt": GRAPH})).json())["prompt_id"]
    flip_now(r, monkeypatch)
    await stopped_after_render(r)
    resp = await r.front.get(f"/view?filename={pid}.png&subfolder=&type=output")
    assert resp.status == 200
    assert await resp.read() == f"png:{pid}.png".encode()
    assert resp.headers["Content-Type"] == "image/png"
    assert (await r.front.get("/view?filename=other.png&type=output")).status == 404
    assert (await r.front.get("/view?filename=../jobs.json&type=output")).status == 404
    for path in [tmp_path / "standin", *(tmp_path / "standin").rglob("*")]:
        if path.is_dir():
            assert stat.S_IMODE(path.stat().st_mode) == 0o700, path
    # The copy goes with the job: unservable the moment vramux forgets it,
    # before (and whether or not) the removal on disk has run.
    removals = []
    monkeypatch.setattr(standin_mod.shutil, "rmtree", lambda path, *a, **kw: removals.append(path))
    [job] = r.store.all()
    monkeypatch.setattr(jobs_mod, "FINISHED_KEEP_S", -1.0)
    r.store.changed()
    assert r.store.get(job.id) is None
    assert (await r.front.get(f"/view?filename={pid}.png&type=output")).status == 404
    assert removals == []
    # Removed the next time the front asks vramux which jobs it still keeps.
    await r.fronts.sync()
    await until(lambda: removals)
    assert removals[0].name == job.id


async def test_an_output_that_cannot_be_copied_is_retried_then_not_claimed(rig, monkeypatch):
    monkeypatch.setattr(standin_mod, "_COPY_RETRY_S", 0.01)
    r = await rig()
    pid = (await (await r.front.post("/prompt", json={"prompt": GRAPH})).json())["prompt_id"]
    r.fake.broken_views = {f"{pid}.png"}
    flip_now(r, monkeypatch)
    await stopped_after_render(r)
    assert r.fake.view_hits == standin_mod._COPY_ATTEMPTS
    [job] = r.store.all()
    assert job.state == DONE, "the stack finished it; the render is not failed for a copy"
    assert job.workflows[0].outputs == []
    entry = (await (await r.front.get(f"/history/{pid}")).json())[pid]
    assert entry["outputs"]["9"]["images"] == [], "an output vramux does not hold is not claimed"
    name, detail = entry["status"]["messages"][-1]
    assert name == "vramux_outputs_missing" and detail["files"][0]["filename"] == f"{pid}.png"
    assert (await r.front.get(f"/view?filename={pid}.png&type=output")).status == 404


async def test_a_full_disk_does_not_fail_a_finished_render(rig, monkeypatch):
    monkeypatch.setattr(standin_mod, "_COPY_RETRY_S", 0.01)

    def full(_path):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(standin_mod, "_open_private", full)
    r = await rig()
    pid = (await (await r.front.post("/prompt", json={"prompt": GRAPH})).json())["prompt_id"]
    flip_now(r, monkeypatch)
    await stopped_after_render(r)
    [job] = r.store.all()
    assert job.state == DONE and job.workflows[0].attempts == 1
    entry = (await (await r.front.get(f"/history/{pid}")).json())[pid]
    assert entry["status"]["status_str"] == "success"
    assert entry["status"]["messages"][-1][0] == "vramux_outputs_missing"
    assert list((r.standin.root).rglob("*.part")) == []


async def test_history_survives_a_restart(rig, monkeypatch, tmp_path):
    r = await rig()
    pid = (await (await r.front.post("/prompt", json={"prompt": GRAPH})).json())["prompt_id"]
    flip_now(r, monkeypatch)
    await stopped_after_render(r)
    await r.store.flush()
    # Both programs start again: vramux reads its job file back, and the
    # front finds what it kept on disk.
    r.sch.store = JobStore(tmp_path / "jobs.json")
    await r.standin.close()
    r.fronts.standin = r.fronts.front(STACK).standin = StandIn(tmp_path / "standin")
    entry = (await (await r.front.get(f"/history/{pid}")).json())[pid]
    assert entry["status"]["status_str"] == "success"
    assert (await r.front.get(f"/view?filename={pid}.png&type=output")).status == 200


async def test_an_upload_while_stopped_is_held_and_replayed_before_the_prompt(rig, monkeypatch):
    r = await rig()
    form = aiohttp.FormData()
    form.add_field("image", b"PNGDATA", filename="in.png", content_type="image/png")
    form.add_field("overwrite", "true")
    resp = await r.front.post("/upload/image", data=form)
    assert resp.status == 200
    assert await resp.json() == {"name": "in.png", "subfolder": "", "type": "input"}
    # Held, and viewable as the input it will be.
    held = await r.front.get("/api/view?filename=in.png&type=input")
    assert held.status == 200 and await held.read() == b"PNGDATA"
    pid = (await (await r.front.post("/prompt", json={"prompt": {
        "1": {"class_type": "LoadImage", "inputs": {"image": "in.png"}}}})).json())["prompt_id"]
    assert r.arbiter.events == [f"start:{LLM}"]

    flip_now(r, monkeypatch)
    await stopped_after_render(r)
    assert r.fake.order == [("upload", "in.png"), ("prompt", pid)]
    assert r.fake.uploads["in.png"] == b"PNGDATA"
    assert r.standin.held_uploads(STACK) == []


async def test_a_refused_prompt_lands_in_its_history_as_failed(rig, monkeypatch):
    r = await rig()
    r.fake.refuse = {0}
    pid = (await (await r.front.post("/prompt", json={"prompt": GRAPH})).json())["prompt_id"]
    flip_now(r, monkeypatch)
    await stopped_after_render(r)
    entry = (await (await r.front.get(f"/history/{pid}")).json())[pid]
    assert entry["status"]["status_str"] == "error" and entry["status"]["completed"] is False
    assert "validation" in entry["status"]["messages"][0][1]["exception_message"]


async def test_an_error_page_from_the_stack_fails_that_prompt_and_the_batch_runs_on(rig, monkeypatch,
                                                                                 caplog):
    r = await rig()
    caplog.set_level(logging.INFO)
    r.fake.crash, r.fake.garbled = {0}, {1}
    pids = [(await (await r.front.post("/prompt", json={"prompt": GRAPH})).json())["prompt_id"]
            for _ in range(3)]
    flip_now(r, monkeypatch)
    await stopped_after_render(r)
    await until(lambda: all(j.terminal for j in r.store.all()))
    # One flip each way, each prompt sent once: an answer is not a lost stack.
    assert r.arbiter.events == [f"start:{LLM}", f"stop:{LLM}", f"start:{STACK}", f"stop:{STACK}"]
    assert len(r.fake.bodies) == 3
    assert "lost the stack" not in caplog.text
    crashed, garbled, fine = (r.store.find_prompt(STACK, pid) for pid in pids)
    assert crashed[1].error == (f"{STACK} answered 500 to /prompt: 500 Internal Server Error"
                                "\n\nServer got itself in trouble")
    assert garbled[1].error == f"{STACK} answered 200 to /prompt with no JSON: queued, probably"
    assert crashed[1].attempts == garbled[1].attempts == 1
    assert fine[1].state == DONE
    entry = (await (await r.front.get(f"/history/{pids[0]}")).json())[pids[0]]
    assert entry["status"]["status_str"] == "error" and entry["status"]["completed"] is False
    assert "answered 500 to /prompt" in entry["status"]["messages"][0][1]["exception_message"]


async def test_delete_and_interrupt_cancel_what_has_not_started(rig):
    r = await rig()
    a = (await (await r.front.post("/prompt", json={"prompt": GRAPH})).json())["prompt_id"]
    b = (await (await r.front.post("/prompt", json={"prompt": GRAPH})).json())["prompt_id"]
    c = (await (await r.front.post("/prompt", json={"prompt": GRAPH})).json())["prompt_id"]
    assert (await r.front.post("/queue", json={"delete": [a]})).status == 200
    assert (await r.front.post("/api/interrupt", json={"prompt_id": b})).status == 200
    pending = (await (await r.front.get("/queue")).json())["queue_pending"]
    assert [row[1] for row in pending] == [c]
    assert (await r.front.post("/queue", json={"clear": True})).status == 200
    assert (await (await r.front.get("/queue")).json())["queue_pending"] == []
    assert {j.state for j in r.store.all()} == {CANCELLED}
    assert r.arbiter.events == [f"start:{LLM}"] and r.fake.passed == []


# ---- running: proxied --------------------------------------------------------------


async def test_while_running_requests_and_the_socket_are_proxied(rig, monkeypatch):
    r = await rig()
    r.fake.gate = asyncio.Event()
    pid = (await (await r.front.post("/prompt", json={"prompt": GRAPH})).json())["prompt_id"]
    flip_now(r, monkeypatch)
    await until(lambda: r.sch.serving(STACK) is not None and r.fake.bodies)

    stats = await (await r.front.get("/system_stats")).json()
    assert stats == {"system": {"os": "posix"}, "devices": [{"name": "card"}]}, "the stack's own"
    queue = await (await r.front.get("/queue")).json()
    assert [row[1] for row in queue["queue_running"]] == [pid]
    await r.front.post("/interrupt", json={"prompt_id": "someone-elses"})
    assert r.fake.passed == [], "an id that is not executing interrupts nothing"
    await r.front.post("/interrupt", json={"prompt_id": pid})
    await r.front.post("/interrupt", json={})
    assert r.fake.passed == [("/interrupt", {"prompt_id": pid}), ("/interrupt", {})], \
        "the executing prompt, or no id, is the stack's to stop"

    ws = await r.front.ws_connect("/ws?clientId=agent-1")
    hello = await ws.receive_json(timeout=2)
    assert hello == {"type": "hello", "sid": "agent-1"}
    await ws.send_str("ping")
    assert (await ws.receive(timeout=2)).data == "echo:ping"

    # An open socket does not hold the card: the render ends, the stack stops,
    # and the socket stays open reporting the queue.
    r.fake.gate.set()
    await stopped_after_render(r)
    msg = await ws.receive_json(timeout=2)
    assert msg["type"] == "status" and msg["data"]["sid"] == "agent-1"
    assert not ws.closed
    await ws.close()


async def test_a_socket_opened_while_stopped_reports_the_queue(rig):
    r = await rig()
    await r.front.post("/prompt", json={"prompt": GRAPH})
    ws = await r.front.ws_connect("/ws")
    msg = await ws.receive_json(timeout=2)
    assert msg["type"] == "status"
    assert msg["data"]["status"]["exec_info"]["queue_remaining"] == 1
    await ws.close()
    assert r.arbiter.events == [f"start:{LLM}"]


# ---- saved graphs ---------------------------------------------------------------------


def saved():
    wf = basic()
    wf["nodes"][5]["widgets_values"] = ["cats"]
    return wf


async def test_a_saved_workflow_waits_for_node_definitions_and_queues_nothing(rig):
    r = await rig()
    for path in ("/prompt", "/api/prompt"):
        resp = await r.front.post(path, json={"prompt": saved()})
        assert resp.status == 503 and resp.headers["Retry-After"]
        assert "node definitions" in (await resp.json())["error"]
    for path in ("/workflow/convert", "/api/workflow/convert"):
        resp = await r.front.post(path, json=saved())
        assert resp.status == 503 and resp.headers["Retry-After"]
    assert r.store.all() == []
    assert r.arbiter.events == [f"start:{LLM}"], "the card never moved"


async def test_a_saved_workflow_is_converted_then_queued_or_only_converted(rig, monkeypatch):
    r = await rig()
    r.standin._keep_snapshot(STACK, {"/object_info": DEFS})
    converted = await r.front.post("/workflow/convert", json=saved())
    assert converted.status == 200
    body = await converted.json()
    assert set(body) == {"prompt"}
    prompt = body["prompt"]
    assert prompt["3"]["inputs"]["seed"] == 42 and prompt["6"]["inputs"]["images"] == ["5", 0]
    wrapped = await r.front.post("/api/workflow/convert", json={"workflow": saved()})
    assert (await wrapped.json()) == body
    not_saved = await r.front.post("/workflow/convert", json={"prompt": prompt})
    assert not_saved.status == 400
    assert r.store.all() == [], "converting queues nothing"

    queued = await (await r.front.post("/prompt", json={"prompt": saved(),
                                                        "client_id": "agent-1"})).json()
    assert queued["node_errors"] == {}
    pending = (await (await r.front.get("/queue")).json())["queue_pending"]
    assert [(row[1], row[2]) for row in pending] == [(queued["prompt_id"], prompt)]
    assert r.arbiter.events == [f"start:{LLM}"], "queued, nothing moved"

    flip_now(r, monkeypatch)
    await stopped_after_render(r)
    assert r.fake.prompts == [prompt], "the stack ran the converted prompt"


async def test_a_saved_workflow_that_cannot_be_converted_is_refused_naming_the_node(rig):
    r = await rig()
    r.standin._keep_snapshot(STACK, {"/object_info": DEFS})
    wf = saved()
    wf["nodes"].append(node(30, "Gone", [1], title="Old upscaler"))
    for path in ("/prompt", "/api/prompt", "/workflow/convert"):
        resp = await r.front.post(path, json={"prompt": wf} if "prompt" in path else wf)
        assert resp.status == 400, path
        body = await resp.json()
        assert body["error"]["type"] == "invalid_prompt"
        assert "#30" in body["error"]["message"] and "Old upscaler" in body["error"]["message"]
        assert body["error"]["extra_info"]["node_id"] == "30"
        assert body["error"]["extra_info"]["class_type"] == "Gone"
        assert body["node_errors"]["30"]["class_type"] == "Gone"
        assert body["node_errors"]["30"]["errors"][0]["type"] == "conversion_failed"
    assert r.store.all() == []
    assert r.arbiter.events == [f"start:{LLM}"]


async def test_a_prompt_the_server_would_fail_validating_is_refused_without_a_swap(rig, monkeypatch):
    from test_validate import GOOD, ROUTES, bad
    r = await rig()
    r.standin._keep_snapshot(STACK, ROUTES)
    flux = bad(**{"1__unet_name": "flux1-dev.safetensors"})
    resp = await r.front.post("/prompt", json={"prompt": flux})
    assert resp.status == 400
    body = await resp.json()
    assert body["error"]["type"] == "prompt_outputs_failed_validation"
    assert body["error"]["message"] == "Prompt outputs failed validation"
    assert body["node_errors"]["1"]["errors"][0]["details"] == \
        "unet_name: 'flux1-dev.safetensors' not in (list of length 21)"
    assert body["node_errors"]["1"]["class_type"] == "UNETLoader"
    for missing in (bad(**{"2__seed": None}), {"1": GOOD["1"]}):
        assert (await r.front.post("/api/prompt", json={"prompt": missing})).status == 400
    assert r.store.all() == [], "nothing queued"

    # A model installed since the snapshot: the client may say so.
    skipped = await r.front.post("/prompt", json={"prompt": flux, "validate": False})
    assert skipped.status == 200
    ok = await (await r.front.post("/prompt", json={"prompt": GOOD})).json()
    assert ok["node_errors"] == {}
    assert len(r.store.all()) == 2
    assert r.arbiter.events == [f"start:{LLM}"], "the card never moved"
    flip_now(r, monkeypatch)
    await stopped_after_render(r)
    assert "validate" not in r.fake.bodies[0], "the front's own key stays at the front"


async def test_a_saved_workflow_is_validated_on_convert_when_asked(rig):
    r = await rig()
    r.standin._keep_snapshot(STACK, {"/object_info": DEFS, "/models/checkpoints": ["a.safetensors"]})
    wf = saved()
    plain = await (await r.front.post("/workflow/convert", json={"workflow": wf})).json()
    checked = await r.front.post("/workflow/convert", json={"workflow": wf, "validate": True})
    assert checked.status == 200
    assert (await checked.json()) == {"prompt": plain["prompt"], "node_errors": {}}

    ckpt = next(n for n in wf["nodes"] if n["type"] == "CheckpointLoader")
    ckpt["widgets_values"] = ["b.safetensors"]
    r.standin._keep_snapshot(STACK, {"/models/checkpoints": ["a.safetensors", "b.safetensors"]})
    r.standin._keep_snapshot(STACK, {"/object_info": {**DEFS, "CheckpointLoader": {
        **DEFS["CheckpointLoader"],
        "input": {"required": {"ckpt_name": [["a.safetensors"], {}]}}}}})
    refused = await r.front.post("/workflow/convert", json={"workflow": wf, "validate": True})
    assert refused.status == 400
    body = await refused.json()
    assert body["error"]["type"] == "prompt_outputs_failed_validation"
    assert body["node_errors"][str(ckpt["id"])]["errors"][0]["type"] == "value_not_in_list"
    assert body["prompt"][str(ckpt["id"])]["inputs"]["ckpt_name"] == "b.safetensors"
    queued = await r.front.post("/prompt", json={"prompt": wf})
    assert queued.status == 400
    assert r.store.all() == [] and r.arbiter.events == [f"start:{LLM}"]


# ---- identity on the front -----------------------------------------------------------


async def test_the_front_answers_a_uid_it_does_not_list_as_if_it_were_not_there(rig):
    r = await rig(allow_uids={4242})
    for uid in (1000, 0, None):
        r.caller.uid = uid
        for route in ("/system_stats", "/queue", "/history", "/api/object_info"):
            resp = await r.front.get(route)
            assert resp.status == 404, (uid, route)
            assert await resp.json() == {"error": f"model '{STACK}' not found"}
        assert (await r.front.post("/prompt", json={"prompt": GRAPH})).status == 404
        assert (await r.front.post("/workflow/convert", json=basic())).status == 404
        assert (await r.main.get(f"/m/{STACK}/queue")).status == 404
        with pytest.raises(aiohttp.WSServerHandshakeError):
            await r.front.ws_connect("/ws")
    assert r.store.all() == []

    r.caller.uid = 4242
    assert (await r.front.get("/system_stats")).status == 200
    assert (await r.front.post("/prompt", json={"prompt": GRAPH})).status == 200
    assert (await r.main.get(f"/m/{STACK}/queue")).status == 200
    assert len(r.store.all()) == 1


# ---- the listener ----------------------------------------------------------------------


async def test_the_front_listens_on_the_port_vramux_names_for_it(rig):
    r = await rig(front=False)
    with pytest.raises(aiohttp.ClientConnectorError):
        await r.front.get("/system_stats")
    await r.fronts.sync()
    resp = await r.front.get("/system_stats")
    assert resp.status == 200
    assert (await resp.json())["vramux"]["stack"] == "stopped"


# ---- nothing but the scheduler moves a running render --------------------------------


async def test_auto_never_resolves_to_a_fronted_stack(rig, monkeypatch):
    r = await rig()
    r.fake.gate = asyncio.Event()
    await r.front.post("/prompt", json={"prompt": GRAPH})
    flip_now(r, monkeypatch)
    await until(lambda: r.sch.serving(STACK) is not None)
    # The stack is the hottest resident and listed first; auto is the chat model.
    assert r.router._resolve_spec("auto").tag == LLM
    r.fake.gate.set()
    await stopped_after_render(r)


async def test_a_running_render_is_not_evicted_by_hand(rig, monkeypatch):
    r = await rig()
    r.fake.gate = asyncio.Event()
    await r.front.post("/prompt", json={"prompt": GRAPH})
    flip_now(r, monkeypatch)
    await until(lambda: r.sch.serving(STACK) is not None)
    for resp in (
        await r.main.post("/gpu/evict", json={"tag": STACK}),
        await r.main.post("/api/generate", json={"model": STACK, "keep_alive": 0}),
    ):
        assert resp.status == 409 and resp.headers["Retry-After"]
    assert STACK in {x.tag for x in r.arbiter.residents}
    r.fake.gate.set()
    await stopped_after_render(r)
    assert all(j.state == DONE for j in r.store.all())


async def test_a_prompt_its_client_deletes_from_the_stacks_queue_is_not_resubmitted(rig, monkeypatch):
    r = await rig()
    r.fake.gate = asyncio.Event()
    r.fake.queue.append([99, "a-person-at-the-browser"])   # running ahead of ours
    pid = (await (await r.front.post("/prompt", json={"prompt": GRAPH})).json())["prompt_id"]
    flip_now(r, monkeypatch)
    await until(lambda: r.fake.bodies)
    pending = (await (await r.front.get("/queue")).json())["queue_pending"]
    assert pid in [row[1] for row in pending], "handed to the stack, waiting there"
    assert (await r.front.post("/queue", json={"delete": [pid]})).status == 200
    assert r.fake.passed == [("/queue", {"delete": [pid]})]
    r.fake.gate.set()
    await stopped_after_render(r)
    assert len(r.fake.bodies) == 1, "withdrawn, not dropped: never submitted again"
    [job] = r.store.all()
    assert job.state == CANCELLED


async def test_a_slow_snapshot_does_not_hold_the_first_prompt_or_the_flip_back(rig, monkeypatch):
    monkeypatch.setattr(standin_mod, "SNAPSHOT_GRACE", 0.1)
    r = await rig()
    r.fake.snapshot_gate = asyncio.Event()        # /extensions never answers
    await r.front.post("/prompt", json={"prompt": GRAPH})
    flip_now(r, monkeypatch)
    await stopped_after_render(r)
    assert len(r.fake.bodies) == 1
    # What answered before it was cut short is kept.
    snap = r.standin.snapshot(STACK)
    assert "/system_stats" in snap["routes"] and "/extensions" not in snap["routes"]
    r.fake.snapshot_gate.set()


async def test_a_slow_upload_replay_is_bounded(rig, monkeypatch):
    monkeypatch.setattr(standin_mod, "UPLOAD_BOUND", 0.1)
    r = await rig()
    form = aiohttp.FormData()
    form.add_field("image", b"PNG", filename="in.png", content_type="image/png")
    await r.front.post("/upload/image", data=form)
    r.fake.upload_gate = asyncio.Event()           # the stack never takes it
    await r.front.post("/prompt", json={"prompt": GRAPH})
    flip_now(r, monkeypatch)
    await stopped_after_render(r)
    assert len(r.fake.bodies) == 1, "the prompt went ahead"
    assert [m["filename"] for _p, m in r.standin.held_uploads(STACK)] == ["in.png"], \
        "still held for the next flip"
    r.fake.upload_gate.set()


async def test_held_uploads_expire_and_are_capped(rig, monkeypatch, tmp_path):
    monkeypatch.setattr(standin_mod, "UPLOAD_CAP_BYTES", 10)
    r = await rig()

    def form(data):
        f = aiohttp.FormData()
        f.add_field("image", data, filename="in.png", content_type="image/png")
        return f

    assert (await r.front.post("/upload/image", data=form(b"12345678"))).status == 200
    assert (await r.front.post("/upload/image", data=form(b"12345678"))).status == 413
    [(held, _meta)] = r.standin.held_uploads(STACK)
    # A day later, nothing has run: it goes, at boot or at the next upload.
    old = held.with_name(str(int(held.name) - int(standin_mod.UPLOAD_TTL_S * 1e9) - 1))
    held.rename(old)
    StandIn(tmp_path / "standin")
    assert r.standin.held_uploads(STACK) == []
    assert (await r.front.post("/upload/image", data=form(b"12345678"))).status == 200


async def test_forgetting_a_job_removes_its_copies_off_the_event_loop(rig, monkeypatch):
    import threading

    r = await rig()
    seen = []
    real = standin_mod.shutil.rmtree

    def rmtree(path, *a, **kw):
        seen.append(threading.current_thread() is threading.main_thread())
        return real(path, *a, **kw)

    monkeypatch.setattr(standin_mod.shutil, "rmtree", rmtree)
    job = r.store.submit(STACK, [GRAPH])
    copy = r.standin.root / "stack_1" / "outputs" / job.id
    copy.mkdir(parents=True)
    r.standin.forget_job(STACK, job.id)
    await until(lambda: seen)
    assert seen == [False] and not copy.exists()


async def test_a_server_that_ignores_the_prompt_id_is_mapped_and_logged(rig, monkeypatch, caplog):
    r = await rig()
    r.fake.ignore_ids = True
    pid = (await (await r.front.post("/prompt", json={"prompt": GRAPH})).json())["prompt_id"]
    with caplog.at_level(logging.ERROR, logger="vramux.scheduler"):
        flip_now(r, monkeypatch)
        await stopped_after_render(r)
    assert set(r.fake.history) == {"p0"}
    assert f"ignored the prompt id {pid} and queued it as p0" in caplog.text
    entry = (await (await r.front.get(f"/history/{pid}")).json())[pid]
    assert entry["status"]["status_str"] == "success"
    assert (await r.front.get("/view?filename=p0.png&type=output")).status == 200


# ---- who submits ------------------------------------------------------------------------


async def test_every_prompt_and_conversion_logs_who_sent_it_and_the_job_keeps_the_uid(rig, caplog):
    r = await rig()
    caplog.set_level(logging.INFO, logger="workflow_front.front")
    me = os.getuid()
    # Nobody named: the front reads the caller off the kernel's socket table.
    sent = await (await r.front.post("/api/prompt", json={"prompt": GRAPH})).json()
    job = r.store.all()[0]
    assert job.uid == me
    name = pwd.getpwuid(me).pw_name
    assert f"{STACK}: prompt {sent['prompt_id']} (job {job.id}) from uid {me} ({name})" \
        in caplog.text
    assert "SaveImage" not in caplog.text, "what the prompt holds is not logged"

    r.caller.uid = 4242424
    assert (await r.front.post("/prompt", json={"client_id": "a"})).status == 400
    assert f"{STACK}: prompt refused (HTTP 400) from uid 4242424" in caplog.text

    r.caller.uid = None
    await r.front.post("/workflow/convert", json=saved())
    assert f"{STACK}: workflow convert (HTTP 503, nothing queued) from uid unknown" in caplog.text

    # A saved graph says so: whether agents send them is then on the record.
    r.standin._keep_snapshot(STACK, {"/object_info": DEFS})
    r.caller.uid = me
    sent = await (await r.front.post("/prompt", json={"prompt": saved(),
                                                      "validate": False})).json()
    job = r.store.find_prompt(STACK, sent["prompt_id"])[0]
    assert (f"{STACK}: prompt {sent['prompt_id']} (job {job.id}, converted from a saved "
            f"graph) from uid {me} ({name})") in caplog.text


# ---- two programs ------------------------------------------------------------------------


async def test_while_vramux_is_away_the_front_says_so_and_carries_on_when_it_is_back(rig, caplog):
    r = await rig()
    there = r.fronts.core.base
    r.fronts.core.base = f"http://127.0.0.1:{_free_port()}"
    caplog.set_level(logging.WARNING, logger="workflow_front.front")
    for route in ("/system_stats", "/queue", "/history", "/object_info"):
        resp = await r.front.get(route)
        assert resp.status == 503 and resp.headers["Retry-After"], route
        assert "vramux is not answering" in (await resp.json())["error"]
    # Nothing is answered that vramux has not been asked about: who may be
    # answered is its to say, and it cannot.
    assert (await r.front.post("/prompt", json={"prompt": GRAPH})).status == 503
    assert "vramux is not answering" in caplog.text
    r.fronts.core.base = there
    assert (await r.front.get("/system_stats")).status == 200
    assert (await r.front.post("/prompt", json={"prompt": GRAPH})).status == 200


async def test_the_stack_is_not_stopped_under_a_copy_that_takes_long(rig, monkeypatch):
    # An output can be large. The scheduler's read of a finished prompt is
    # not held past KEEP_WAIT for the copy: it is told the prompt is still
    # running, in its history and on its queue, and asks again, so the job
    # is not done, and the stack not stopped, until the copy is made.
    monkeypatch.setattr(front_mod, "KEEP_WAIT", 0.05)
    r = await rig()
    r.fake.view_gate = asyncio.Event()
    pid = (await (await r.front.post("/prompt", json={"prompt": GRAPH})).json())["prompt_id"]
    flip_now(r, monkeypatch)
    await until(lambda: getattr(r.fake, "view_hits", 0) == 1)
    assert pid in r.fake.history, "finished on the stack"
    await asyncio.sleep(0.3)        # several of the scheduler's reads go by
    [job] = r.store.all()
    assert job.state == "running" and r.sch.mode == RENDER
    assert STACK in {x.tag for x in r.arbiter.residents}
    assert r.fake.prompts == [GRAPH], "still running, to the scheduler: not submitted again"
    # A client asking meanwhile is answered by the stack itself, which is up.
    entry = (await (await r.front.get(f"/history/{pid}")).json())[pid]
    assert entry["status"]["status_str"] == "success"

    r.fake.view_gate.set()
    await stopped_after_render(r)
    assert job.state == DONE and r.fake.view_hits == 1, "one copy, made once"
    entry = (await (await r.front.get(f"/history/{pid}")).json())[pid]
    assert entry["outputs"]["9"]["images"][0]["filename"] == f"{pid}.png"
    assert (await r.front.get(f"/view?filename={pid}.png&type=output")).status == 200


async def test_copies_are_kept_while_vramux_cannot_say_which_jobs_it_has(rig, monkeypatch, caplog):
    r = await rig()
    pid = (await (await r.front.post("/prompt", json={"prompt": GRAPH})).json())["prompt_id"]
    flip_now(r, monkeypatch)
    await stopped_after_render(r)
    [job] = r.store.all()
    copies = r.standin.root / "stack_1" / "outputs" / job.id
    assert copies.is_dir()
    # vramux set its job file aside at startup: its jobs are unknown, not gone.
    r.store._jobs.clear()
    r.store.loaded = False
    caplog.set_level(logging.WARNING, logger="workflow_front.serve")
    await r.fronts.sync()
    await r.fronts.sync()
    await asyncio.sleep(0.05)
    assert copies.is_dir(), "not swept"
    assert caplog.text.count("job file was not loaded; keeping every output copy") == 1
    # Not served either: a copy answers for a job vramux still keeps.
    assert (await r.front.get(f"/view?filename={pid}.png&type=output")).status == 404
    r.store.loaded = True
    await r.fronts.sync()
    await until(lambda: not copies.exists())


def test_a_copy_filed_after_the_listing_was_asked_for_is_left_alone(tmp_path):
    standin = StandIn(tmp_path)
    new = tmp_path / "stack_1" / "outputs" / "a-job-vramux-had-not-made-yet"
    new.mkdir(parents=True)
    assert standin.sweep(STACK, [], asked=new.stat().st_mtime - 1) == 0 and new.is_dir()
    assert standin.sweep(STACK, ["a-job-vramux-had-not-made-yet"], asked=new.stat().st_mtime + 1) == 0
    assert standin.sweep(STACK, [], asked=new.stat().st_mtime + 1) == 1 and not new.exists()


async def test_the_model_route_on_vramux_gives_the_fronts_answers_socket_included(rig):
    r = await rig()
    await r.front.post("/prompt", json={"prompt": GRAPH})
    direct = await (await r.front.get("/queue")).json()
    assert await (await r.main.get(f"/m/{STACK}/queue")).json() == direct
    assert len(direct["queue_pending"]) == 1
    ws = await r.main.ws_connect(f"/m/{STACK}/ws?clientId=agent-1")
    msg = await ws.receive_json(timeout=2)
    assert msg == {"type": "status", "data": {
        "status": {"exec_info": {"queue_remaining": 1}}, "sid": "agent-1"}}
    await ws.close()
    assert r.arbiter.events == [f"start:{LLM}"]


# ---- the scheduler's side of the port ------------------------------------------------------


async def test_the_schedulers_side_answers_the_fronts_own_user_and_nobody_else(rig):
    r = await rig()
    side = await r.front.get(FRONT_STACK)
    assert side.status == 200 and (await side.json())["model"] == STACK
    # Somebody the front names (vramux handing on `/m/`): an ordinary
    # client of the port, whose path this is not.
    r.caller.uid = 4242
    for client, path in ((r.front, FRONT_STACK), (r.main, f"/m/{STACK}{FRONT_STACK}")):
        resp = await client.get(path)
        assert resp.status == 503 and "model" not in await resp.json(), path
    # And a front whose caller is another user altogether.
    r.caller.uid = SELF
    other = Front(STACK, r.fronts.core, r.standin, PeerUids(operator=os.getuid() + 1))
    async with TestClient(TestServer(other.app())) as client:
        for method in ("GET", "DELETE"):
            resp = await client.request(method, FRONT_STACK)
            assert resp.status == 503 and "model" not in await resp.json(), method
        prompt = await client.post(f"{FRONT_STACK}/prompt", json={"prompt": GRAPH},
                                   headers={front_mod.UPSTREAM_HEADER: "http://127.0.0.1:1"})
        assert prompt.status == 503
    assert r.fake.prompts == [] and r.store.all() == []


async def test_a_name_from_anybody_but_the_fronts_own_user_is_not_believed(rig):
    r = await rig(allow_uids={4242})

    def strangers_table(path: str) -> str:
        # The kernel's table, with every socket owned by uid 5555.
        lines = open(path).read().splitlines()
        return "\n".join([lines[0]] + [
            " ".join(c[:7] + ["5555"] + c[8:]) for c in (ln.split() for ln in lines[1:])
            if len(c) > 7]) + "\n"

    front = Front(STACK, r.fronts.core, r.standin, PeerUids(reader=strangers_table))
    async with TestClient(TestServer(front.app())) as client:
        resp = await client.get("/queue", headers={FOR_UID: "4242"})
        assert resp.status == 404
        assert await resp.json() == {"error": f"model '{STACK}' not found"}
    # From the front's own user, the same name is who the request is from.
    r.caller.uid = 4242
    assert (await r.front.get("/queue")).status == 200


async def test_the_front_restarted_mid_render_loses_neither_the_render_nor_its_outputs(
        rig, monkeypatch, tmp_path):
    monkeypatch.setattr(sched_mod, "_FRONT_POLL", 0.02)
    r = await rig()
    r.fake.gate = asyncio.Event()
    pid = (await (await r.front.post("/prompt", json={"prompt": GRAPH})).json())["prompt_id"]
    flip_now(r, monkeypatch)
    await until(lambda: r.fake.bodies)
    # The process is replaced while the stack renders: what it knew of this
    # render is gone, what it kept is on disk, and vramux tells it the rest.
    await r.fronts.close()
    r.standin = StandIn(tmp_path / "standin")
    r.fronts = Fronts(Core(r.main.base), r.standin)
    r.opened.insert(0, r.fronts)
    await r.fronts.sync()
    r.fake.gate.set()
    await stopped_after_render(r)
    [job] = r.store.all()
    assert job.state == DONE and job.workflows[0].attempts == 1
    assert len(r.fake.bodies) == 1, "not rendered twice"
    assert r.arbiter.events.count(f"start:{STACK}") == 1
    entry = (await (await r.front.get(f"/history/{pid}")).json())[pid]
    assert entry["status"]["status_str"] == "success"
    assert (await r.front.get(f"/view?filename={pid}.png&type=output")).status == 200

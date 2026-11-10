"""vramux's side of a front: what it offers the process that answers for a
stack on its `front_port`, and what it asks of it.

The front here is the least one that keeps the contract: on its socket file
it says it is there, hears that its stack is stopping, and forwards the
scheduler's requests to the address they name. vramux knows nothing more
about a front than this file shows.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import time

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from vramux import residency, scheduler as sched_mod
from vramux.jobs import CANCELLED, DONE, PENDING, RUNNING, JobStore
from vramux.peers import FOR_UID
from vramux.private import front_socket, own_socket
from vramux.router import make_app
from vramux.scheduler import FRONT_STACK, RENDER, SINCE_HEADER, UPSTREAM_HEADER, Scheduler

from conftest import Private, serve_privately
from test_residency import spec
from test_scheduler import STACK, FakeStack, Reg, StackArbiter, stack_spec, until

LLM = "llm:27b"
OTHER = "other:1"
TENANT = 4242
ME = os.getuid()
# Some user who is neither: whatever this suite happens to run as.
STRANGER = next(uid for uid in (1000, 1001, 1002) if uid not in (ME, TENANT))
GRAPH = {"3": {"class_type": "KSampler", "inputs": {}}}
MINE_ID = "0b6c1f0e-5a1d-4c55-9a1e-6f3d2c1b0a99"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class BothStacks(StackArbiter):
    """Every jobs model here is the one fake workflow server."""

    def upstream_for(self, tag: str) -> str:
        return self._stack_url if tag in (STACK, OTHER) else super().upstream_for(tag)


class MinimalFront:
    """vramux's side of a front, on its socket file, and nothing else."""

    def __init__(self) -> None:
        self.seen = []          # (method, path below FRONT_STACK, headers) of each request
        self.clients = []       # (path and query as sent, the uid vramux named) handed on
        self.unreached = False  # answer as a front whose stack does not
        self.drop_prompts = 0   # how many POST /prompt to take and never answer
        self.on_stop = None     # called when told the stack is about to stop
        self.session = None

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", self.handle)
        return app

    async def handle(self, request):
        path = "/" + request.match_info["path"]
        if not path.startswith(FRONT_STACK):
            sent = request.rel_url.raw_path
            if request.rel_url.raw_query_string:
                sent += "?" + request.rel_url.raw_query_string
            self.clients.append((sent, request.headers.get(FOR_UID)))
            if request.headers.get("Upgrade", "").lower() == "websocket":
                ws = web.WebSocketResponse()
                await ws.prepare(request)
                await ws.send_str("from the front")
                async for msg in ws:
                    await ws.send_str("echo:" + msg.data)
                return ws
            return web.json_response({"front": path, "query": dict(request.query)})
        sub = path[len(FRONT_STACK):]
        self.seen.append((request.method, sub, dict(request.headers)))
        if sub in ("", "/"):
            if request.method == "DELETE" and self.on_stop is not None:
                self.on_stop()
            return web.json_response({"here": True})
        if self.unreached:
            return web.json_response({"error": "the stack did not answer"}, status=502)
        if request.method == "POST" and sub == "/prompt" and self.drop_prompts:
            # Taken, and the process gone before it was passed on.
            self.drop_prompts -= 1
            request.transport.close()
            return web.Response()
        if self.session is None:
            self.session = aiohttp.ClientSession()
        async with self.session.request(
            request.method, request.headers[UPSTREAM_HEADER] + sub,
            data=await request.read() or None,
            headers={"Content-Type": request.headers.get("Content-Type", "application/json")},
        ) as resp:
            return web.Response(status=resp.status, body=await resp.read(),
                                content_type="application/json")

    async def close(self) -> None:
        if self.session is not None:
            await self.session.close()


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(residency, "_BUSY_POLL", 0.01)
    monkeypatch.setattr(sched_mod, "_TICK", 0.02)
    monkeypatch.setattr(sched_mod, "_HISTORY_POLL", 0.01)
    monkeypatch.setattr(sched_mod, "_HANDOVER_POLL", 0.01)
    monkeypatch.setattr(sched_mod, "_FLIP_RETRY", 0.1)
    monkeypatch.setattr(sched_mod, "_FRONT_RETRY", 0.05)
    monkeypatch.setattr(sched_mod, "_FRONT_PROBE", 1.0)
    monkeypatch.setattr(sched_mod, "QUIET_GRACE", 3600.0)


class Rig:
    pass


@pytest.fixture
async def rig(tmp_path):
    fake = FakeStack()
    stack_server = TestServer(fake.app())
    await stack_server.start_server()
    opened = []

    async def build(allow_uids=None, front=True, fronted=True):
        r = Rig()
        r.fake = fake
        r.arbiter = BothStacks(str(stack_server.make_url("")).rstrip("/"),
                               drain_timeout=0.2, startup_timeout=5.0, busy_wait=5.0)

        async def no_reconcile(_specs):
            return None

        r.arbiter.reconcile = no_reconcile
        extra = {"allow_uids": frozenset(allow_uids), "private": True} if allow_uids else {}
        r.port = free_port()
        r.stack = stack_spec(**({"front_port": r.port} if fronted else {}), **extra)
        r.other = spec(OTHER, kind="docker", jobs="comfy", idle_timeout=0)
        r.store = JobStore(tmp_path / "jobs.json")
        reg = Reg(r.stack, r.other, spec(LLM))
        r.sch = Scheduler(reg, r.arbiter, r.store)
        # vramux on its port, for anybody, and on its socket file, for its
        # own user: the test process, here.
        r.client = TestClient(TestServer(make_app(reg, r.arbiter, scheduler=r.sch)))
        await r.client.start_server()
        await serve_privately(r.client.server, own_socket(r.client.port))
        r.own = Private(own_socket(r.client.port))
        opened.extend([r.own, r.client])
        r.front = MinimalFront()
        r.runner = None
        if front:
            await listen(r)
        await r.arbiter.acquire(spec(LLM))
        r.arbiter.release(LLM)
        return r

    async def listen(r):
        r.runner = web.AppRunner(r.front.app(), access_log=None)
        await r.runner.setup()
        await web.UnixSite(r.runner, str(front_socket(r.port))).start()
        opened[:0] = [r.runner, r.front]

    build.listen = listen
    yield build
    for thing in opened:
        await (thing.cleanup() if isinstance(thing, web.AppRunner) else thing.close())
    await stack_server.close()


def named(uid) -> dict:
    """The header a front names its caller in."""
    return {FOR_UID: "unknown" if uid is None else str(uid)}


def flip_now(r, monkeypatch):
    monkeypatch.setattr(sched_mod, "QUIET_GRACE", 0.0)
    r.sch.wake()


async def render_over(r, tag=STACK):
    await until(lambda: r.sch.mode != RENDER and f"stop:{tag}" in r.arbiter.events, timeout=5)


# ---- what a front is told ------------------------------------------------------------


async def test_on_the_socket_file_the_listing_shows_every_front_and_the_jobs_still_kept(rig):
    r = await rig(allow_uids={TENANT})
    job = r.store.submit(STACK, [GRAPH])
    elsewhere = r.store.submit(OTHER, [GRAPH])
    body = await (await r.own.get("/gpu/fronts")).json()
    assert body == {
        "fronts": [{"model": STACK, "port": r.port, "private": True,
                    "upstream": None, "since": None}],
        # Ids only, nothing a job holds; every job's, whichever model it is
        # on, since what a front kept beside one goes when vramux forgets it.
        "jobs": [job.id, elsewhere.id], "jobs_loaded": True,
    }, "an entry with no front is not a front"


@pytest.mark.parametrize("uid", [STRANGER, 0, None])
async def test_the_listing_leaves_a_private_front_out_for_anybody_else(rig, uid):
    r = await rig(allow_uids={TENANT})
    assert await (await r.own.get("/gpu/fronts", headers=named(uid))).json() == {"fronts": []}
    listed = await (await r.own.get("/gpu/fronts", headers=named(TENANT))).json()
    assert [f["model"] for f in listed["fronts"]] == [STACK]
    assert "jobs" not in listed and "jobs_loaded" not in listed, "a front asking for its client"
    # On the port a caller is its socket's owner: this process, which the
    # entry does not list. What it says of itself changes nothing.
    for headers in ({}, named(TENANT)):
        assert await (await r.client.get("/gpu/fronts", headers=headers)).json() == {"fronts": []}


async def test_one_front_is_shown_to_its_callers_and_to_nobody_else(rig):
    r = await rig(allow_uids={TENANT})
    seen = await r.own.get(f"/gpu/fronts/{STACK}", headers=named(TENANT))
    assert seen.status == 200
    assert await seen.json() == {"model": STACK, "port": r.port, "private": True,
                                 "upstream": None, "since": None}
    ghost = await r.own.get("/gpu/fronts/ghost:1", headers=named(STRANGER))
    for uid in (STRANGER, 0, None):
        hidden = await r.own.get(f"/gpu/fronts/{STACK}", headers=named(uid))
        assert hidden.status == ghost.status == 404
        assert (await hidden.text()).replace(STACK, "ghost:1") == await ghost.text()
    # Named by nobody on the socket file, the caller is vramux's own user,
    # who is not on this entry's list either.
    assert (await r.own.get(f"/gpu/fronts/{STACK}")).status == 404
    plain = await r.client.get(f"/gpu/fronts/{OTHER}")
    assert plain.status == 404 and await plain.json() == {"error": f"{OTHER} is not fronted"}


async def test_a_front_is_shown_where_its_stack_is_while_a_render_has_it_up(rig, monkeypatch):
    r = await rig()
    r.fake.gate = asyncio.Event()
    r.store.submit(STACK, [GRAPH])
    flip_now(r, monkeypatch)
    await until(lambda: r.fake.prompts)
    view = await (await r.client.get(f"/gpu/fronts/{STACK}")).json()
    assert view["upstream"] == r.arbiter.upstream_for(STACK)
    assert view["since"] == r.sch.render_since and view["since"] is not None
    r.fake.gate.set()
    await render_over(r)
    view = await (await r.client.get(f"/gpu/fronts/{STACK}")).json()
    assert view["upstream"] is None and view["since"] is None


# ---- who a front speaks for --------------------------------------------------------


async def test_a_name_on_the_socket_file_is_who_the_request_is_from(rig, caplog):
    r = await rig(allow_uids={TENANT})
    caplog.set_level(logging.INFO, logger="vramux.router")
    body = {"model": STACK, "workflow": GRAPH}
    refused = await r.own.post("/gpu/jobs", json=body, headers=named(STRANGER))
    assert refused.status == 400
    sent = await r.own.post("/gpu/jobs", json=body, headers=named(TENANT))
    assert sent.status == 202
    job = r.store.get((await sent.json())["id"])
    assert job.uid == TENANT, "the job is the named user's, not the front's"
    assert f"{STACK}: job {job.id} (1 workflow(s)) from uid {TENANT}" in caplog.text


async def test_what_is_not_a_uid_names_nobody_not_the_one_who_sent_it(rig):
    # The entry lists vramux's own user. A front that could not find its
    # caller says so, and that caller is nobody: answered as the front's own
    # user they would be let in.
    r = await rig(allow_uids={ME})
    assert (await r.own.get(f"/gpu/fronts/{STACK}")).status == 200, "itself, naming no one"
    for bad in ("unknown", "", "-1", "0x10", f"{ME} {ME}", "9" * 5000):
        resp = await r.own.get(f"/gpu/fronts/{STACK}", headers={FOR_UID: bad})
        assert resp.status == 404, bad
        listed = await (await r.own.get("/gpu/fronts", headers={FOR_UID: bad})).json()
        assert listed == {"fronts": []}, bad


async def test_a_name_on_the_port_is_not_believed_whoever_sends_it(rig):
    r = await rig(allow_uids={TENANT})
    # This process is the user vramux runs as, and on the port even its
    # word is not taken: only a process that can open the socket file is.
    resp = await r.client.post("/gpu/jobs", json={"model": STACK, "workflow": GRAPH},
                               headers=named(TENANT))
    assert resp.status == 400 and "not found" in (await resp.json())["error"]
    assert (await r.client.get(f"/gpu/fronts/{STACK}", headers=named(TENANT))).status == 404
    listed = await (await r.client.get(f"/gpu/jobs?model={STACK}", headers=named(TENANT))).json()
    assert listed == {"jobs": []}
    assert r.store.all() == []


# ---- submit bodies -------------------------------------------------------------------


async def test_prompts_are_whole_submit_bodies_answered_with_their_id_and_number(rig):
    r = await rig()
    resp = await r.client.post("/gpu/jobs", json={"model": STACK, "prompts": [
        {"prompt": GRAPH, "prompt_id": MINE_ID, "client_id": "agent-1",
         "extra_data": {"note": "x"}, "number": 99},
        {"prompt": GRAPH},
    ]})
    assert resp.status == 202
    body = await resp.json()
    first, second = body["workflows"]
    assert first == {"index": 0, "prompt_id": MINE_ID, "number": 1}
    assert second["index"] == 1 and second["number"] == 2 and len(second["prompt_id"]) == 36
    job = r.store.get(body["id"])
    assert job.workflows[0].front == {
        "prompt_id": MINE_ID, "number": 1,
        "body": {"client_id": "agent-1", "extra_data": {"note": "x"}},
    }, "what came beside the graph goes to the stack with it; a number is vramux's to give"
    again = await (await r.client.post("/gpu/jobs", json={
        "model": STACK, "prompts": [{"prompt": GRAPH}]})).json()
    assert again["workflows"][0]["number"] == 3

    # Bare graphs are answered as they always were.
    bare = await (await r.client.post("/gpu/jobs", json={"model": STACK, "workflow": GRAPH})).json()
    assert set(bare) == {"id", "state", "position"}


async def test_a_prompt_id_in_use_is_refused_and_queues_nothing(rig):
    r = await rig()
    one = {"model": STACK, "prompts": [{"prompt": GRAPH, "prompt_id": MINE_ID}]}
    assert (await r.client.post("/gpu/jobs", json=one)).status == 202
    dup = await r.client.post("/gpu/jobs", json=one)
    assert dup.status == 409
    assert await dup.json() == {"error": f"prompt_id {MINE_ID} is already in use"}
    twice = await r.client.post("/gpu/jobs", json={"model": STACK, "prompts": [
        {"prompt": GRAPH, "prompt_id": "a"}, {"prompt": GRAPH, "prompt_id": "a"}]})
    assert twice.status == 409
    assert len(r.store.all()) == 1


@pytest.mark.parametrize("body, needle", [
    ({"prompts": []}, "non-empty list"),
    ({"prompts": [GRAPH]}, "prompt 0 must be a submit body"),
    ({"prompts": [{"prompt": {}}]}, "prompt 0 must be a submit body"),
    ({"prompts": [{"prompt": GRAPH, "prompt_id": 7}]}, "prompt_id must be"),
    ({"prompts": [{"prompt": GRAPH, "prompt_id": ""}]}, "prompt_id must be"),
    # The stack is asked for its history by this id: one that reads as a
    # path, or as two, would wedge every render behind it.
    ({"prompts": [{"prompt": GRAPH, "prompt_id": "x/y"}]}, "prompt_id must be"),
    ({"prompts": [{"prompt": GRAPH, "prompt_id": "a?b"}]}, "prompt_id must be"),
    ({"prompts": [{"prompt": GRAPH, "prompt_id": ".."}]}, "prompt_id must be"),
    ({"prompts": [{"prompt": GRAPH, "prompt_id": "."}]}, "prompt_id must be"),
    ({"prompts": [{"prompt": GRAPH, "prompt_id": "-rf"}]}, "prompt_id must be"),
    # How a workflow with no id is known. Chosen by a submitter, one job
    # would answer to another's.
    ({"prompts": [{"prompt": GRAPH, "prompt_id": "0123456789abcdef0123456789abcdef-0"}]},
     "prompt_id must be"),
    ({"prompts": [{"prompt": GRAPH, "prompt_id": "a" * 129}]}, "prompt_id must be"),
    ({"prompts": [{"prompt": GRAPH}], "workflows": [GRAPH]}, "not both"),
])
async def test_a_bad_submit_body_is_400(rig, body, needle):
    r = await rig()
    resp = await r.client.post("/gpu/jobs", json={"model": STACK, **body})
    assert resp.status == 400 and needle in (await resp.json())["error"]
    assert r.store.all() == []


async def test_a_models_jobs_are_listed_no_more_of_them_than_asked_for(rig):
    r = await rig()
    done = r.store.submit(STACK, [GRAPH], fronts=[{"prompt_id": MINE_ID, "number": 1, "body": {}}])
    r.store.mark_done(done, done.workflows[0], [])
    queued = r.store.submit(STACK, [GRAPH, {"7": {}}])
    r.store.mark_running(queued, queued.workflows[0])
    queued.workflows[0].prompt_id = "on-the-stack"
    r.store.submit(OTHER, [GRAPH])

    async def listed(query: str) -> list:
        return (await (await r.client.get("/gpu/jobs" + query)).json())["jobs"]

    everything = await listed("")
    assert len(everything) == 3
    assert all("prompt" not in w for j in everything for w in j["workflows"])
    mine = await listed(f"?model={STACK}&prompts=1")
    assert [j["id"] for j in mine] == [done.id, queued.id]
    assert "prompt" not in mine[0]["workflows"][0], "a finished graph is not kept, or shown"
    assert [w["prompt"] for w in mine[1]["workflows"]] == [GRAPH, {"7": {}}]
    assert mine[0]["finished_wall"] == done.finished and mine[1]["created_wall"] == queued.created
    # What a queue is drawn from, a history entry, and what a front keeps
    # copies beside: each without the rest.
    assert [j["id"] for j in await listed(f"?model={STACK}&open=1")] == [queued.id]
    assert [j["id"] for j in await listed(f"?model={STACK}&prompt_id={MINE_ID}")] == [done.id]
    assert [j["id"] for j in await listed("?prompt_id=on-the-stack")] == [queued.id]
    assert await listed(f"?model={STACK}&prompt_id=nobody-s") == []
    # A workflow with no id of either kind is known by its place in its job.
    assert [j["id"] for j in await listed(f"?prompt_id={queued.id}-1")] == [queued.id]
    assert await listed(f"?prompt_id={queued.id}-0") == [], "that one has an id of its own"
    assert await listed(f"?model={STACK}&ids=1") == [
        {"id": done.id, "model": STACK}, {"id": queued.id, "model": STACK}]
    assert await listed("?model=ghost:1") == []


async def test_the_jobs_that_settled_last_are_listed_without_the_rest(rig):
    r = await rig()
    jobs = [r.store.submit(STACK, [GRAPH]) for _ in range(4)]
    first, second, third, waiting = jobs
    # Settled out of the order they were queued in: a history lists them in
    # the order they settled, and that is the order the last few are taken in.
    for job, at in ((second, 10.0), (third, 20.0), (first, 30.0)):
        r.store.mark_done(job, job.workflows[0], [])
        job.finished = job.created + at
    cancelled = r.store.submit(STACK, [GRAPH])
    r.store.cancel(cancelled)

    async def ids(query: str) -> list:
        return [j["id"] for j in
                (await (await r.client.get(f"/gpu/jobs?model={STACK}{query}")).json())["jobs"]]

    assert await ids("&settled=1") == [first.id, second.id, third.id], \
        "with a result: not the one still queued, and not the one cancelled"
    assert await ids("&settled=1&last=2") == [first.id, third.id], "the two that settled last"
    assert await ids("&settled=1&last=1") == [first.id]
    assert await ids("&settled=1&last=0") == []
    assert await ids("&settled=1&last=50") == [first.id, second.id, third.id]
    assert len(await ids("&last=1")) == 5, "`last` is of those that settled, or it is nothing"


async def test_one_workflow_of_a_batch_is_cancelled_or_marked_withdrawn(rig):
    r = await rig()
    job = r.store.submit(STACK, [GRAPH, GRAPH, GRAPH])
    r.store.mark_running(job, job.workflows[0])

    body = await (await r.client.delete(f"/gpu/jobs/{job.id}?workflow=2")).json()
    assert [w["state"] for w in body["workflows"]] == [RUNNING, PENDING, CANCELLED]
    # A running prompt is the stack's: left alone, unless its client took it
    # off the stack's queue and says so.
    await r.client.delete(f"/gpu/jobs/{job.id}?workflow=0")
    assert job.workflows[0].state == RUNNING and not job.workflows[0].withdrawn
    body = await (await r.client.delete(f"/gpu/jobs/{job.id}?workflow=0&withdrawn=1")).json()
    assert job.workflows[0].withdrawn and body["workflows"][0]["withdrawn"] is True
    assert job.workflows[1].state == PENDING, "nobody named it"
    for bad in ("3", "-1", "x", "9" * 5000):
        assert (await r.client.delete(f"/gpu/jobs/{job.id}?workflow={bad}")).status == 404
    # No workflow named: the whole batch, as before.
    await r.client.delete(f"/gpu/jobs/{job.id}")
    assert job.workflows[1].state == CANCELLED


# ---- /m/ goes to the front -----------------------------------------------------------


async def test_the_model_route_of_a_fronted_entry_is_handed_to_its_front(rig):
    r = await rig(allow_uids={TENANT, ME})
    resp = await r.own.get(f"/m/{STACK}/history/abc?max_items=2", headers=named(TENANT))
    assert resp.status == 200
    assert await resp.json() == {"front": "/history/abc", "query": {"max_items": "2"}}
    posted = await r.client.post(f"/m/{STACK}/prompt", json={"prompt": GRAPH})
    assert posted.status == 200
    # A name the caller sends on the port never passes through as its own.
    await r.client.get(f"/m/{STACK}/queue", headers=named(0))
    # The front is told who asked: the user a front named to vramux, or the
    # owner of the socket the request came from.
    assert r.front.clients == [("/history/abc?max_items=2", str(TENANT)),
                               ("/prompt", str(ME)), ("/queue", str(ME))]

    # The path and query reach the front as they were sent, not as they
    # decode: a `#` in a file name is still part of the name.
    r.front.clients.clear()
    view = await r.client.get(f"/m/{STACK}/view?filename=a%23b%26c.png&type=output")
    assert (await view.json())["query"] == {"filename": "a#b&c.png", "type": "output"}
    assert r.front.clients == [("/view?filename=a%23b%26c.png&type=output", str(ME))]

    ws = await r.own.ws_connect(f"/m/{STACK}/ws", headers=named(TENANT))
    assert (await ws.receive(timeout=2)).data == "from the front"
    await ws.send_str("ping")
    assert (await ws.receive(timeout=2)).data == "echo:ping"
    await ws.close()
    assert r.front.clients[-1] == ("/ws", str(TENANT))

    reached = len(r.front.clients)
    assert (await r.own.get(f"/m/{STACK}/queue", headers=named(STRANGER))).status == 404
    assert len(r.front.clients) == reached, "a caller the entry does not answer never reaches it"
    assert r.arbiter.events == [f"start:{LLM}"], "nothing loads"


async def test_an_answer_with_nothing_in_it_is_handed_on_as_the_front_gave_it(rig):
    r = await rig()

    async def handle(request):
        return web.Response(status=200)          # as a queue edit is answered

    r.front.handle = handle
    await r.runner.cleanup()
    await rig.listen(r)
    resp = await r.client.post(f"/m/{STACK}/queue", json={"clear": True})
    assert resp.status == 200 and await resp.read() == b""
    assert "Content-Type" not in resp.headers, "none was given, and none is made up"


async def test_what_a_front_sets_for_one_caller_is_not_sent_with_the_next_ones(rig):
    r = await rig()
    seen = []

    async def handle(request):
        seen.append(request.headers.get("Cookie"))
        resp = web.json_response({})
        resp.set_cookie("session", "the-first-caller-s")
        return resp

    r.front.handle = handle
    await r.runner.cleanup()
    await rig.listen(r)
    url = str(r.client.make_url(f"/m/{STACK}/queue"))
    for _ in range(3):
        # Each a caller of its own, with no cookie to send.
        async with aiohttp.ClientSession(cookie_jar=aiohttp.DummyCookieJar()) as caller:
            async with caller.get(url) as resp:
                assert resp.status == 200 and "session" in resp.headers.get("Set-Cookie", "")
    assert seen == [None, None, None], \
        "one session carries every caller's requests to the front, and keeps nothing between them"


async def test_a_socket_asked_for_that_is_no_handshake_opens_nothing(rig):
    r = await rig()
    resp = await r.client.get(f"/m/{STACK}/ws", headers={"Upgrade": "websocket"})
    assert resp.status == 400
    assert r.front.clients == [], "nothing was opened to the front for it"


async def test_a_front_that_is_away_is_a_502_not_a_load(rig):
    r = await rig(front=False)
    resp = await r.client.get(f"/m/{STACK}/system_stats")
    assert resp.status == 502 and resp.headers["Retry-After"]
    assert "is not answering" in (await resp.json())["error"]
    assert r.arbiter.events == [f"start:{LLM}"]


async def test_whoever_listens_on_the_entrys_port_is_handed_nothing(rig, monkeypatch):
    # The front is down, and its port is free for any local user to bind.
    # vramux does not go to that port at all: what it has for a front goes
    # to the front's socket file, which only its own user can create.
    # Somebody answering on the port, saying everything a front would, gets
    # no prompt, no caller's request, and not so much as a connection.
    r = await rig(allow_uids={TENANT}, front=False)
    connections = []

    async def squat(reader, writer):
        connections.append(await reader.read(65536))
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                     b"Content-Length: 14\r\n\r\n{\"here\": true}")
        await writer.drain()
        writer.close()

    squatter = await asyncio.start_server(squat, "127.0.0.1", r.port)
    try:
        sent = await r.own.post("/gpu/jobs", headers=named(TENANT), json={
            "model": STACK, "prompts": [{"prompt": GRAPH, "extra_data": {"secret": "the tenant's"}}]})
        assert sent.status == 202
        job = r.store.get((await sent.json())["id"])
        flip_now(r, monkeypatch)
        handed = await r.own.post(f"/m/{STACK}/prompt", headers=named(TENANT),
                                  json={"prompt": GRAPH})
        assert handed.status == 502
        await asyncio.sleep(0.4)
        assert connections == []
        assert job.state == PENDING and r.arbiter.events == [f"start:{LLM}"]
    finally:
        squatter.close()
        await squatter.wait_closed()


# ---- the scheduler and the front -----------------------------------------------------


async def test_the_scheduler_reaches_a_fronted_stack_through_its_front(rig, monkeypatch):
    r = await rig()
    at_stop = []
    r.front.on_stop = lambda: at_stop.append(
        (STACK in {x.tag for x in r.arbiter.residents}, f"stop:{STACK}" in r.arbiter.events))
    job = r.store.submit(STACK, [GRAPH])
    flip_now(r, monkeypatch)
    await render_over(r)
    assert job.state == DONE and r.fake.prompts == [GRAPH]
    methods = [(m, sub) for m, sub, _h in r.front.seen]
    assert methods[0] == ("GET", ""), "asked whether it is there before the card moved"
    assert ("POST", "/prompt") in methods
    assert methods[-1] == ("DELETE", "")
    assert at_stop == [(True, False)], "told while its stack was still up, before the stop"
    stack = r.arbiter.upstream_for(STACK)
    for method, sub, headers in r.front.seen[1:]:
        assert headers[UPSTREAM_HEADER] == stack, (method, sub)
        assert float(headers[SINCE_HEADER]) > 0, "each render is told apart from the last"
    assert len({h[SINCE_HEADER] for _m, _s, h in r.front.seen[1:]}) == 1
    # The entry, as the front handed it over, stays with the job: the stack
    # is stopped, and the front answers for it from here on.
    assert job.workflows[0].history["status"]["status_str"] == "success"
    assert r.arbiter.events == [f"start:{LLM}", f"stop:{LLM}", f"start:{STACK}", f"stop:{STACK}"]


async def test_the_card_does_not_move_for_a_stack_whose_front_is_away(rig, monkeypatch, caplog):
    r = await rig(front=False)
    caplog.set_level(logging.WARNING, logger="vramux.scheduler")
    job = r.store.submit(STACK, [GRAPH])
    flip_now(r, monkeypatch)
    await asyncio.sleep(0.4)
    assert job.state == PENDING and r.sch.mode != RENDER
    assert r.arbiter.events == [f"start:{LLM}"], "the language model kept the card"
    assert caplog.text.count("its front") == 1, "said once, not once a retry"
    assert job.workflows[0].attempts == 0, "nobody's job is at fault"

    await rig.listen(r)
    await render_over(r)
    assert job.state == DONE


async def test_another_models_jobs_do_not_wait_for_a_front_that_is_not_theirs(rig, monkeypatch):
    r = await rig(front=False)
    stuck = r.store.submit(STACK, [GRAPH])          # the older job: its front is away
    theirs = r.store.submit(OTHER, [{"9": {}}])     # a model with no front at all
    flip_now(r, monkeypatch)
    await until(lambda: theirs.state == DONE, timeout=5)
    assert r.fake.prompts == [{"9": {}}]
    assert stuck.state == PENDING and f"start:{STACK}" not in r.arbiter.events
    # And the one that waited runs when its front is there.
    await rig.listen(r)
    await until(lambda: stuck.state == DONE, timeout=5)


async def test_no_window_is_held_open_on_a_stack_whose_front_is_away(rig, monkeypatch, caplog):
    r = await rig(front=False)
    caplog.set_level(logging.WARNING, logger="vramux.scheduler")
    # Asked for while the front is away: refused, and said why.
    resp = await r.client.post("/gpu/jobs/window", json={"model": STACK, "minutes": 5})
    assert resp.status == 503 and resp.headers["Retry-After"]
    assert "is not answering" in (await resp.json())["error"] and r.sch.window is None
    # Opened while it was there, and the front gone before the card moved:
    # closed, not left to hold every other render back and to take the card
    # whenever a front appears.
    r.sch.open_window(r.stack, None, 5.0)
    theirs = r.store.submit(OTHER, [{"9": {}}])
    monkeypatch.setattr(sched_mod, "QUIET_GRACE", 0.0)
    await until(lambda: r.sch.window is None)
    assert "render window on stack:1 closed: its front is not answering" in caplog.text
    await until(lambda: theirs.state == DONE, timeout=5)
    await rig.listen(r)
    await asyncio.sleep(0.3)
    assert f"start:{STACK}" not in r.arbiter.events, "no window, no work: the card stays"


async def test_a_front_that_cannot_reach_the_stack_is_a_lost_stack_not_a_failed_prompt(
        rig, monkeypatch, caplog):
    r = await rig()
    caplog.set_level(logging.INFO, logger="vramux.scheduler")
    r.front.unreached = True
    job = r.store.submit(STACK, [GRAPH])
    flip_now(r, monkeypatch)
    await until(lambda: "lost the stack" in caplog.text, timeout=5)
    wf = job.workflows[0]
    assert wf.error is None and job.state != "failed", \
        "a gateway's answer is not the stack's verdict on the prompt"
    assert r.fake.prompts == []
    # The stack answers again: the prompt runs.
    r.front.unreached = False
    await until(lambda: job.state == DONE, timeout=5)
    assert r.fake.prompts == [GRAPH]


async def test_a_stack_lost_every_time_it_comes_up_is_tried_less_and_less_often(rig, monkeypatch):
    # Each of these flips succeeds: the stack starts. Counted per flip, the
    # wait never grew, and the language models lost the card every half
    # minute for as long as the stack stayed unreachable.
    monkeypatch.setattr(sched_mod, "_FLIP_RETRY", 0.05)
    r = await rig()
    r.front.unreached = True
    r.store.submit(STACK, [GRAPH])
    flip_now(r, monkeypatch)
    await until(lambda: r.sch._lost.get(STACK, 0) >= 3 and r.sch.mode != RENDER, timeout=5)
    lost = r.sch._lost[STACK]
    wait = r.sch._away[STACK] - time.monotonic()
    assert wait > sched_mod.retry_after(lost) * 0.5 > sched_mod.retry_after(1)
    # One render that keeps its stack, and the count starts again.
    r.front.unreached = False
    await until(lambda: r.store.all()[0].state == DONE, timeout=5)
    assert STACK not in r.sch._lost


async def test_a_stack_that_keeps_being_lost_does_not_keep_another_models_jobs_waiting(
        rig, monkeypatch):
    monkeypatch.setattr(sched_mod, "_FLIP_RETRY", 30.0)      # the shipped wait
    r = await rig()
    r.front.unreached = True
    stuck = r.store.submit(STACK, [GRAPH])          # the older job, on the stack that is lost
    theirs = r.store.submit(OTHER, [{"9": {}}])
    flip_now(r, monkeypatch)
    # The wait for the lost stack is that entry's alone. The other model's
    # job runs at once, not half a minute later, and not never.
    await until(lambda: theirs.state == DONE, timeout=5)
    assert r.fake.prompts == [{"9": {}}]
    assert stuck.state == RUNNING and r.sch._lost == {STACK: 1}
    assert r.arbiter.events.count(f"start:{STACK}") == 1, "and it is not tried again yet"


def test_the_wait_after_any_number_of_failures_is_a_number():
    # Doubled once per failure it stopped being one a float can hold after
    # a thousand of them, ten days in, and the error ended the scheduler.
    for failures in (0, 1, 33, 1025, 10**6):
        assert 0 < sched_mod.retry_after(failures) <= sched_mod._FLIP_RETRY_MAX


async def test_a_front_that_restarts_mid_render_does_not_cost_the_render(rig, monkeypatch, caplog):
    monkeypatch.setattr(sched_mod, "_FRONT_POLL", 0.02)
    monkeypatch.setattr(sched_mod, "_FRONT_PATIENCE", 5.0)
    r = await rig()
    caplog.set_level(logging.INFO, logger="vramux.scheduler")
    r.fake.gate = asyncio.Event()
    job = r.store.submit(STACK, [GRAPH])
    flip_now(r, monkeypatch)
    await until(lambda: r.fake.prompts)
    # The front goes away under a prompt the stack is still running...
    await r.runner.cleanup()
    await until(lambda: "its front went away mid-render" in caplog.text)
    assert r.sch.mode == RENDER and STACK in {x.tag for x in r.arbiter.residents}
    # ...and is back: a new process, which has to be told nothing.
    r.front = MinimalFront()
    await rig.listen(r)
    await until(lambda: "its front is back" in caplog.text)
    r.fake.gate.set()
    await render_over(r)
    assert job.state == DONE and job.workflows[0].attempts == 1
    assert r.fake.prompts == [GRAPH], "rendered once"
    assert "lost the stack" not in caplog.text
    assert r.arbiter.events.count(f"start:{STACK}") == 1


async def test_a_prompt_a_restarting_front_never_passed_on_is_sent_again(rig, monkeypatch, caplog):
    # The front took the prompt and was gone before the stack had it. The
    # stack has no trace of it, so it never got there: it is sent once more,
    # in the same render, and that is still one submission.
    r = await rig()
    caplog.set_level(logging.INFO, logger="vramux.scheduler")
    r.front.drop_prompts = 1
    job = r.store.submit(STACK, [GRAPH])
    flip_now(r, monkeypatch)
    await render_over(r)
    assert job.state == DONE and job.workflows[0].attempts == 1
    assert r.fake.prompts == [GRAPH], "the stack saw it once"
    assert [m for m, sub, _h in r.front.seen if sub == "/prompt"] == ["POST", "POST"]
    assert "lost the stack" not in caplog.text
    assert r.arbiter.events.count(f"start:{STACK}") == 1


async def test_a_front_that_stays_away_mid_render_is_a_lost_stack(rig, monkeypatch, caplog):
    monkeypatch.setattr(sched_mod, "_FRONT_POLL", 0.02)
    monkeypatch.setattr(sched_mod, "_FRONT_PATIENCE", 0.2)
    r = await rig()
    caplog.set_level(logging.INFO, logger="vramux.scheduler")
    r.fake.gate = asyncio.Event()
    job = r.store.submit(STACK, [GRAPH])
    flip_now(r, monkeypatch)
    await until(lambda: r.fake.prompts)
    await r.runner.cleanup()
    await until(lambda: "lost the stack" in caplog.text, timeout=5)
    await until(lambda: f"stop:{STACK}" in r.arbiter.events)
    assert job.state == RUNNING and job.workflows[0].error is None, \
        "settled on the next render, from its prompt id"
    assert r.arbiter.events.count(f"start:{STACK}") == 1, "and no flip while it is away"
    r.fake.gate.set()

"""vramux's side of a front: what it offers the process that answers for a
stack on its `front_port`, and what it asks of it.

The front here is the least one that keeps the contract: it says it is
there, hears that its stack is stopping, and forwards the scheduler's
requests to the address they name. vramux knows nothing more about a front
than this file shows.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from vramux import residency, scheduler as sched_mod
from vramux.jobs import CANCELLED, DONE, PENDING, RUNNING, JobStore
from vramux.peers import FOR_UID
from vramux.router import make_app
from vramux.scheduler import FRONT_STACK, RENDER, SINCE_HEADER, UPSTREAM_HEADER, Scheduler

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


class MinimalFront:
    """The scheduler's side of a front port, and nothing else."""

    def __init__(self) -> None:
        self.seen = []          # (method, path below FRONT_STACK, headers) of each request
        self.clients = []       # (path, the uid vramux named) of each request handed on
        self.unreached = False  # answer as a front whose stack does not
        self.session = None

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", self.handle)
        return app

    async def handle(self, request):
        path = "/" + request.match_info["path"]
        if not path.startswith(FRONT_STACK):
            self.clients.append((path, request.headers.get(FOR_UID)))
            if request.headers.get("Upgrade", "").lower() == "websocket":
                ws = web.WebSocketResponse()
                await ws.prepare(request)
                await ws.send_str("from the front")
                async for msg in ws:
                    await ws.send_str("echo:" + msg.data)
                return ws
            return web.json_response({"front": path, "query": request.query_string})
        sub = path[len(FRONT_STACK):]
        self.seen.append((request.method, sub, dict(request.headers)))
        if sub in ("", "/"):
            return web.json_response({"here": True})
        if self.unreached:
            return web.json_response({"error": "the stack did not answer"}, status=502)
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
        r.arbiter = StackArbiter(str(stack_server.make_url("")).rstrip("/"),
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
        r.client = TestClient(TestServer(make_app(reg, r.arbiter, scheduler=r.sch)))
        await r.client.start_server()
        opened.append(r.client)
        r.front = MinimalFront()
        r.runner = None
        if front:
            await r_listen(r)
        await r.arbiter.acquire(spec(LLM))
        r.arbiter.release(LLM)
        return r

    async def r_listen(r):
        r.runner = web.AppRunner(r.front.app(), access_log=None)
        await r.runner.setup()
        await web.TCPSite(r.runner, "127.0.0.1", r.port).start()
        opened.extend([r.runner, r.front])

    build.listen = r_listen
    yield build
    for thing in opened:
        await (thing.cleanup() if isinstance(thing, web.AppRunner) else thing.close())
    await stack_server.close()


def named(uid) -> dict:
    """Headers that name whom a request is for. The test process runs as
    vramux's own user, which is the one caller vramux believes."""
    return {FOR_UID: "unknown" if uid is None else str(uid)}


def flip_now(r, monkeypatch):
    monkeypatch.setattr(sched_mod, "QUIET_GRACE", 0.0)
    r.sch.wake()


async def render_over(r):
    await until(lambda: r.sch.mode != RENDER and f"stop:{STACK}" in r.arbiter.events, timeout=5)


# ---- what a front is told ------------------------------------------------------------


async def test_the_listing_shows_vramuxs_own_user_every_front_and_its_jobs(rig):
    r = await rig(allow_uids={TENANT})
    job = r.store.submit(STACK, [GRAPH])
    r.store.submit(OTHER, [GRAPH])
    body = await (await r.client.get("/gpu/fronts")).json()
    assert body == {"jobs_loaded": True, "fronts": [{
        "model": STACK, "port": r.port, "private": True,
        "upstream": None, "since": None, "jobs": [job.id],
    }]}, "an entry with no front is not a front; ids only, nothing a job holds"


@pytest.mark.parametrize("uid", [1000, 0, None])
async def test_the_listing_leaves_a_private_front_out_for_anybody_else(rig, uid):
    r = await rig(allow_uids={TENANT})
    assert await (await r.client.get("/gpu/fronts", headers=named(uid))).json() == {"fronts": []}
    listed = await (await r.client.get("/gpu/fronts", headers=named(TENANT))).json()
    assert [f["model"] for f in listed["fronts"]] == [STACK]
    assert "jobs" not in listed["fronts"][0] and "jobs_loaded" not in listed


async def test_one_front_is_shown_to_its_callers_and_to_nobody_else(rig):
    r = await rig(allow_uids={TENANT})
    seen = await r.client.get(f"/gpu/fronts/{STACK}", headers=named(TENANT))
    assert seen.status == 200
    assert await seen.json() == {"model": STACK, "port": r.port, "private": True,
                                 "upstream": None, "since": None}
    ghost = await r.client.get("/gpu/fronts/ghost:1", headers=named(1000))
    for uid in (1000, 0, None):
        hidden = await r.client.get(f"/gpu/fronts/{STACK}", headers=named(uid))
        assert hidden.status == ghost.status == 404
        assert (await hidden.text()).replace(STACK, "ghost:1") == await ghost.text()
    # Named by nobody, the caller is whoever owns the socket: this process.
    assert (await r.client.get(f"/gpu/fronts/{STACK}")).status == 404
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


async def test_a_name_from_vramuxs_own_user_is_who_the_request_is_from(rig, caplog):
    r = await rig(allow_uids={TENANT})
    caplog.set_level(logging.INFO, logger="vramux.router")
    refused = await r.client.post("/gpu/jobs", json={"model": STACK, "workflow": GRAPH},
                                  headers=named(1000))
    assert refused.status == 400
    sent = await r.client.post("/gpu/jobs", json={"model": STACK, "workflow": GRAPH},
                               headers=named(TENANT))
    assert sent.status == 202
    job = r.store.get((await sent.json())["id"])
    assert job.uid == TENANT, "the job is the named user's, not the forwarder's"
    assert f"{STACK}: job {job.id} (1 workflow(s)) from uid {TENANT}" in caplog.text
    # A name that is not a uid names nobody, and nobody is refused.
    for bad in ("unknown", "", "-1", "0x10", "1000 4242"):
        resp = await r.client.get(f"/gpu/fronts/{STACK}", headers={FOR_UID: bad})
        assert resp.status == 404, bad


async def test_nobody_is_named_on_a_box_with_no_front(rig):
    r = await rig(allow_uids={TENANT}, fronted=False)
    # The header is read only while some entry has a front: with none, a
    # caller is the owner of its socket, as it always was.
    resp = await r.client.post("/gpu/jobs", json={"model": STACK, "workflow": GRAPH},
                               headers=named(TENANT))
    assert resp.status == 400 and "not found" in (await resp.json())["error"]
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
    ({"prompts": [{"prompt": GRAPH, "prompt_id": 7}]}, "prompt_id must be a non-empty string"),
    ({"prompts": [{"prompt": GRAPH}], "workflows": [GRAPH]}, "not both"),
])
async def test_a_bad_submit_body_is_400(rig, body, needle):
    r = await rig()
    resp = await r.client.post("/gpu/jobs", json={"model": STACK, **body})
    assert resp.status == 400 and needle in (await resp.json())["error"]
    assert r.store.all() == []


async def test_a_models_queue_is_listed_with_the_graphs_still_to_run(rig):
    r = await rig()
    done = r.store.submit(STACK, [GRAPH])
    r.store.mark_done(done, done.workflows[0], [])
    queued = r.store.submit(STACK, [GRAPH, {"7": {}}])
    r.store.mark_running(queued, queued.workflows[0])
    r.store.submit(OTHER, [GRAPH])

    everything = (await (await r.client.get("/gpu/jobs")).json())["jobs"]
    assert len(everything) == 3 and all("prompt" not in w for j in everything
                                        for w in j["workflows"])
    mine = (await (await r.client.get(f"/gpu/jobs?model={STACK}&prompts=1")).json())["jobs"]
    assert [j["id"] for j in mine] == [done.id, queued.id]
    assert "prompt" not in mine[0]["workflows"][0], "a finished graph is not kept, or shown"
    assert [w["prompt"] for w in mine[1]["workflows"]] == [GRAPH, {"7": {}}]
    assert mine[0]["finished_wall"] == done.finished and mine[1]["created_wall"] == queued.created
    assert (await (await r.client.get("/gpu/jobs?model=ghost:1")).json())["jobs"] == []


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
    for bad in ("3", "-1", "x"):
        assert (await r.client.delete(f"/gpu/jobs/{job.id}?workflow={bad}")).status == 404
    # No workflow named: the whole batch, as before.
    await r.client.delete(f"/gpu/jobs/{job.id}")
    assert job.workflows[1].state == CANCELLED


# ---- /m/ goes to the front -----------------------------------------------------------


async def test_the_model_route_of_a_fronted_entry_is_handed_to_its_front(rig):
    r = await rig(allow_uids={TENANT, ME})
    resp = await r.client.get(f"/m/{STACK}/history/abc?max_items=2", headers=named(TENANT))
    assert resp.status == 200
    assert await resp.json() == {"front": "/history/abc", "query": "max_items=2"}
    posted = await r.client.post(f"/m/{STACK}/prompt", json={"prompt": GRAPH})
    assert posted.status == 200
    # The front is told who asked: the user named to vramux, or the caller
    # itself. A name the caller sends never passes through as its own.
    assert r.front.clients == [("/history/abc", str(TENANT)), ("/prompt", str(ME))]

    ws = await r.client.ws_connect(f"/m/{STACK}/ws", headers=named(TENANT))
    assert (await ws.receive(timeout=2)).data == "from the front"
    await ws.send_str("ping")
    assert (await ws.receive(timeout=2)).data == "echo:ping"
    await ws.close()
    assert r.front.clients[-1] == ("/ws", str(TENANT))

    assert (await r.client.get(f"/m/{STACK}/queue", headers=named(STRANGER))).status == 404
    assert len(r.front.clients) == 3, "a caller the entry does not answer never reaches it"
    assert r.arbiter.events == [f"start:{LLM}"], "nothing loads"


async def test_a_front_that_is_away_is_a_502_not_a_load(rig):
    r = await rig(front=False)
    resp = await r.client.get(f"/m/{STACK}/system_stats")
    assert resp.status == 502 and resp.headers["Retry-After"]
    assert "is not answering" in (await resp.json())["error"]
    assert r.arbiter.events == [f"start:{LLM}"]


# ---- the scheduler and the front -----------------------------------------------------


async def test_the_scheduler_reaches_a_fronted_stack_through_its_front(rig, monkeypatch):
    r = await rig()
    job = r.store.submit(STACK, [GRAPH])
    flip_now(r, monkeypatch)
    await render_over(r)
    assert job.state == DONE and r.fake.prompts == [GRAPH]
    methods = [(m, sub) for m, sub, _h in r.front.seen]
    assert methods[0] == ("GET", ""), "asked whether it is there before the card moved"
    assert ("POST", "/prompt") in methods
    assert methods[-1] == ("DELETE", ""), "told before its stack was stopped"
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

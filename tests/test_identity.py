"""A private entry answers the uids it lists, on every route that names it.

The caller's uid comes from the kernel's socket table, so these tests read the
real table — the test client's socket is in it — and rewrite its uid column to
whoever the test says is calling. `None` hands over an empty table: a caller
nobody can find.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from vramux.console import render
from vramux.jobs import JobStore
from vramux.peers import PeerUids
from vramux.registry import KIND_DOCKER
from vramux.router import ROUTER, make_app
from vramux.scheduler import Scheduler

from test_lease import snapshot
from test_scheduler import until
from test_residency import packing_arbiter, spec

MINE = "mine:1"
TENANT = 4242
STRANGER = 1000


class Caller:
    """Who the kernel says is on the other end."""

    def __init__(self) -> None:
        self.uid = None

    def read(self, path: str) -> str:
        lines = Path(path).read_text().splitlines()
        if self.uid is None:
            return lines[0] + "\n"
        out = [lines[0]]
        for line in lines[1:]:
            cols = line.split()
            if len(cols) > 7:
                cols[7] = str(self.uid)
            out.append(" ".join(cols))
        return "\n".join(out) + "\n"


class Reg:
    def __init__(self, *specs):
        self._specs = {s.tag: s for s in specs}

    def get(self, tag):
        return self._specs.get(tag)

    def all(self):
        return list(self._specs.values())


async def _now(value):
    return value


@pytest.fixture
async def rig(tmp_path):
    mine = spec(MINE, kind=KIND_DOCKER, jobs="comfy", private=True,
                allow_uids=frozenset({TENANT}), idle_timeout=0)
    llm = spec("llm:27b")
    arbiter = packing_arbiter({MINE: 1000, "llm:27b": 1000}, free_mb=20000)
    for s in (mine, llm):
        await arbiter.acquire(s)
        arbiter.release(s.tag)
    arbiter.observer.snapshot = lambda: _now(snapshot(used=7000))
    store = JobStore(tmp_path / "jobs.json")
    sch = Scheduler(Reg(mine, llm), arbiter, store)
    caller = Caller()
    app = make_app(Reg(mine, llm), arbiter, scheduler=sch, identity=PeerUids(caller.read))
    client = TestClient(TestServer(app))
    await client.start_server()
    job = store.submit(MINE, [{"1": {"class_type": "SaveImage"}}])
    try:
        yield client, caller, arbiter, sch, job
    finally:
        await client.close()


def _names_nobody_else(body: dict) -> None:
    text = json.dumps(body)
    assert "llm:27b" not in text and "resident" not in text


GHOST = "ghost:1"


async def _same_as_missing(client, method, path, body=None, missing_path=None, missing_body=None):
    """A stranger naming the private entry gets exactly what anybody naming a
    tag that does not exist gets: the refusal reveals nothing, not even that
    the entry is there."""
    hidden = await client.request(method, path, json=body)
    missing = await client.request(method, missing_path or path.replace(MINE, GHOST),
                                   json=missing_body if missing_body is not None else
                                   json.loads(json.dumps(body).replace(MINE, GHOST)) if body else None)
    assert hidden.status == missing.status, (path, hidden.status, missing.status)
    assert hidden.status in (200, 400, 404), path
    text = (await hidden.text()).replace(MINE, GHOST)
    assert text == await missing.text(), path
    assert "llm:27b" not in text


@pytest.mark.parametrize("uid", [STRANGER, 0, None])
async def test_every_route_naming_a_private_entry_answers_as_if_it_did_not_exist(rig, uid):
    client, caller, arbiter, sch, job = rig
    caller.uid = uid
    await _same_as_missing(client, "GET", f"/m/{MINE}/system_stats")
    await _same_as_missing(client, "POST", "/api/generate", {"model": MINE})
    await _same_as_missing(client, "POST", "/api/generate", {"model": MINE, "keep_alive": 0})
    await _same_as_missing(client, "POST", "/api/chat", {"model": MINE})
    await _same_as_missing(client, "POST", "/api/show", {"model": MINE})
    await _same_as_missing(client, "POST", "/v1/chat/completions", {"model": MINE})
    await _same_as_missing(client, "POST", "/gpu/evict", {"tag": MINE})
    await _same_as_missing(client, "POST", "/gpu/jobs", {"model": MINE, "workflow": {"1": {}}})
    await _same_as_missing(client, "GET", f"/gpu/jobs/{job.id}", missing_path="/gpu/jobs/nope")
    await _same_as_missing(client, "DELETE", f"/gpu/jobs/{job.id}", missing_path="/gpu/jobs/nope")
    await _same_as_missing(client, "POST", "/gpu/jobs/window", {"model": MINE, "jobs": 1})
    assert MINE in {r.tag for r in arbiter.residents}, "nothing was evicted"
    assert not job.terminal, "nothing was cancelled"
    assert sch.window is None


@pytest.mark.parametrize("uid", [STRANGER, None])
async def test_a_stranger_cannot_close_a_private_window(rig, uid):
    client, caller, arbiter, sch, job = rig
    caller.uid = uid
    sch.open_window(sch.job_spec(MINE), 1, None)
    resp = await client.delete("/gpu/jobs/window")
    assert resp.status == 200 and await resp.json() == {"closed": False}, "as if none were open"
    assert sch.window is not None


@pytest.mark.parametrize("uid", [STRANGER, None])
async def test_listings_and_state_leave_a_private_entry_out(rig, uid):
    client, caller, arbiter, sch, job = rig
    caller.uid = uid
    sch.open_window(sch.job_spec(MINE), 1, None)
    tags = [m["name"] for m in (await (await client.get("/api/tags")).json())["models"]]
    assert tags == ["llm:27b"]
    ids = [m["id"] for m in (await (await client.get("/v1/models")).json())["data"]]
    assert MINE not in ids and "llm:27b" in ids
    ps = [m["name"] for m in (await (await client.get("/api/ps")).json())["models"]]
    assert ps == ["llm:27b"]
    assert (await (await client.get("/gpu/jobs")).json())["jobs"] == []

    state = await (await client.get("/gpu/state")).json()
    assert state["residents"] == ["llm:27b"]
    assert [r["tag"] for r in state["resident_detail"]] == ["llm:27b"]
    assert MINE not in json.dumps(state)
    assert state["scheduler"]["pending_jobs"] == 0 and state["scheduler"]["window"] is None

    resp = await client.get("/gpu/events")
    async for raw in resp.content:
        line = raw.decode().strip()
        if line.startswith("data:"):
            event = json.loads(line[5:])
            break
    resp.close()
    assert event["residents"] == ["llm:27b"] and MINE not in json.dumps(event)


async def test_an_allowed_uid_reaches_every_route(rig):
    client, caller, arbiter, sch, job = rig
    caller.uid = TENANT
    tags = [m["name"] for m in (await (await client.get("/api/tags")).json())["models"]]
    assert MINE in tags
    assert MINE in [m["name"] for m in (await (await client.get("/api/ps")).json())["models"]]
    assert [j["id"] for j in (await (await client.get("/gpu/jobs")).json())["jobs"]] == [job.id]
    assert (await client.get(f"/gpu/jobs/{job.id}")).status == 200
    state = await (await client.get("/gpu/state")).json()
    assert MINE in state["residents"] and state["scheduler"]["pending_jobs"] == 1
    assert (await client.post("/gpu/jobs", json={"model": MINE, "workflow": {"1": {}}})).status == 202
    assert (await client.post("/api/generate", json={"model": MINE})).status == 200
    assert (await client.post("/gpu/jobs/window", json={"model": MINE, "jobs": 1})).status == 200
    assert (await client.delete("/gpu/jobs/window")).status == 200
    await until(lambda: arbiter.render_hold is None)
    assert (await client.delete(f"/gpu/jobs/{job.id}")).status == 200
    assert (await client.post("/gpu/evict", json={"tag": MINE})).status == 200
    assert MINE not in {r.tag for r in arbiter.residents}


async def test_a_shared_entry_never_reads_the_socket_table(rig):
    client, caller, arbiter, sch, job = rig

    def boom(_path):
        raise AssertionError("no uid lookup for an entry without allow_uids")

    client.app[ROUTER].identity = PeerUids(boom)
    assert (await client.post("/api/generate", json={"model": "llm:27b"})).status == 200


async def test_auto_never_resolves_to_an_entry_the_caller_cannot_see(rig):
    client, caller, arbiter, sch, job = rig
    await arbiter.acquire(sch.job_spec(MINE))
    arbiter.release(MINE)
    assert arbiter.current_tag == MINE, "the private entry is the hottest resident"
    caller.uid = STRANGER
    resp = await client.post("/api/show", json={"model": "auto"})
    assert resp.status == 200
    assert MINE not in await resp.text()
    caller.uid = TENANT
    assert MINE in await (await client.post("/api/show", json={"model": "auto"})).text()


async def test_a_lease_naming_a_private_entry_is_listed_only_for_its_users():
    from vramux.residency import ResidencyArbiter
    from test_lease import FakeObserver, broker

    mine = spec(MINE, kind=KIND_DOCKER, jobs="comfy", private=True,
                allow_uids=frozenset({TENANT}))
    observer = FakeObserver()
    arbiter = ResidencyArbiter(observer=None)
    caller = Caller()
    app = make_app(Reg(mine, spec("llm:27b")), arbiter, broker(observer, sweep_interval=60),
                   identity=PeerUids(caller.read))
    arbiter.observer = observer
    async with TestClient(TestServer(app)) as client:
        caller.uid = TENANT
        for owner in (f"{MINE} batch", "someone"):
            resp = await client.post("/gpu/lease", json={"mb": 1000, "owner": owner, "ttl": 60})
            assert resp.status == 200
        for uid, owners in ((TENANT, {f"{MINE} batch", "someone"}), (STRANGER, {"someone"}),
                            (None, {"someone"})):
            caller.uid = uid
            listed = (await (await client.get("/gpu/lease")).json())["leases"]
            assert {l["owner"] for l in listed} == owners, uid
            state = await (await client.get("/gpu/state")).json()
            assert {l["owner"] for l in state["leases"]} == owners, uid


async def test_a_job_submit_logs_who_sent_it_and_the_console_names_them(rig, caplog):
    client, caller, arbiter, sch, _ = rig
    caller.uid = TENANT
    caplog.set_level(logging.INFO, logger="vramux.router")
    resp = await client.post("/gpu/jobs", json={"model": MINE, "workflow": {"1": {}}})
    job = sch.store.get((await resp.json())["id"])
    assert job.uid == TENANT
    assert f"{MINE}: job {job.id} (1 workflow(s)) from uid {TENANT}" in caplog.text

    sch.store.mark_running(job, job.workflows[0])
    state = await (await client.get("/gpu/state")).json()
    assert state["scheduler"]["running"]["job"] == job.id
    assert state["scheduler"]["running"]["uid"] == TENANT
    drawn = "\n".join(line.text for line in render(state, width=120))
    assert f"running job {job.id[:8]} on {MINE} for uid {TENANT}" in drawn

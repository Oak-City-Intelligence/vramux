"""A private entry answers the uids it lists, on every route that names it.

The caller's uid comes from the kernel's socket table, so these tests read the
real table — the test client's socket is in it — and rewrite its uid column to
whoever the test says is calling. `None` hands over an empty table: a caller
nobody can find.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from vramux.jobs import JobStore
from vramux.peers import PeerUids
from vramux.registry import KIND_DOCKER
from vramux.router import ROUTER, make_app
from vramux.scheduler import Scheduler

from test_lease import snapshot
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


async def _refused(resp):
    assert resp.status == 403, await resp.text()
    body = await resp.json()
    _names_nobody_else(body)
    return body


@pytest.mark.parametrize("uid", [STRANGER, 0, None])
async def test_every_route_naming_a_private_entry_refuses_others(rig, uid):
    client, caller, arbiter, sch, job = rig
    caller.uid = uid
    await _refused(await client.get(f"/m/{MINE}/system_stats"))
    await _refused(await client.post("/api/generate", json={"model": MINE}))
    await _refused(await client.post("/api/chat", json={"model": MINE}))
    await _refused(await client.post("/api/show", json={"model": MINE}))
    await _refused(await client.post("/gpu/evict", json={"tag": MINE}))
    await _refused(await client.post("/gpu/jobs", json={"model": MINE, "workflow": {"1": {}}}))
    await _refused(await client.get(f"/gpu/jobs/{job.id}"))
    await _refused(await client.delete(f"/gpu/jobs/{job.id}"))
    await _refused(await client.post("/gpu/jobs/window", json={"model": MINE, "jobs": 1}))
    sch.open_window(sch.job_spec(MINE), 1, None)
    await _refused(await client.delete("/gpu/jobs/window"))
    assert sch.window is not None, "a refused caller cannot close it either"
    assert MINE in {r.tag for r in arbiter.residents}, "nothing was evicted"
    assert not job.terminal, "nothing was cancelled"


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
    assert (await client.delete(f"/gpu/jobs/{job.id}")).status == 200
    assert (await client.post("/gpu/evict", json={"tag": MINE})).status == 200
    assert MINE not in {r.tag for r in arbiter.residents}


async def test_a_shared_entry_never_reads_the_socket_table(rig):
    client, caller, arbiter, sch, job = rig

    def boom(_path):
        raise AssertionError("no uid lookup for an entry without allow_uids")

    client.app[ROUTER].identity = PeerUids(boom)
    assert (await client.post("/api/generate", json={"model": "llm:27b"})).status == 200

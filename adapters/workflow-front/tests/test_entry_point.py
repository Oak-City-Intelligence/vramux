"""`python -m workflow_front`, as the unit runs it: a process of its own that
is told where vramux is and nothing else."""

from __future__ import annotations

import asyncio
import signal
import sys
from pathlib import Path

import aiohttp
from aiohttp.test_utils import TestServer

from vramux.jobs import JobStore
from vramux.router import make_app
from vramux.scheduler import Scheduler

from conftest import no_live_config  # noqa: F401
from test_front import _free_port
from test_residency import spec
from test_scheduler import STACK, Reg, StackArbiter, stack_spec

HOME = Path(__file__).resolve().parent.parent


async def _answers(url: str, timeout: float = 15.0):
    """The first answer `url` gives, asked until it gives one."""
    deadline = asyncio.get_running_loop().time() + timeout
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                async with session.get(url) as resp:
                    return resp.status, await resp.json()
            except aiohttp.ClientError:
                if asyncio.get_running_loop().time() > deadline:
                    raise AssertionError(f"{url} never answered")
                await asyncio.sleep(0.05)


async def test_it_waits_for_vramux_fronts_what_it_lists_and_stops_when_told(tmp_path, monkeypatch):
    monkeypatch.setenv("VRAMUX_STANDIN_DIR", str(tmp_path / "standin"))
    vramux_port, front_port = _free_port(), _free_port()
    # Started first, with vramux not there yet: it asks until it is.
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "workflow_front", "--vramux", f"http://127.0.0.1:{vramux_port}",
        cwd=HOME, stderr=asyncio.subprocess.PIPE)
    server = None
    try:
        await asyncio.sleep(0.5)
        assert proc.returncode is None, "vramux being away is not a reason to exit"

        arbiter = StackArbiter("http://127.0.0.1:1", drain_timeout=0.2, startup_timeout=5.0)

        async def no_reconcile(_specs):
            return None

        arbiter.reconcile = no_reconcile
        reg = Reg(stack_spec(front_port=front_port), spec("llm:27b"))
        sch = Scheduler(reg, arbiter, JobStore(tmp_path / "jobs.json"))
        server = TestServer(make_app(reg, arbiter, scheduler=sch), port=vramux_port)
        await server.start_server()

        status, stats = await _answers(f"http://127.0.0.1:{front_port}/system_stats")
        assert status == 200 and stats["vramux"]["stack"] == "stopped"
        async with aiohttp.ClientSession() as session:
            async with session.post(f"http://127.0.0.1:{front_port}/prompt",
                                    json={"prompt": {"1": {"class_type": "A", "inputs": {}}}}) as r:
                assert r.status == 200
        assert len(sch.store.all()) == 1, "queued on vramux, by a process that only knows its address"

        proc.send_signal(signal.SIGTERM)
        assert await asyncio.wait_for(proc.wait(), 10) == 0
        log = (await proc.stderr.read()).decode()
        assert "vramux is not answering" in log and "vramux is answering again" in log
        assert f"{STACK}: fronted on 127.0.0.1:{front_port}" in log
        assert "Traceback" not in log, log
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        if server is not None:
            await sch.close()
            await server.close()


def test_vramux_is_found_from_the_settings_its_own_unit_carries(monkeypatch):
    from workflow_front.core import default_url

    for name in ("VRAMUX_HOST", "VRAMUX_PORT"):
        monkeypatch.delenv(name, raising=False)
    assert default_url() == "http://127.0.0.1:11434"
    monkeypatch.setenv("VRAMUX_PORT", "12000")
    assert default_url() == "http://127.0.0.1:12000"
    # Bound to every address, it is still reached on loopback.
    monkeypatch.setenv("VRAMUX_HOST", "0.0.0.0")
    assert default_url() == "http://127.0.0.1:12000"

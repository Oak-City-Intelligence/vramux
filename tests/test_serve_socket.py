"""`python -m vramux`, as the unit runs it: on its port, and beside it on a
socket file only its own user can open, where a front reaches it."""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import sys
from pathlib import Path

import aiohttp

from vramux.private import own_socket

from conftest import Private

CHECKOUT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _env(tmp_path: Path, port: int) -> dict:
    """This test's own everything: the suite's guard has already pointed the
    config, the model dir, `docker` and the socket directory away from the
    machine; the rest of what a served vramux reads or writes follows."""
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": str(CHECKOUT),
        "VRAMUX_PORT": str(port), "VRAMUX_HOST": "127.0.0.1",
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "VRAMUX_CACHE_DIR": str(tmp_path / "cache"),
        "OLLAMA_MODELS": str(tmp_path / "no-ollama"),
    })
    return env


async def _serve(tmp_path: Path, port: int):
    return await asyncio.create_subprocess_exec(
        sys.executable, "-m", "vramux", env=_env(tmp_path, port),
        stderr=asyncio.subprocess.PIPE)


async def _up(port: int, timeout: float = 20.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                async with session.get(f"http://127.0.0.1:{port}/api/version") as resp:
                    if resp.status == 200:
                        return
            except aiohttp.ClientError:
                pass
            if asyncio.get_running_loop().time() > deadline:
                raise AssertionError("vramux never answered on its port")
            await asyncio.sleep(0.05)


async def _stop(proc) -> str:
    if proc.returncode is None:
        proc.send_signal(signal.SIGTERM)
        try:
            await asyncio.wait_for(proc.wait(), 20)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
    return (await proc.stderr.read()).decode()


async def test_vramux_serves_its_port_and_its_socket_file_and_tells_them_apart(tmp_path):
    port = _free_port()
    proc = await _serve(tmp_path, port)
    own = Private(own_socket(port))
    try:
        await _up(port)
        path = own_socket(port)
        assert path.is_socket()
        assert oct(path.parent.stat().st_mode & 0o777) == "0o700", "nobody else can enter"
        async with aiohttp.ClientSession() as session:
            async with session.get(f"http://127.0.0.1:{port}/gpu/fronts") as resp:
                on_port = await resp.json()
        on_file = await (await own.get("/gpu/fronts")).json()
        # The same routes on both. Only on the file is the caller taken for
        # vramux's own user, and told what a front is told.
        assert on_port == {"fronts": []}
        assert on_file == {"fronts": [], "jobs": [], "jobs_loaded": True}
        assert (await (await own.get("/api/version")).json()) == {"version": "vramux-1"}
    finally:
        await own.close()
        log = await _stop(proc)
    assert "Traceback" not in log, log


async def test_a_second_vramux_on_a_port_in_use_leaves_the_firsts_socket_file_alone(tmp_path):
    port = _free_port()
    first = await _serve(tmp_path / "a", port)
    own = Private(own_socket(port))
    second = None
    try:
        await _up(port)
        # Started by mistake on the same port: it cannot have the port, and
        # must not take the file from under the one that is answering on it.
        second = await _serve(tmp_path / "b", port)
        assert await asyncio.wait_for(second.wait(), 20) != 0
        said = (await second.stderr.read()).decode()
        assert "is already answered by another vramux" in said
        resp = await own.get("/gpu/fronts")
        assert resp.status == 200 and "jobs" in await resp.json(), "the first still answers there"
    finally:
        await own.close()
        if second is not None and second.returncode is None:
            second.kill()
            await second.wait()
        await _stop(first)

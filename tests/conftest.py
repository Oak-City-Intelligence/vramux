"""Shared helpers. Everything here is GPU-less and subprocess-less by design:
the whole suite must be runnable on a machine with no card and no llama.cpp.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Iterable, List

import pytest


class FakeStream:
    """Minimal stand-in for `aiohttp.StreamReader` as `_iter_sse` uses it:
    an async iterator over raw byte lines."""

    def __init__(self, lines: Iterable[bytes]) -> None:
        self._lines = list(lines)

    def __aiter__(self) -> AsyncIterator[bytes]:
        async def gen() -> AsyncIterator[bytes]:
            for line in self._lines:
                yield line

        return gen()


def sse(*events: Any) -> FakeStream:
    """Build an SSE byte stream. A `str` event is sent verbatim after `data: `
    (used for `[DONE]` and for deliberately malformed payloads); anything else
    is JSON-encoded. Blank separator lines are interleaved, as a real upstream
    sends them, to prove they are skipped."""
    lines: List[bytes] = []
    for ev in events:
        payload = ev if isinstance(ev, str) else json.dumps(ev)
        lines.append(f"data: {payload}\n".encode())
        lines.append(b"\n")
    return FakeStream(lines)


def chunk(
    *,
    content: str = "",
    reasoning: str = "",
    tool_calls: Any = None,
    finish: str = None,
    role: str = None,
) -> Dict[str, Any]:
    """One OpenAI streaming chat chunk."""
    delta: Dict[str, Any] = {}
    if role:
        delta["role"] = role
    if content:
        delta["content"] = content
    if reasoning:
        delta["reasoning_content"] = reasoning
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


def tc(index: int, *, name: str = None, args: str = None) -> Dict[str, Any]:
    """One tool-call fragment as OpenAI streams them: keyed by `index`, with
    the name on the first fragment and the argument JSON dribbling in after."""
    fn: Dict[str, Any] = {}
    if name is not None:
        fn["name"] = name
    if args is not None:
        fn["arguments"] = args
    return {"index": index, "function": fn}


async def collect(agen: AsyncIterator[bytes]) -> List[Dict[str, Any]]:
    """Drain a translation generator into parsed ollama JSON-lines."""
    out: List[Dict[str, Any]] = []
    async for raw in agen:
        assert raw.endswith(b"\n"), "ollama wire format is newline-delimited JSON"
        out.append(json.loads(raw))
    return out


@pytest.fixture
def isolated_registry(monkeypatch, tmp_path):
    """Point the ollama-blob discovery at an empty tree so tests never see
    this machine's real model store."""
    from vramux import registry as reg

    empty = tmp_path / "no-ollama"
    monkeypatch.setattr(reg, "MANIFESTS_ROOT", empty)
    monkeypatch.setattr(reg, "BLOBS_ROOT", empty)
    return reg


# ---- the live machine is off limits ------------------------------------------
#
# The suite is often run from the very checkout vramux serves from, next to a
# real `models.yml` whose `docker` entries name real compose files. A test that
# builds a bare `ModelRegistry()` and starts the app would read that file, and
# startup reconcile would `docker compose stop` every stack it lists. Keeping
# that from happening used to be each test's job; it is the suite's job now.

DOCKER_SHIM = """#!/bin/sh
# Stand-in installed by tests/conftest.py. A test reached for docker: record
# it, and fail, so the real one is never run and the test is never green.
printf '%s\\n' "$*" >> "$VRAMUX_TEST_DOCKER_LOG"
echo "docker called from the test suite: $*" >&2
exit 1
"""


def docker_calls(log: Path) -> List[str]:
    return log.read_text().splitlines() if log.is_file() else []


def short_dir() -> Path:
    """A fresh directory with a short path: a socket file's path may not be
    long (about a hundred bytes), and pytest's own temp trees are."""
    base = tempfile.gettempdir()
    return Path(tempfile.mkdtemp(prefix="vx-", dir=base if len(base) < 40 else "/tmp"))


async def serve_privately(server, path) -> None:
    """Serve a started test server's app on a socket file as well, as vramux
    serves its own beside its port."""
    from aiohttp import web

    await web.UnixSite(server.runner, str(path)).start()


class Private:
    """A client of a socket file: a process of the user that owns it, which
    is the only kind there can be. `get("/gpu/fronts")`, and so on."""

    def __init__(self, path) -> None:
        import aiohttp

        self.session = aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=str(path)))

    def _url(self, path: str) -> str:
        return "http://socket" + path

    async def get(self, path, **kw):
        return await self.session.get(self._url(path), **kw)

    async def post(self, path, **kw):
        return await self.session.post(self._url(path), **kw)

    async def delete(self, path, **kw):
        return await self.session.delete(self._url(path), **kw)

    async def request(self, method, path, **kw):
        return await self.session.request(method, self._url(path), **kw)

    async def ws_connect(self, path, **kw):
        return await self.session.ws_connect(self._url(path), **kw)

    async def close(self) -> None:
        await self.session.close()


@pytest.fixture(autouse=True)
def no_live_config(monkeypatch, tmp_path):
    """Every test runs away from this machine's configuration, containers
    and socket files: the config and model dir point into an empty temp
    tree, the working directory is that tree, `docker` on PATH is a shim that
    logs the call and fails the test that made it, and the directory vramux
    and a front keep their socket files in is this test's own. A test that
    wants a config writes one and sets `VRAMUX_MODELS_CONFIG` itself, which
    overrides this."""
    home = tmp_path / "isolated"
    shim_dir = home / "bin"
    shim_dir.mkdir(parents=True)
    shim = shim_dir / "docker"
    shim.write_text(DOCKER_SHIM)
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    log = home / "docker-calls.log"

    for prefix in ("VRAMUX_", "MYLLAMA_"):
        monkeypatch.setenv(prefix + "MODELS_CONFIG", str(home / "models.yml"))
        monkeypatch.setenv(prefix + "MODEL_DIR", str(home / "models"))
    monkeypatch.setenv("VRAMUX_TEST_DOCKER_LOG", str(log))
    monkeypatch.setenv("PATH", str(shim_dir) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.chdir(home)
    # The real one holds the socket files a running vramux and its front
    # answer on: a test that bound a name there would take it from them.
    run = short_dir()
    monkeypatch.setenv("VRAMUX_RUN_DIR", str(run))

    yield log

    shutil.rmtree(run, ignore_errors=True)
    calls = docker_calls(log)
    assert not calls, f"this test ran docker: {calls}"

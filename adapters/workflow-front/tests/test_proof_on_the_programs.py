"""The live proof, run against the real programs with no card.

`tools/standin_proof.py` is what proves a fronted stack on a real machine: an
agent's requests, a render, and the swaps counted in the log. Here the same
script, as its own process, drives a real vramux app and the real front. Only
what sits behind them is fake: the backends vramux starts and stops, the
chat model's server, and the workflow server.

The log it reads is this process's, both programs' lines in one file, the
way `journalctl -u vramux -u vramux-front` hands them over.

Who a caller is, both programs read from the kernel's socket table, as in
life. For the run with two users the table is the real one with one column
changed: a socket that connects from 127.0.0.2 is the tenant's, one from
127.0.0.3 a stranger's, and the proof is told which address to call from.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from vramux import residency, scheduler as sched_mod
from vramux.jobs import JobStore
from vramux.peers import PeerUids as VramuxPeers
from vramux.router import make_app
from vramux.scheduler import Scheduler

from workflow_front.core import Core
from workflow_front.peers import PeerUids
from workflow_front.private import own_socket
from workflow_front.serve import Fronts
from workflow_front.standin import StandIn

from conftest import no_live_config, serve_privately  # noqa: F401
from test_front import FrontStack, _free_port
from test_lease import snapshot
from test_residency import CostedObserver, spec
from test_scheduler import STACK, Reg, StackArbiter, stack_spec

PROOF = Path(__file__).resolve().parent.parent / "tools" / "standin_proof.py"
CHAT = "chat:small"
TENANT, STRANGER = 4242, 5555
# Where each of them calls from, and how the kernel's table spells it.
FROM = {"tenant": ("127.0.0.2", TENANT), "stranger": ("127.0.0.3", STRANGER)}


def by_source(path: str) -> str:
    """The kernel's socket table, with every socket that connects from one
    of the addresses above owned by the user who calls from it."""
    owner = {"%02X%02X%02X%02X" % tuple(reversed([int(p) for p in addr.split(".")])): str(uid)
             for addr, uid in FROM.values()}
    lines = Path(path).read_text().splitlines()
    out = [lines[0]]
    for line in lines[1:]:
        cols = line.split()
        if len(cols) > 7 and cols[1].split(":")[0] in owner:
            cols[7] = owner[cols[1].split(":")[0]]
        out.append(" ".join(cols))
    return "\n".join(out) + "\n"
GRAPH = {"3": {"class_type": "KSampler", "inputs": {}},
         "9": {"class_type": "SaveImage", "inputs": {}}}

# A PNG a viewer would open: the proof checks what /view hands back is an image.
PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
       b"\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\xc9\xfe\x92"
       b"\xef\x00\x00\x00\x00IEND\xaeB`\x82")


class ImageStack(FrontStack):
    async def view(self, request):
        return web.Response(body=PNG, content_type="image/png")


class ProofArbiter(StackArbiter):
    """The real arbiter over fake backends, so its swaps and evictions are
    the lines a real one logs. The chat model's server is real enough to
    answer a completion."""

    def __init__(self, stack_url: str, chat_url: str, **kw):
        super().__init__(stack_url, **kw)
        self._chat_url = chat_url

    def upstream_for(self, tag: str) -> str:
        return self._chat_url if tag == CHAT else super().upstream_for(tag)


async def _chat(_request):
    return web.json_response({"choices": [{
        "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]})


class _LogFile(logging.Handler):
    """One line per record, led by its time in epoch seconds."""

    def __init__(self, path: Path) -> None:
        super().__init__(logging.INFO)
        self.path = path

    def emit(self, record: logging.LogRecord) -> None:
        with open(self.path, "a") as fh:
            fh.write(f"{record.created:.3f} {record.levelname} {record.name} :: "
                     f"{record.getMessage()}\n")


@pytest.fixture
async def programs(tmp_path, monkeypatch):
    monkeypatch.setattr(residency, "_BUSY_POLL", 0.01)
    monkeypatch.setattr(sched_mod, "_TICK", 0.02)
    monkeypatch.setattr(sched_mod, "_HISTORY_POLL", 0.02)
    monkeypatch.setattr(sched_mod, "_HANDOVER_POLL", 0.02)
    # The card is the language model's until it has been quiet this long.
    monkeypatch.setattr(sched_mod, "QUIET_GRACE", 0.4)

    log_file = tmp_path / "both-units.log"
    log_file.touch()
    handler = _LogFile(log_file)
    watched = [logging.getLogger("vramux"), logging.getLogger("workflow_front")]
    levels = [lg.level for lg in watched]
    for lg in watched:
        lg.setLevel(logging.INFO)
        lg.addHandler(handler)

    fake = ImageStack()
    stack_server = TestServer(fake.app())
    await stack_server.start_server()
    chat_app = web.Application()
    chat_app.router.add_post("/v1/chat/completions", _chat)
    chat_server = TestServer(chat_app)
    await chat_server.start_server()
    opened = [stack_server, chat_server]

    async def build(allow_uids=None):
        arbiter = ProofArbiter(str(stack_server.make_url("")).rstrip("/"),
                               str(chat_server.make_url("")).rstrip("/"),
                               observer=CostedObserver(),
                               drain_timeout=0.2, startup_timeout=5.0, busy_wait=5.0)

        async def no_reconcile(_specs):
            return None

        async def card():
            return snapshot(used=7000)

        arbiter.reconcile = no_reconcile
        arbiter.observer.snapshot = card
        extra = {"allow_uids": frozenset(allow_uids), "private": True} if allow_uids else {}
        port = _free_port()
        reg = Reg(stack_spec(front_port=port, **extra), spec(CHAT))
        sch = Scheduler(reg, arbiter, JobStore(tmp_path / "jobs.json"))
        server = TestClient(TestServer(make_app(reg, arbiter, scheduler=sch,
                                                identity=VramuxPeers(by_source))))
        await server.start_server()
        vramux = str(server.make_url("")).rstrip("/")
        await serve_privately(server.server, own_socket(server.port))
        fronts = Fronts(Core(own_socket(server.port)), StandIn(tmp_path / "standin"),
                        identity=PeerUids(by_source))
        await fronts.sync()
        opened[:0] = [fronts, server]
        return vramux, f"http://127.0.0.1:{port}", arbiter, fake

    def proof(vramux: str, front: str, *extra: str):
        workflow = tmp_path / "workflow.api.json"
        workflow.write_text(json.dumps(GRAPH))
        return [sys.executable, "-I", str(PROOF), "--vramux", vramux, "--front", front,
                "--stack-tag", STACK, "--chat-model", CHAT, "--workflow", str(workflow),
                "--timeout", "30", "--polls", "12", "--poll-interval", "0.02",
                "--settle", "0.5",
                "--log-cmd", f"awk -v s={{since}} -v u={{until}} '$1>=s && $1<=u' {log_file}",
                *extra]

    yield build, proof, log_file
    for thing in opened:
        await thing.close()
    for lg, level in zip(watched, levels):
        lg.removeHandler(handler)
        lg.setLevel(level)


async def run(cmd) -> tuple:
    env = {k: v for k, v in os.environ.items() if not k.startswith("STANDIN_PROOF_")}
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, env=env)
    out, _ = await asyncio.wait_for(proc.communicate(), timeout=120)
    print(out.decode())     # shown with the failure, or by `pytest -rP`
    return proc.returncode, out.decode()


async def test_the_proof_passes_on_a_shared_stack(programs):
    build, proof, log_file = programs
    vramux, front, arbiter, fake = await build()
    code, out = await run(proof(vramux, front))
    assert code == 0 and out.strip().splitlines()[-1] == "PROOF PASSED", out
    assert " FAIL " not in out, out
    # What it counted, said again from the other side: the card went to the
    # stack once and came back once, and vramux's lines and the front's are
    # both in the log it read.
    assert arbiter.events.count(f"start:{STACK}") == 1 == arbiter.events.count(f"stop:{STACK}")
    log = log_file.read_text()
    assert f"vramux.residency :: swapping model: {CHAT} -> {STACK}" in log
    assert f"workflow_front.standin :: {STACK}: snapshot taken" in log
    assert len(fake.prompts) == 1 and len(fake.uploads) == 1


async def test_the_proof_passes_on_a_private_stack_and_a_stranger_is_refused_every_route(
        programs, tmp_path):
    build, proof, _log_file = programs
    vramux, front, arbiter, fake = await build(allow_uids={TENANT})
    # In place of sudo: each child calls from its user's address.
    wrapper = tmp_path / "as-user.sh"
    wrapper.write_text('u="$1"; shift\ncase "$u" in\n' + "".join(
        f'  {name}) a={addr} ;;\n' for name, (addr, _uid) in FROM.items())
        + 'esac\nexec env STANDIN_PROOF_SOURCE="$a" "$@"\n')
    code, out = await run(proof(
        vramux, front, "--as", "tenant", "--as-other", "stranger",
        "--sudo-cmd", f"sh {wrapper} {{user}}"))
    assert code == 0 and out.strip().splitlines()[-1] == "PROOF PASSED", out
    assert " FAIL " not in out, out
    assert f"phase 4: stranger is refused {STACK}" in out
    refused = [ln for ln in out.splitlines() if ln.strip().startswith("PASS") and "refused" in ln]
    assert len(refused) >= 18, out
    assert len(fake.prompts) == 1, "the tenant's render, and nothing of the stranger's"
    assert arbiter.events.count(f"start:{STACK}") == 1

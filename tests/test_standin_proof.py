"""tools/standin_proof.py: the proof's own bookkeeping, without a stack."""

from __future__ import annotations

import importlib.util
import pathlib
import time
from types import SimpleNamespace

_PATH = pathlib.Path(__file__).resolve().parent.parent / "tools" / "standin_proof.py"


def _proof():
    spec = importlib.util.spec_from_file_location("standin_proof", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_phase2_waits_for_the_phase1_log_window_to_close(monkeypatch):
    # Phase 1's log window runs a second past its last poll. A prompt
    # submitted inside that second lands its swap in phase 1's window, and
    # the proof reports the stack moving while it was only polled.
    proof = _proof()
    calls = []

    def http(method, url, body=None, **kw):
        calls.append(time.time())
        return None, b"down"

    monkeypatch.setattr(proof, "http", http)
    args = SimpleNamespace(front="http://f", vramux="http://v", workflow_json={"1": {}},
                           checkpoint=None, chat_model="m", timeout=1.0)
    out = {"p1_end": time.time() + 0.3}
    proof.phase2(args, proof.Checks(), out)
    assert calls, "phase 2 made no request"
    assert out["p2_start"] >= out["p1_end"]
    assert min(calls) >= out["p1_end"]

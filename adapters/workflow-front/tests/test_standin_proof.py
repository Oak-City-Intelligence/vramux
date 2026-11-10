"""tools/standin_proof.py: the proof's own bookkeeping, without a stack."""

from __future__ import annotations

import importlib.util
import json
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


TAG = "imagestack:1"


def _probe_args():
    return SimpleNamespace(stack_tag=TAG, vramux="http://v", front="http://f", job_id=None)


def _vramux_answers(stranger_jobs_answer):
    """A vramux that answers a name it does not know like the live one does,
    and the private tag with `stranger_jobs_answer` on POST /gpu/jobs."""
    def http(method, url, body=None, **kw):
        if url.startswith("http://f"):
            return None, b"<urlopen error [Errno 111] Connection refused>"
        named = (body or {}).get("model") or (body or {}).get("tag") \
            if isinstance(body, dict) else None
        if url.startswith("http://v/m/"):
            named = url.split("/")[4]
        path = url[len("http://v"):]
        if method == "GET" and not path.startswith("/m/"):
            return 200, b'{"models": []}'
        if named == TAG and path == "/gpu/jobs":
            return stranger_jobs_answer
        if path == "/gpu/jobs":
            return 400, f'{{"error": "model \'{named}\' not found"}}'.encode()
        if path == "/gpu/jobs/window":
            return 400, f'{{"error": "model \'{named}\' is not a model that takes jobs"}}'.encode()
        return 404, f'{{"error": "model \'{named}\' not found"}}'.encode()
    return http


def _failures(proof, capsys):
    return [ln for ln in capsys.readouterr().out.splitlines() if ln.strip().startswith("FAIL")]


def test_phase4_counts_a_rejected_connection_and_a_missing_tag_answer_as_refused(
        monkeypatch, capsys):
    # A host firewall turns the stranger away from the front before vramux
    # sees them, and vramux answers the private tag byte for byte as it
    # answers a tag that does not exist: a 400 on the job routes. Both refuse.
    proof = _proof()
    same = (400, f'{{"error": "model \'{TAG}\' not found"}}'.encode())
    monkeypatch.setattr(proof, "http", _vramux_answers(same))
    c = proof.Checks()
    proof.probe_refusals(_probe_args(), c)
    assert _failures(proof, capsys) == []
    assert c.failed == 0 and c.passed > 0


def test_phase4_fails_a_private_tag_answered_unlike_a_missing_one(monkeypatch, capsys):
    # A 404 used to pass on its own; a 404 where a missing tag gets a 400
    # tells the stranger the tag exists.
    proof = _proof()
    differs = (404, f'{{"error": "model \'{TAG}\' not found"}}'.encode())
    monkeypatch.setattr(proof, "http", _vramux_answers(differs))
    c = proof.Checks()
    proof.probe_refusals(_probe_args(), c)
    fails = _failures(proof, capsys)
    assert c.failed == 1
    assert "/gpu/jobs submit" in fails[0] and "differs from missing" in fails[0]


def _phase1(proof, monkeypatch, snapshot_age):
    def request(method, url, body=None, **kw):
        if url.endswith("/system_stats"):
            own = {"stack": "stopped", "snapshot_age_s": snapshot_age}
            return 200, json.dumps({"system": {}, "devices": [], "vramux": own}).encode(), {}
        if url.endswith(("/object_info", "/models")):
            return 503, b'{"error": "stopped"}', {"Retry-After": "5"}
        return 200, b"{}", {}

    monkeypatch.setattr(proof, "request", request)
    monkeypatch.setattr(proof, "chat", lambda args, text: (200, 0.1, b"{}"))
    monkeypatch.setattr(proof, "gpu_residents", lambda v: ["m"])
    args = SimpleNamespace(front="http://f", vramux="http://v", chat_model="m",
                           stack_tag=TAG, polls=6, poll_interval=0.0)
    c = proof.Checks()
    proof.phase1(args, c, {})
    return c


def test_phase1_takes_a_503_from_a_stack_with_no_snapshot_yet(monkeypatch, capsys):
    # A stack that has never run has nothing for the front to answer
    # /object_info or /models from: a 503 with Retry-After, not a fault.
    proof = _proof()
    c = _phase1(proof, monkeypatch, None)
    out = capsys.readouterr().out
    assert c.failed == 0, out
    assert "no snapshot yet" in out


def test_phase1_still_fails_a_503_when_there_is_a_snapshot(monkeypatch, capsys):
    proof = _proof()
    c = _phase1(proof, monkeypatch, 12)
    out = capsys.readouterr().out
    assert c.failed == 1, out
    assert "polls of the front answered 200" in out

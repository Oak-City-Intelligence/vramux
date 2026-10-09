"""A fake vramux, front and log for `standin_proof.py --selftest`.

Stdlib only, loopback, random ports. Mimics just enough of the stand-in for
the proof's control flow and assertions to be exercised end to end: a chat
model that loads on request and parks behind a render, a front that answers
while the stack is stopped and turns POST /prompt into one flip (swap in,
snapshot, replay uploads, render, evict, flip back) with the log lines vramux
writes, and an allow list keyed on a header in place of the socket's uid.

Scenarios: a shared stack; a private one run as its tenant with an intruder
answered as if the tag did not exist; a private one that has never run (no
snapshot yet) with the intruder's connections to the front rejected, as a
host firewall does; and broken fakes the proof must fail (a double flip, a
private tag listed to the intruder, an intruder answer that differs from the
answer for a missing tag, a 503 from a front that has a snapshot).
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHAT, STACK = "chat:small", "imagestack:1"


class Fake:
    def __init__(self, log_path: str, private=None, double_flip=False, leak=False,
                 leak_answer=False, cold=None, firewall=()):
        self.log_path = log_path
        self.private = set(private) if private else None
        self.double_flip, self.leak, self.leak_answer = double_flip, leak, leak_answer
        # cold: "fresh" = never ran, no snapshot, 503 until the first render;
        # "lying" = has a snapshot and answers 503 all the same.
        self.cold = cold
        self.snap = None if cold == "fresh" else time.time()
        self.firewall = set(firewall)
        self.residents: list = []
        self.lock = threading.Lock()
        self.uploads: list = []
        self.history: dict = {}
        self.jobs: list = []
        from standin_proof import tiny_png
        self.png = tiny_png(8, 8)

    def log(self, msg: str) -> None:
        with self.lock, open(self.log_path, "a") as fh:
            fh.write(f"{time.time():.3f} INFO vramux: {msg}\n")

    def allowed(self, user: str) -> bool:
        return self.private is None or user in self.private

    def visible(self, user: str, tag: str) -> bool:
        return tag != STACK or self.allowed(user) or self.leak

    def known(self, user: str, tag: str) -> bool:
        return tag == CHAT or (tag == STACK and self.allowed(user))

    def render(self, pid: str) -> None:
        for flip in range(2 if self.double_flip else 1):
            time.sleep(1.0)
            if CHAT in self.residents:
                self.log(f"swapping model: {CHAT} -> {STACK}")
            self.residents = [STACK]
            self.log(f"{STACK}: snapshot taken (5 route(s))")
            self.snap = time.time()
            if flip == 0:
                for name in self.uploads:
                    self.log(f"{STACK}: upload {name} replayed")
                self.uploads = []
            self.log("handover llm->render 1.0s (evict 0.2s, load 0.8s), 1 workflow(s) pending")
            time.sleep(1.0)
            if flip == 0:
                self.history[pid] = {
                    "prompt": [0, pid, {}, {}, ["7"]],
                    "outputs": {"7": {"images": [{"filename": "standin_proof_00001_.png",
                                                  "subfolder": "", "type": "output"}]}},
                    "status": {"status_str": "success", "completed": True, "messages": []},
                    "meta": {}}
            self.log(f"evicting {STACK}")
            self.residents = []
            self.log(f"render over on {STACK} (drained); 1 request(s) were parked")
            self.log("handover render->llm 0.5s (evict 0.0s, load 0.5s), 0 workflow(s) pending")


def _handler(fake: Fake, role: str):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, status, body, ctype="application/json", headers=None):
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def body(self) -> bytes:
            return self.rfile.read(int(self.headers.get("Content-Length") or 0))

        def do_GET(self):
            self.route("GET")

        def do_POST(self):
            self.route("POST")

        def route(self, method):
            user = self.headers.get("X-Fake-User", "operator")
            raw = self.body() if method == "POST" else b""
            path = self.path.split("?")[0]
            if role == "front":
                return self.front(user, method, path, raw)
            return self.vramux(user, method, path, raw)

        def refuse(self):
            self.send(404, {"error": f"model '{STACK}' not found"})

        def missing(self, path, named):
            """What anybody gets for a tag that does not exist."""
            if fake.leak_answer and named == STACK and path == "/gpu/jobs":
                return self.send(404, {"error": f"model '{named}' not found"})
            if fake.leak and named == STACK and path == "/gpu/evict":
                return self.send(404, {"error": "not resident"})
            if path == "/gpu/jobs":
                return self.send(400, {"error": f"model '{named}' not found"})
            if path == "/gpu/jobs/window":
                return self.send(400, {"error": f"model '{named}' is not a model that takes jobs"})
            return self.send(404, {"error": f"model '{named}' not found"})

        def front(self, user, method, path, raw):
            if not fake.allowed(user):
                return self.refuse()
            path = path[4:] if path.startswith("/api/") else path
            if method == "POST" and path == "/upload/image":
                name = re.search(rb'filename="([^"]+)"', raw).group(1).decode()
                fake.uploads.append(name)
                return self.send(200, {"name": name, "subfolder": "", "type": "input"})
            if method == "POST" and path == "/prompt":
                pid = str(uuid.uuid4())
                fake.jobs.append({"id": uuid.uuid4().hex[:12], "model": STACK})
                threading.Thread(target=fake.render, args=(pid,), daemon=True).start()
                return self.send(200, {"prompt_id": pid, "number": 1, "node_errors": {}})
            if path == "/object_info/CheckpointLoaderSimple":
                return self.send(200, {"CheckpointLoaderSimple": {"input": {"required": {
                    "ckpt_name": [["tiny.safetensors"]]}}}})
            if path.startswith("/history/"):
                pid = path[len("/history/"):]
                return self.send(200, {pid: fake.history[pid]} if pid in fake.history else {})
            if path == "/view":
                return self.send(200, fake.png, "image/png")
            stopped = STACK not in fake.residents
            if path == "/system_stats":
                own = {"stack": "stopped", "snapshot_age_s":
                       round(time.time() - fake.snap) if fake.snap else None}
                return self.send(200, {"system": {}, "devices": []}
                                 | ({"vramux": own} if stopped else {}))
            if path in ("/object_info", "/models") and stopped and fake.cold \
                    and (fake.snap is None or fake.cold == "lying"):
                return self.send(503, {"error": "stopped", "retry_after_s": 5},
                                 headers={"Retry-After": "5"})
            if path in ("/queue", "/object_info", "/models", "/history"):
                return self.send(200, {})
            return self.send(503, {"error": "stack stopped"})

        def vramux(self, user, method, path, raw):
            body = json.loads(raw) if raw.startswith(b"{") else {}
            named = body.get("model") or body.get("tag")
            if path == "/gpu/state":
                return self.send(200, {"residents": [t for t in fake.residents
                                                     if fake.visible(user, t)]})
            if path in ("/api/tags", "/v1/models", "/api/ps"):
                return self.send(200, {"models": [{"name": t} for t in (CHAT, STACK)
                                                  if fake.visible(user, t)]})
            if path.startswith("/m/"):
                tag = path.split("/")[2]
                return self.send(200, {}) if fake.known(user, tag) else self.missing(path, tag)
            if path == "/gpu/jobs" and method == "GET":
                return self.send(200, {"jobs": [j for j in fake.jobs
                                                if fake.visible(user, j["model"])]})
            if path.startswith("/gpu/jobs/") and method == "GET":
                jid = path[len("/gpu/jobs/"):]
                job = next((j for j in fake.jobs if j["id"] == jid
                            and fake.known(user, j["model"])), None)
                return self.send(200, job) if job else \
                    self.send(404, {"error": f"job '{jid}' not found"})
            if named is not None and not fake.known(user, named):
                return self.missing(path, named)
            if path.startswith("/gpu/jobs"):
                return self.send(202, {})
            if named == STACK:
                return self.send(409, {})
            if path in ("/api/chat", "/api/generate"):
                while STACK in fake.residents:  # parked behind the render
                    time.sleep(0.1)
                if CHAT not in fake.residents:
                    fake.residents = [CHAT]
                return self.send(200, {"model": CHAT, "message": {"content": "ok"}, "done": True})
            return self.send(404, {"error": "not found"})
    return H


def serve(fake: Fake, role: str) -> str:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _handler(fake, role))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}"


def firewalled(tmp: str, users, keep: list) -> str:
    """A sudo stand-in that points the listed users' --front at a port that
    rejects every connection (bound, never listening), as a host firewall's
    reject rule does for them; anybody else reaches the real front."""
    closed = socket.socket()
    closed.bind(("127.0.0.1", 0))
    keep.append(closed)
    wrapper = os.path.join(tmp, "as-user.sh")
    with open(wrapper, "w") as fh:
        fh.write('u="$1"; shift\nexport STANDIN_PROOF_FAKE_USER="$u"\n'
                 f'case " {' '.join(users)} " in *" $u "*) exec "$@" --front '
                 f'http://127.0.0.1:{closed.getsockname()[1]} ;; esac\nexec "$@"\n')
    return f"sh {wrapper} {{user}}"


def run_case(script: str, name: str, expect_pass: bool, fake_kw: dict, extra: list) -> bool:
    tmp = tempfile.mkdtemp(prefix="standin-fake-")
    log = os.path.join(tmp, "vramux.log")
    open(log, "w").close()
    fake = Fake(log, **fake_kw)
    vramux, front = serve(fake, "vramux"), serve(fake, "front")
    keep: list = []
    sudo = firewalled(tmp, fake.firewall, keep) if fake.firewall \
        else "env STANDIN_PROOF_FAKE_USER={user}"
    cmd = [sys.executable, "-I", script, "--vramux", vramux, "--front", front,
           "--stack-tag", STACK, "--chat-model", CHAT, "--timeout", "30",
           "--polls", "6", "--poll-interval", "0.05", "--settle", "2.5",
           "--sudo-cmd", sudo,
           "--log-cmd", f"awk -v s={{since}} -v u={{until}} '$1>=s && $1<=u' {log}"] + extra
    print(f"\n######## selftest case: {name} (expect {'PASS' if expect_pass else 'FAIL'})",
          flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    for sock in keep:
        sock.close()
    lines = proc.stdout.strip().splitlines()
    for line in lines:
        if "FAIL" in line or line.startswith("==") or "PROOF" in line or "events:" in line \
                or "connection refused:" in line \
                or "no snapshot yet" in line:
            print("   | " + line)
    last = lines[-1] if lines else proc.stderr.strip()[-300:]
    ok = (proc.returncode == 0 and last == "PROOF PASSED") if expect_pass else \
         (proc.returncode != 0 and last.startswith("PROOF FAILED:"))
    print(f"   -> {'as expected' if ok else 'UNEXPECTED'}: exit {proc.returncode}, last line {last!r}")
    if not ok and proc.stderr:
        print(proc.stderr[-2000:])
    return ok


def selftest(script: str) -> int:
    cases = [
        ("shared stack", True, {}, []),
        ("private stack as tenant, intruder answered as for a missing tag", True,
         {"private": ["tenant"]}, ["--as", "tenant", "--as-other", "intruder"]),
        ("private stack never run, intruder firewalled off the front", True,
         {"private": ["tenant"], "cold": "fresh", "firewall": ["intruder"]},
         ["--as", "tenant", "--as-other", "intruder"]),
        ("broken: the stack flips twice", False, {"double_flip": True}, []),
        ("broken: private tag leaked to the intruder", False,
         {"private": ["tenant"], "leak": True}, ["--as", "tenant", "--as-other", "intruder"]),
        ("broken: the intruder's answer differs from a missing tag's", False,
         {"private": ["tenant"], "leak_answer": True},
         ["--as", "tenant", "--as-other", "intruder"]),
        ("broken: 503 from a front that has a snapshot", False, {"cold": "lying"}, []),
    ]
    results = [run_case(script, *case) for case in cases]
    good = sum(results)
    print(f"\nSELFTEST {'PASSED' if good == len(results) else 'FAILED'}: "
          f"{good}/{len(results)} cases as expected")
    return 0 if good == len(results) else 1

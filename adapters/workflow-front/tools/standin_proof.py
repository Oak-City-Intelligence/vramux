#!/usr/bin/env python3
"""End-to-end proof of the workflow-server front (`front_port`).

Stands in for an agent driving an image stack through its front, with no LLM
of its own beyond a small chat model it calls between steps
(specs/workflow-server-stand-in.md, "Proof"):

  1. stack stopped: polls the front's read routes ~30 times; the chat model
     stays resident, the stack does not start, the log shows no swap
  2. uploads a tiny PNG, submits a small workflow with POST /prompt, calls
     the chat model, polls /history/{id} every second (calling the chat model
     meanwhile), then fetches the first output with /view
  3. reads the log of vramux and the front for the run: exactly one swap to
     the stack and one back
  4. (--as-other USER) as another local user, every route that names the
     entry is refused or leaves it out. Refused means the connection is
     turned away, a 403, or (on vramux's routes) exactly the answer the same
     request gets for a name that does not exist

A stack that has never run has no snapshot: until it first does, its front
answers the snapshot's routes with a 503 and Retry-After, and phase 1 counts
those as answered when /system_stats says so.

`--as USER` runs phases 1-2 as that user (the entry's tenant) through
`sudo -n -u USER`; the log is still read by the caller. Stdlib only.

vramux and the front are two units, and the proof reads both logs: the swaps
are vramux's lines, the snapshot and the replayed upload the front's.

    python3 tools/standin_proof.py --front http://127.0.0.1:8188 --stack-tag imagestack:1
    python3 tools/standin_proof.py --selftest      # against a local fake, no GPU

Exit status 0 and a last line "PROOF PASSED", or nonzero and
"PROOF FAILED: n checks".
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib

DEFAULT_LOG_CMD = ("journalctl --user -u vramux -u vramux-front --since @{since} "
                   "--until @{until} --no-pager -o cat")
DEFAULT_SUDO = "sudo -n -u {user}"
RESULT_TAG = "STANDIN-RESULT "
READ_ROUTES = ("/system_stats", "/queue", "/object_info", "/models", "/history", "/api/queue")
IMAGE_MAGIC = (b"\x89PNG", b"\xff\xd8\xff", b"RIFF", b"GIF8")

# Self-test only: the fake servers read the caller's "uid" from this header,
# since a fake cannot read the kernel's socket table for a sudo'd caller.
_FAKE_USER = os.environ.get("STANDIN_PROOF_FAKE_USER")

# Tests only: the loopback address every request is sent from. vramux and
# the front tell callers apart by who owns the connecting socket, read from
# the kernel's table; a test that stands in for that table can then say who
# owns a socket by where it comes from, and run the proof as two users with
# no sudo and no second account.
_SOURCE = os.environ.get("STANDIN_PROOF_SOURCE")
if _SOURCE:
    from http.client import HTTPConnection as _HTTPConnection

    class _From(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(
                lambda host, **kw: _HTTPConnection(host, source_address=(_SOURCE, 0), **kw),
                req)

    urllib.request.install_opener(urllib.request.build_opener(_From))


# ---- reporting ----------------------------------------------------------------

class Checks:
    def __init__(self) -> None:
        self.failed = 0
        self.passed = 0

    def check(self, ok: bool, what: str, detail: str = "") -> bool:
        if ok:
            self.passed += 1
        else:
            self.failed += 1
        print(f"  {'PASS' if ok else 'FAIL'}  {what}" + (f"  ({detail})" if detail else ""),
              flush=True)
        return ok


def phase(title: str) -> None:
    print(f"\n== {title}", flush=True)


# ---- http -----------------------------------------------------------------------

def request(method: str, url: str, body=None, *, timeout: float = 30.0,
            ctype: str = "application/json"):
    """(status, bytes, headers), or (None, error text, {}) on a connection failure."""
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", ctype)
    if _FAKE_USER:
        req.add_header("X-Fake-User", _FAKE_USER)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers or {})
    except Exception as exc:  # refused, reset, timed out
        return None, str(exc).encode(), {}


def http(method: str, url: str, body=None, *, timeout: float = 30.0,
         ctype: str = "application/json"):
    """(status, bytes) or (None, error text) on a connection failure."""
    status, raw, _headers = request(method, url, body, timeout=timeout, ctype=ctype)
    return status, raw


def conn_refused(status, raw: bytes) -> bool:
    """The connection itself was turned away (a firewall's reject, a reset):
    the strongest refusal there is. A timeout is not one."""
    if status is not None:
        return False
    text = raw.decode(errors="replace").lower()
    return any(s in text for s in ("connection refused", "connection reset",
                                   "errno 111", "errno 104"))


def jbody(raw: bytes):
    try:
        return json.loads(raw)
    except Exception:
        return None


def gpu_residents(vramux: str):
    status, raw = http("GET", f"{vramux}/gpu/state", timeout=15)
    payload = jbody(raw) if status == 200 else None
    if not isinstance(payload, dict):
        return None
    return list(payload.get("residents") or [])


def chat(args, text: str):
    body = {"model": args.chat_model, "stream": False, "think": False,
            "options": {"num_predict": 16},
            "messages": [{"role": "user", "content": text}]}
    t0 = time.monotonic()
    status, raw = http("POST", f"{args.vramux}/api/chat", body, timeout=args.timeout)
    return status, time.monotonic() - t0, raw


# ---- inputs ---------------------------------------------------------------------

def tiny_png(w: int = 16, h: int = 16) -> bytes:
    rows = b"".join(b"\x00" + b"".join(bytes((x * 16 % 256, y * 16 % 256, 128))
                                       for x in range(w)) for y in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def default_workflow(checkpoint: str, seed: int) -> dict:
    """A tiny API-format txt2img graph: 512 px, 4 steps."""
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
        "2": {"class_type": "CLIPTextEncode",
              "inputs": {"text": "a red cube on a table, studio light", "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage",
              "inputs": {"width": 512, "height": 512, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0],
            "latent_image": ["4", 0], "seed": seed, "steps": 4, "cfg": 2.0,
            "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage",
              "inputs": {"images": ["6", 0], "filename_prefix": "standin_proof"}},
    }


def zimage_workflow(unet: str, clip: str, vae: str, seed: int) -> dict:
    """The same tiny graph on Z-Image Turbo: 512 px, 8 steps, cfg 1."""
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "8": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip, "type": "lumina2"}},
        "9": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "10": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}},
        "2": {"class_type": "CLIPTextEncode",
              "inputs": {"text": "a red cube on a table, studio light", "clip": ["8", 0]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["8", 0]}},
        "4": {"class_type": "EmptySD3LatentImage",
              "inputs": {"width": 512, "height": 512, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {
            "model": ["10", 0], "positive": ["2", 0], "negative": ["3", 0],
            "latent_image": ["4", 0], "seed": seed, "steps": 8, "cfg": 1.0,
            "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1.0}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["9", 0]}},
        "7": {"class_type": "SaveImage",
              "inputs": {"images": ["6", 0], "filename_prefix": "standin_proof"}},
    }


def node_choices(front: str, node: str, field: str) -> list:
    """The values a loader node offers (answered from the front's snapshot)."""
    status, raw = http("GET", f"{front}/object_info/{node}", timeout=30)
    info = jbody(raw) if status == 200 else None
    try:
        names = info[node]["input"]["required"][field][0]
        return [n for n in names if isinstance(n, str)]
    except Exception:
        return []


def pick_checkpoint(front: str):
    """The first checkpoint the front lists (answered from its snapshot)."""
    names = node_choices(front, "CheckpointLoaderSimple", "ckpt_name")
    return names[0] if names else None


def pick_zimage(front: str):
    """(unet, clip, vae) for Z-Image Turbo when the front lists all three, else None.

    Preferred over a checkpoint: a checkpoints folder can hold files that are not
    txt2img checkpoints at all (a tagger, an upscaler), and the first of them
    fails at load; Z-Image Turbo's three files are unambiguous."""
    def first(names: list, pattern: str):
        return next((n for n in names if re.search(pattern, n, re.I)), None)
    unet = first(node_choices(front, "UNETLoader", "unet_name"), r"(^|/)z_image_turbo[^/]*\.safetensors$")
    clip = first(node_choices(front, "CLIPLoader", "clip_name"), r"(^|/)qwen_3_4b[^/]*\.safetensors$")
    vae = first(node_choices(front, "VAELoader", "vae_name"), r"(^|/)ae\.safetensors$")
    return (unet, clip, vae) if unet and clip and vae else None


def multipart(field: str, filename: str, data: bytes, extra: dict):
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in extra.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n'
                     f"{v}\r\n".encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; '
                 f'filename="{filename}"\r\nContent-Type: image/png\r\n\r\n'.encode()
                 + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


# ---- phases 1 and 2 (run as the tenant under --as) --------------------------------

def _header(headers: dict, name: str):
    for k, v in (headers or {}).items():
        if k.lower() == name.lower():
            return v
    return None


def no_snapshot_yet(front: str) -> bool:
    """The stopped stack has never been seen running: the front's
    /system_stats carries vramux's own key with no snapshot age. Until the
    stack first runs, the routes a snapshot would answer are a 503."""
    status, raw = http("GET", f"{front}/system_stats", timeout=30)
    stats = jbody(raw) if status == 200 else None
    own = stats.get("vramux") if isinstance(stats, dict) else None
    return isinstance(own, dict) and own.get("snapshot_age_s") is None


def phase1(args, c: Checks, out: dict) -> None:
    phase(f"phase 1: {args.stack_tag} stopped, the front polled")
    status, secs, raw = chat(args, "Say ok.")
    c.check(status == 200, f"chat model {args.chat_model} answers", f"{status}, {secs:.1f}s")
    out["p1_start"] = time.time()  # after the chat model's own load, if it needed one
    res = gpu_residents(args.vramux)
    c.check(res is not None, "GET /gpu/state answers")
    res = res or []
    c.check(args.chat_model in res, "chat model resident before polling", f"residents {res}")
    c.check(args.stack_tag not in res, "stack not resident before polling", f"residents {res}")
    bad, cold, total = [], [], 0
    for i in range(args.polls):
        route = READ_ROUTES[i % len(READ_ROUTES)]
        status, raw, headers = request("GET", f"{args.front}{route}", timeout=30)
        total += 1
        if status == 503 and _header(headers, "Retry-After") is not None \
                and no_snapshot_yet(args.front):
            cold.append(route)
        elif status != 200:
            bad.append(f"{route}={status if status is not None else raw.decode()[:60]}")
        time.sleep(args.poll_interval)
    note = "; ".join(bad[:6])
    if cold and not bad:
        note = f"no snapshot yet: {len(cold)} answered 503 ({', '.join(sorted(set(cold)))})"
    c.check(not bad, f"{total} polls of the front answered 200", note)
    res = gpu_residents(args.vramux) or []
    c.check(args.chat_model in res, "chat model still resident after polling", f"residents {res}")
    c.check(args.stack_tag not in res, "stack still not resident after polling",
            f"residents {res}")
    out["p1_end"] = time.time() + 1


def phase2(args, c: Checks, out: dict) -> None:
    phase("phase 2: upload, prompt, think, poll, view")
    # Phase 1's log window runs past its last poll; a swap this phase causes
    # must not land inside it.
    wait = out.get("p1_end", 0) - time.time()
    if wait > 0:
        time.sleep(wait)
    out["p2_start"] = time.time()
    name = f"standin-proof-{uuid.uuid4().hex[:8]}.png"
    body, ctype = multipart("image", name, tiny_png(), {"overwrite": "true", "type": "input"})
    status, raw = http("POST", f"{args.front}/upload/image", body, ctype=ctype, timeout=60)
    up = jbody(raw) if status == 200 else None
    c.check(isinstance(up, dict) and up.get("name"), "POST /upload/image held",
            f"{status} {raw[:120]!r}")
    out["upload"] = (up or {}).get("name") or name

    if args.workflow_json is not None:
        graph = args.workflow_json
    else:
        seed = int(time.time()) % 100000
        zimage = None if args.checkpoint else pick_zimage(args.front)
        if zimage:
            c.check(True, "a model to render with", "Z-Image Turbo: " + ", ".join(zimage))
            graph = zimage_workflow(*zimage, seed=seed)
        else:
            ckpt = args.checkpoint or pick_checkpoint(args.front)
            if not c.check(bool(ckpt), "a model to render with",
                           "pass --checkpoint or --workflow"):
                return
            graph = default_workflow(ckpt, seed=seed)
    client_id = uuid.uuid4().hex
    status, raw = http("POST", f"{args.front}/prompt",
                       {"prompt": graph, "client_id": client_id}, timeout=60)
    sub = jbody(raw) if status == 200 else None
    pid = (sub or {}).get("prompt_id")
    if not c.check(bool(pid), "POST /prompt answered with a prompt_id", f"{status} {raw[:200]!r}"):
        return
    out["prompt_id"] = pid
    c.check(not (sub or {}).get("node_errors"), "no node_errors", str((sub or {}).get("node_errors")))

    status, secs, _ = chat(args, "In five words: why poll before you render?")
    c.check(status == 200, "chat between steps answered", f"{status}, {secs:.1f}s")

    side: list = []

    def think(i: int) -> None:
        st, s, _ = chat(args, f"Reply with the number {i}.")
        side.append((i, st, s))

    threads, entry, deadline, polls = [], None, time.monotonic() + args.timeout, 0
    while time.monotonic() < deadline:
        status, raw = http("GET", f"{args.front}/history/{pid}", timeout=30)
        polls += 1
        hist = jbody(raw) if status == 200 else None
        if isinstance(hist, dict) and pid in hist:
            st = (hist[pid].get("status") or {})
            if st.get("completed") or st.get("status_str") in ("success", "error"):
                entry = hist[pid]
                break
        if polls in (3, 8):
            t = threading.Thread(target=think, args=(polls,), daemon=True)
            t.start()
            threads.append(t)
        time.sleep(1.0)
    st = (entry or {}).get("status") or {}
    c.check(entry is not None, f"/history/{pid} finished within {args.timeout:.0f}s",
            f"{polls} polls")
    c.check(st.get("status_str") == "success", "render succeeded",
            json.dumps(st.get("messages"))[:300] if st else "no status")
    for t in threads:
        t.join(args.timeout)
    for i, st_, s in side:
        c.check(st_ == 200, f"chat while waiting (#{i}) answered", f"{st_}, {s:.1f}s")
    if len(side) < len(threads):
        c.check(False, "every chat while waiting returned", f"{len(side)}/{len(threads)}")

    first = None
    for node in ((entry or {}).get("outputs") or {}).values():
        for img in node.get("images") or []:
            first = first or img
    if not c.check(first is not None, "history lists an output image"):
        return
    q = urllib.parse.urlencode({"filename": first["filename"],
                                "subfolder": first.get("subfolder", ""),
                                "type": first.get("type", "output")})
    status, raw = http("GET", f"{args.front}/view?{q}", timeout=60)
    c.check(status == 200 and len(raw) > 0 and raw.startswith(IMAGE_MAGIC),
            f"/view {first['filename']} is a non-empty image", f"{status}, {len(raw)} bytes")
    status, raw = http("GET", f"{args.vramux}/gpu/jobs", timeout=15)
    jobs = (jbody(raw) or {}).get("jobs") if status == 200 else None
    mine = [j for j in jobs or [] if j.get("model") == args.stack_tag]
    if mine:
        out["job_id"] = mine[-1].get("id")


# ---- phase 3: the log -------------------------------------------------------------

def read_log(args, since: float, until=None) -> str:
    cmd = args.log_cmd.format(since=int(since), ts=int(since),
                              until=int(until if until is not None else time.time() + 2))
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"log command failed ({proc.returncode}): {proc.stderr.strip()[:200]}")
    return proc.stdout


def _tag(tag: str) -> str:
    return re.escape(tag) + r"(?=[\s;,)(]|$)"


def count_events(text: str, stack: str) -> dict:
    t = _tag(stack)
    n = lambda pat: len(re.findall(pat, text, re.M))  # noqa: E731
    return {
        "swap_to": n(rf"swapping model: \S+ -> {t}"),
        "swap_from": n(rf"swapping model: {t} -> \S+"),
        "evicted": n(rf"evicting {t}"),
        "snapshot": n(rf"{re.escape(stack)}: snapshot taken"),
        "to_render": n(r"handover llm->render"),
        "to_llm": n(r"handover render->llm"),
        "render_over": n(rf"render over on {t}"),
        "flip_failed": n(rf"could not flip to render for {t}"),
    }


def check_log_phase1(args, c: Checks, out: dict) -> None:
    try:
        text = read_log(args, out["p1_start"], out["p1_end"])
    except Exception as exc:
        c.check(False, "log readable for phase 1", str(exc))
        return
    swaps = re.findall(r"swapping model: .*", text)
    c.check(not swaps, "no swap logged while the stopped stack was polled", "; ".join(swaps[:3]))
    started = count_events(text, args.stack_tag)["snapshot"]
    c.check(started == 0, "the stack did not start while polled", f"{started} snapshot(s)")


def phase3(args, c: Checks, out: dict) -> None:
    phase("phase 3: handovers in the log")
    if "p2_start" not in out or "prompt_id" not in out:
        c.check(False, "phase 2 got as far as a render to count")
        return
    deadline, ev, text = time.monotonic() + args.timeout, None, ""
    while time.monotonic() < deadline:
        try:
            text = read_log(args, out["p2_start"] - 1)
        except Exception as exc:
            c.check(False, "log readable for phase 3", str(exc))
            return
        ev = count_events(text, args.stack_tag)
        if ev["render_over"] >= 1 and ev["evicted"] + ev["swap_from"] >= 1:
            break
        time.sleep(2)
    time.sleep(args.settle)
    text = read_log(args, out["p2_start"] - 1)
    ev = count_events(text, args.stack_tag)
    print(f"  events: {json.dumps(ev)}", flush=True)
    s = args.stack_tag
    starts = max(ev["swap_to"], ev["snapshot"], ev["to_render"])
    c.check(ev["swap_to"] == 1, f"exactly one 'swapping model: X -> {s}'", f"{ev['swap_to']}")
    c.check(starts == 1, "the stack started exactly once",
            f"swap_to={ev['swap_to']} snapshot={ev['snapshot']} to_render={ev['to_render']}")
    back = ev["evicted"] + ev["swap_from"]
    c.check(back == 1, f"exactly one swap back ('evicting {s}')",
            f"evicting={ev['evicted']} swap_from={ev['swap_from']}")
    c.check(ev["render_over"] == 1, f"exactly one 'render over on {s}'", f"{ev['render_over']}")
    c.check(ev["to_llm"] <= 1, "at most one 'handover render->llm'", f"{ev['to_llm']}")
    c.check(ev["flip_failed"] == 0, "no failed flip", f"{ev['flip_failed']}")
    up = out.get("upload")
    if up:
        rep = len(re.findall(rf"{re.escape(s)}: upload {re.escape(up)} replayed", text))
        c.check(rep == 1, f"upload {up} replayed to the stack once", f"{rep}")


# ---- phase 4: another user --------------------------------------------------------

def _swap(value, secret: str, decoy: str):
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.replace(secret.encode(), decoy.encode())
    return json.loads(json.dumps(value).replace(secret, decoy))


def probe_refusals(args, c: Checks) -> None:
    """Run as a user outside the entry's allow_uids."""
    tag, v, f = args.stack_tag, args.vramux, args.front
    missing = f"standin-proof-missing-{uuid.uuid4().hex[:8]}:1"
    wf = {"1": {"class_type": "EmptyLatentImage",
                "inputs": {"width": 64, "height": 64, "batch_size": 1}}}

    def show(status, raw):
        return f"{status} {raw[:100]!r}"

    # The front is the entry's own port: nothing to compare against, so a
    # stranger is turned away at the socket, or with a 403 or 404.
    def front(what, method, url, body=None, ctype="application/json"):
        status, raw = http(method, url, body, timeout=30, ctype=ctype)
        ok = conn_refused(status, raw) or status in (403, 404)
        c.check(ok, f"{what} refused",
                ("connection refused: " if conn_refused(status, raw) else "") + show(status, raw))

    # On vramux's own routes a stranger gets exactly what anybody gets for a
    # name that does not exist (same status, same body, the name swapped),
    # or is turned away at the socket, or gets a 403.
    def refused(what, method, url, body=None, secret=tag, decoy=missing):
        status, raw = http(method, url, body, timeout=30)
        d_status, d_raw = http(method, url.replace(secret, decoy), _swap(body, secret, decoy),
                               timeout=30)
        same = status is not None and status == d_status \
            and _swap(raw, secret, decoy) == d_raw
        if conn_refused(status, raw):
            how = "connection refused"
        elif status == 403:
            how = "403"
        elif same:
            how = "same as missing"
        else:
            how = "differs from missing"
        c.check(how != "differs from missing", f"{what} refused",
                f"{how}: {show(status, raw)}; {decoy}: {show(d_status, d_raw)}")

    for route in READ_ROUTES + ("/history/x", "/view?filename=x.png&type=output"):
        front(f"front GET {route}", "GET", f"{f}{route}")
    front("front POST /prompt", "POST", f"{f}/prompt", {"prompt": wf})
    body, ctype = multipart("image", "intruder.png", tiny_png(), {"overwrite": "true"})
    front("front POST /upload/image", "POST", f"{f}/upload/image", body, ctype=ctype)
    refused(f"GET /m/{tag}/system_stats", "GET", f"{v}/m/{tag}/system_stats")
    refused(f"POST /m/{tag}/prompt", "POST", f"{v}/m/{tag}/prompt", {"prompt": wf})
    refused(f"/api/generate {{model: {tag}}} (load)", "POST", f"{v}/api/generate",
            {"model": tag})
    refused(f"/api/chat {{model: {tag}}}", "POST", f"{v}/api/chat",
            {"model": tag, "messages": []})
    refused(f"/api/show {tag}", "POST", f"{v}/api/show", {"model": tag})
    refused(f"/gpu/evict {tag}", "POST", f"{v}/gpu/evict", {"tag": tag})
    refused(f"/gpu/jobs submit for {tag}", "POST", f"{v}/gpu/jobs", {"model": tag, "workflow": wf})
    refused(f"/gpu/jobs/window on {tag}", "POST", f"{v}/gpu/jobs/window",
            {"model": tag, "jobs": 1})
    if args.job_id:
        decoy = uuid.uuid4().hex[:len(args.job_id)] if len(args.job_id) <= 32 \
            else f"missing-{uuid.uuid4().hex}"
        refused(f"/gpu/jobs/{args.job_id} (the tenant's job)", "GET",
                f"{v}/gpu/jobs/{args.job_id}", secret=args.job_id, decoy=decoy)
    for route in ("/gpu/jobs", "/api/tags", "/v1/models", "/api/ps", "/gpu/state"):
        status, raw = http("GET", f"{v}{route}", timeout=30)
        hidden = status in (403, 404, 503) or tag.encode() not in raw
        c.check(hidden, f"GET {route} does not name {tag}", f"{status}, {len(raw)} bytes")


# ---- driving ----------------------------------------------------------------------

def readable_copy(path: str, keep: list) -> str:
    # /tmp, not $TMPDIR: the copy is for another user, and a per-user TMPDIR
    # (pam_tmpdir, a session scratch) is one they cannot enter.
    shared = "/tmp" if os.path.isdir("/tmp") else None
    fd, tmp = tempfile.mkstemp(prefix="standin-proof-", suffix=os.path.splitext(path)[1],
                               dir=shared)
    os.close(fd)
    shutil.copyfile(path, tmp)
    os.chmod(tmp, 0o644)
    keep.append(tmp)
    return tmp


def common_args(args) -> list:
    out = ["--vramux", args.vramux, "--front", args.front, "--stack-tag", args.stack_tag,
           "--chat-model", args.chat_model, "--timeout", str(args.timeout),
           "--polls", str(args.polls), "--poll-interval", str(args.poll_interval)]
    if args.checkpoint:
        out += ["--checkpoint", args.checkpoint]
    return out


def as_user(args, user: str, extra: list, c: Checks, temps: list) -> dict:
    """Re-exec this script as `user`; its checks count here. Returns its result."""
    me = readable_copy(os.path.abspath(__file__), temps)
    cmd = shlex.split(args.sudo_cmd.format(user=user)) + [sys.executable, "-I", me] \
        + common_args(args) + extra
    if args.workflow:
        cmd += ["--workflow", readable_copy(args.workflow, temps)]
    print(f"  (as {user}: {' '.join(shlex.quote(x) for x in cmd[:4])} ...)", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, cwd="/")
    result = None
    for line in proc.stdout:
        if line.startswith(RESULT_TAG):
            result = json.loads(line[len(RESULT_TAG):])
        else:
            print(line, end="", flush=True)
    proc.wait()
    if result is None:
        c.check(False, f"re-exec as {user} ran", f"exit {proc.returncode} (sudo -n allowed?)")
        return {}
    c.failed += result.get("failed", 0)
    c.passed += result.get("passed", 0)
    return result


def child_main(args) -> int:
    c, out = Checks(), {}
    try:
        if args.child == "phases":
            phase1(args, c, out)
            phase2(args, c, out)
        else:
            probe_refusals(args, c)
    except Exception as exc:
        c.check(False, "child ran to the end", repr(exc))
    out.update(failed=c.failed, passed=c.passed)
    print(RESULT_TAG + json.dumps(out), flush=True)
    return 0


def main_run(args) -> int:
    c, temps = Checks(), []
    who = args.as_user or os.environ.get("USER", "this user")
    print(f"stand-in proof: stack {args.stack_tag} at {args.front}, vramux {args.vramux}, "
          f"chat {args.chat_model}, as {who}", flush=True)
    try:
        if args.as_user:
            out = as_user(args, args.as_user, ["--child", "phases"], c, temps)
        else:
            out = {}
            try:
                phase1(args, c, out)
                phase2(args, c, out)
            except Exception as exc:
                c.check(False, "phases 1-2 ran to the end", repr(exc))
        if "p1_start" in out:
            phase("phase 1 (log): nothing moved while polled")
            check_log_phase1(args, c, out)
        try:
            phase3(args, c, out)
        except Exception as exc:
            c.check(False, "phase 3 ran to the end", repr(exc))
        if args.as_other:
            phase(f"phase 4: {args.as_other} is refused {args.stack_tag}")
            extra = ["--child", "probe"] + (["--job-id", out["job_id"]] if out.get("job_id") else [])
            as_user(args, args.as_other, extra, c, temps)
    finally:
        for t in temps:
            try:
                os.unlink(t)
            except OSError:
                pass
    print(f"\n{c.passed} passed, {c.failed} failed", flush=True)
    print("PROOF PASSED" if c.failed == 0 else f"PROOF FAILED: {c.failed} checks", flush=True)
    return 0 if c.failed == 0 else 1


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vramux", default="http://127.0.0.1:11434")
    p.add_argument("--front", help="the stack's front, e.g. http://127.0.0.1:8188")
    p.add_argument("--stack-tag", help="the vramux tag of the fronted stack")
    p.add_argument("--chat-model", default="qwen3.5:9b", help="a small chat model")
    p.add_argument("--workflow", help="an API-format workflow json (default: a built-in "
                                      "512 px txt2img on Z-Image Turbo when the front lists "
                                      "it, else on the first checkpoint)")
    p.add_argument("--checkpoint", help="render the built-in workflow on this checkpoint "
                                        "instead of Z-Image Turbo")
    p.add_argument("--log-cmd", default=DEFAULT_LOG_CMD,
                   help="prints the log of vramux and the front between {since} and "
                        "{until} (epoch seconds; {ts} = {since}). Default: %(default)s")
    p.add_argument("--timeout", type=float, default=600.0,
                   help="seconds to wait for the render, and for each chat call")
    p.add_argument("--as", dest="as_user", metavar="USER",
                   help="run phases 1-2 as USER (the entry's tenant) via sudo -n")
    p.add_argument("--as-other", metavar="USER",
                   help="phase 4: USER, outside allow_uids, must be refused every route")
    p.add_argument("--polls", type=int, default=30, help=argparse.SUPPRESS)
    p.add_argument("--poll-interval", type=float, default=0.5, help=argparse.SUPPRESS)
    p.add_argument("--settle", type=float, default=15.0, help=argparse.SUPPRESS)
    p.add_argument("--sudo-cmd", default=DEFAULT_SUDO, help=argparse.SUPPRESS)
    p.add_argument("--child", choices=("phases", "probe"), help=argparse.SUPPRESS)
    p.add_argument("--job-id", help=argparse.SUPPRESS)
    p.add_argument("--selftest", action="store_true",
                   help="run against a local fake vramux, front and log; touches nothing real")
    args = p.parse_args(argv)
    for k in ("vramux", "front"):
        if getattr(args, k):
            setattr(args, k, getattr(args, k).rstrip("/"))
    args.workflow_json = None
    if not args.selftest:
        if not args.front or not args.stack_tag:
            p.error("--front and --stack-tag are required")
        if args.workflow:
            with open(args.workflow) as fh:
                args.workflow_json = json.load(fh)
            if isinstance(args.workflow_json, dict) and "prompt" in args.workflow_json \
                    and isinstance(args.workflow_json["prompt"], dict):
                args.workflow_json = args.workflow_json["prompt"]
    return args


def main(argv=None) -> int:
    args = parse(argv)
    if args.selftest:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from standin_fake import selftest  # tools/standin_fake.py, beside this file
        return selftest(os.path.abspath(__file__))
    if args.child:
        return child_main(args)
    return main_run(args)


if __name__ == "__main__":
    sys.exit(main())

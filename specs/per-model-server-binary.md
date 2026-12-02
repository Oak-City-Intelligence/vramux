# Spec: a per-model `server_bin`

Status: BUILT 2026-10-02. `server_bin` on a llama-server entry, refused at
config load when it is not an executable file, named in the start log and in
`vramux state` when it is not the default, and part of the cost key only when
set (tests/test_server_bin.py). The text below is the proposal as written.

## The problem, from a real load

`flashnext:125b` (Qwen3.8-Flash-Next) needs a llama-server built from
[ggml-org/llama.cpp PR #27742](https://github.com/ggml-org/llama.cpp/pull/27742)
— arch `qwen4exp`, unmerged, and absent from both our shipped build and
upstream master as of 2026-08-26. Every other GGUF entry runs happily on the
older, known-good build.

vramux resolves the binary **once, globally**: `resolve_llama_server_bin()`
reads `VRAMUX_LLAMA_SERVER_BIN` or falls back to `$PATH`. There is no way for
one model to say "not that binary, this one".

So the model was made to work by pointing the whole broker at the new build via
a systemd drop-in:

```
~/.config/systemd/user/vramux.service.d/llama-next.conf
Environment=VRAMUX_LLAMA_SERVER_BIN=/opt/llama.cpp-next/build/bin/llama-server
```

**It works, and it was regression-checked** — `qwen3.5:9b-96k` and
`gemma4-coder:12b` both still serve correctly on the new binary. But look at
what that sentence had to say: an experimental build from an unmerged PR is now
serving every GGUF on the box, and the only thing standing between that and a
bad day is one manual check nobody is required to repeat.

**The blast radius is wrong.** One model wanted a different binary; every model
got one.

## What gets built

`ModelSpec` gains one optional field, and `models.yml` gains one optional key:

```yaml
  flashnext:125b:
    gguf: /models/gguf/Qwen3.8-Flash-Next-UD-IQ1_S/…-00001-of-00003.gguf
    server_bin: /opt/llama.cpp-next/build/bin/llama-server
    ctx: 65536
    …
```

Resolution order for a `llama-server`-kind resident, most specific first:

1. `spec.server_bin`
2. `VRAMUX_LLAMA_SERVER_BIN`
3. `$PATH`

That is the whole feature. `backends.py` already resolves a binary at start
time; this passes the spec into that resolution instead of ignoring it.

## The parts that are not one line

**Refuse early and say why.** A `server_bin` that does not exist or is not
executable must fail at config load with the model's tag in the message, not at
first request two minutes into a demo. The existing "llama-server not found on
$PATH — set VRAMUX_LLAMA_SERVER_BIN" message is the tone to match.

**Log the binary per resident, at start.** Today the log records that a
resident started; with per-model binaries it must record *which* server it
started, or a mixed-binary box becomes undiagnosable. One field on the existing
line.

**`vramux state` shows a non-default binary.** A resident running something
other than the global default is an operational fact, and hiding it is how a
box drifts. Only when it differs — no noise on the common case.

**Cost keys.** `cost_key(spec)` covers the configuration that determines cost.
A different server binary can genuinely change the footprint, so `server_bin`
belongs in the key. This is cheap and prevents a measurement taken under one
build from authorising a pack under another.

## What this fixes beyond the immediate case

An unmerged PR is not an exotic situation on this box; it is how every new
architecture arrives. `qwen3next`, `qwen4exp`, and whatever lands next all
begin their life here as a branch build. **Per-model binaries make "try a new
arch" a two-line config change that cannot affect a working model**, which is
the difference between an experiment and an outage.

## Acceptance

1. `flashnext:125b` carries `server_bin`; the systemd drop-in is **deleted**;
   the model still loads and serves.
2. `qwen3.5:9b-96k` and `gemma4-coder:12b` load on the **original** build in
   the same session — verified from the log line naming the binary, not
   inferred from the fact that they worked.
3. A bad `server_bin` path is rejected at config load, naming the model.
4. `vramux state` marks the one resident that is not on the default binary.
5. A cost recorded under one binary does not authorise packing under another.

## Removal note

When PR #27742 merges and our main build carries `qwen4exp`, the right end
state is: delete `server_bin` from the entry, delete the worktree at
`/opt/llama.cpp-next`, rebuild the main tree. **This spec is not an
argument for keeping a fork alive** — it is an argument for the fork being
contained while it is needed.

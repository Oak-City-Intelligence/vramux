# Spec: what vramux advertises must be what the backend serves

Status: PROPOSED 2026-08-26. Not built. Written from a live mis-serve that
lasted about forty minutes and produced a passing test.

## What happened

`models.yml` said `ctx: 131072` for `dense-qwen38:27b`. The container was
serving **65536**, and had been since it started:

```
[serve] MODEL=/model NAME=dense-qwen38-27b-w2 0.0.0.0:30000 MEM=0.85 CTX=65536 …
```

Cause: the docker-kind entry takes its context from the compose file's own
environment (`CTXLEN: ${CTXLEN:-65536}`), and the operator had set only `MEM`
in `.env`. Two files, one number, no link between them.

**Nothing complained.** vramux advertised 128k to clients. A worker ran a full
harness against it and passed. The mistake was found by reading a container log
for an unrelated reason.

**That is the shape of defect worth building against**: not a crash, but a
config that quietly serves something other than what it claims, and a green
test that certifies the wrong thing. A gate's green is a statement about the
gate, never about the system.

## Why it matters more than it looks

`ctx` is not decoration. Clients route on it: hermes **refuses any model under
64K context**, so an advertised 128k that is really 64k is exactly the class of
lie a client cannot detect and will act on. And a prompt built for 128k against
a 64k server does not fail cleanly — it truncates, or errors deep into a run
that has already cost minutes.

The docker kind is where this bites, because llama-server residents are started
by vramux with the context it chose, so the two cannot disagree. **A docker
resident is started by someone else.** vramux is a client of that container, and
it currently takes the container's capabilities on trust.

## What gets built

**At resident start, ask the backend what it is serving, and compare.**

Once the health check passes, query the backend and read its actual context
length. Both engines we run expose it:

- SGLang: `GET /get_model_info` (and `max_model_len` on `/v1/models`)
- llama.cpp server: `GET /props` → `default_generation_settings.n_ctx`

Compare with `spec.ctx_size`:

- **equal** — nothing, quiet path.
- **backend is smaller** — this is the dangerous direction. **Refuse the
  resident and stop it**, with a message naming both numbers and both files:

  ```
  dense-qwen38:27b advertises ctx 131072 but dense-stack is serving 65536
  (docker-compose.yml CTXLEN, or its .env) — refusing rather than lying to clients
  ```

- **backend is larger** — clamp the advertised value to `spec.ctx_size` and log
  once. Serving more than we advertise wastes memory but breaks no promise.

**Absent or unreadable endpoint**: log once at warning, admit anyway. A
coherence check that cannot read the truth must not become a new way for a
working model to fail — that is how a safety feature becomes an outage.

## The second half: make the trap harder to build

The `.env` that caused this now carries the pairing in a comment, which helps
the next human and does nothing for the next mistake. Two cheap structural
fixes, in order of preference:

1. **Let the docker entry own the context.** vramux already passes environment
   when it brings a compose service up; passing `CTXLEN` from `spec.ctx_size`
   makes `models.yml` the single source and deletes the class of bug. Preferred,
   and it makes the check above a belt to that braces.
2. If the compose file must stay authoritative, then `ctx:` on a docker entry
   is a **claim to be verified**, which is exactly what the check does.

## Acceptance

1. Set `ctx: 131072` in `models.yml`, leave the compose default at 65536, start
   the model. **It is refused**, and the message names 131072, 65536, and the
   compose file.
2. Set both to 131072. It starts, and the container log's `CTX=` agrees.
3. Point an entry at a backend with no introspection endpoint. It starts, with
   one warning.
4. A llama-server-kind resident is unaffected — no extra request, no new
   failure mode, because vramux chose that context itself.

## Related

`dense-stack/.env` and `dense-stack/docker-compose.dual.yml` in the operator's
tree are the live example of the two-file coupling. The dual profile exists
because pairing with a RAM-resident model costs the GPU model its full window —
see `host-memory-budget.md` for that side.

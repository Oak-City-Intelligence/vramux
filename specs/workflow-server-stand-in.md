# Spec: agents hand the card to a workflow server without knowing it

Status: APPROVED 2026-10-08: option A, peer-uid identity, the front takes the
stack's old port and the stack moves to an unpublished one. Built.

Where it lives: the stand-in was first built inside the vramux package and has
since moved out, unchanged for its clients, into a program of its own
(`adapters/workflow-front`). Read "vramux serves" below as "the front
serves": the addresses, the answers and the proof are as written, the job
scheduler underneath is still vramux's, and who may reach a private entry is
still decided by vramux, to which the front names each caller.
`DESIGN.md` §8.1 says where the line between the two runs and why.

## Problem

An image workflow server and the chat model that drives an agent
cannot share the card. vramux already knows how to swap them: a docker entry
with `health_path`, `busy_path`, `lend_after`, `restore_after`, the `/m/`
proxy, and render jobs on `/gpu/jobs` with a scheduler that flips the card in
time slices. Agents still fail to get renders out of it, and the log shows
why. A typical private-stack attempt, one minute apart, twice:

```
swapping model: <chat> -> <stack>       # the agent loads the stack
container ready for <stack>             # 8 s
swapping model: <stack> -> <chat>       # the agent thinks about what to submit
unloaded <stack>
```

The agent loaded the stack, took one more turn to decide what to do, and that
turn's chat request took the card back before anything was queued. Nothing
rendered. The instructions agents were given grew to match: fire detached,
then do not poll, do not think, read the result next turn. An agent cannot
follow "do not think", and a server that disappears when asked whether it is
ready teaches it to ask harder.

The underlying fault is that every way of talking to the stack today either
moves the card or finds nothing there:

| call | stack stopped | stack up |
|---|---|---|
| stack's own port | connection refused | answers |
| `/m/{tag}/...`, any method | loads the stack (evicts the chat model) | answers |
| empty `/api/generate` | loads the stack | no-op |
| `/gpu/jobs` | queues, no move | queues |

Only the last one is safe, and it is a vramux API an agent has to be taught,
and it is closed to private entries because the job list is visible to
every caller.

## Requirements

1. Read-only calls (system stats, queue, model and node lists, history, a
   finished output) never move the card and never start anything.
2. The stack runs only while work is queued for it.
3. An agent uses the workflow server's ordinary HTTP API at one address,
   polls as often as it likes, and calls its chat model between steps. Each
   render costs one swap out and one swap back.
4. A private stack is reachable through vramux by its tenant, and every
   other local user is refused on every route that names it.

## Options

### A. Stand-in (recommended)

vramux serves the workflow server's HTTP API itself, on a front address per
entry, and is the only thing agents ever talk to.

- **Stack up:** every request is proxied verbatim, websockets included, so a
  person's browser works too.
- **Stack stopped:** vramux answers from what it already holds:
  - `GET /system_stats`: last snapshot, so "is it ready" is always yes.
  - `GET /queue`: the entry's pending jobs, in the server's own shape
    (`queue_pending`), with the ids vramux handed out.
  - `GET /object_info`, `/models/...`, `/embeddings`, `/extensions`: the
    last snapshot, refreshed every time the stack comes up.
  - `GET /history[/{id}]`: the job store; finished prompts keep their
    history entry after the stack stops.
  - `GET /view`: served from vramux's copy of the job's outputs, fetched
    through the server before the flip back.
  - `POST /upload/image`: held by vramux and replayed to the server on
    the next flip, before any prompt that names the file.

  vramux never reads the server's own directories. A private stack's files
  belong to its tenant and vramux cannot see them. Its copies sit under its
  own state directory (mode 0700), expire with the job, and only the
  entry's allowed users can see them through the front.
- **`POST /prompt`, in either state:** becomes a render job on the existing
  scheduler. vramux mints the prompt id up front and answers with the
  server's own `{prompt_id, number, node_errors}`. Validation errors only
  the server can find arrive in that prompt's history as a failed
  status, which is where a polling client already looks.
- **`POST /interrupt`, `/queue` with `delete`:** cancel the job if it has not
  started, and pass through to the server if it has.

The card moves only through the scheduler: it flips to render when a job is
pending and a trigger fires, runs every pending workflow under one flip, and
flips back. A chat request that arrives mid-render parks behind it
(`llm_latency_bound` caps that). After the flip back the stack is stopped,
so `restore_after` and `lend_after` stop meaning anything for a stand-in
entry and are refused alongside it.

Cost: the largest change of the four. It needs a per-entry snapshot cache,
an output and upload store, a prompt-id map, and websocket proxying. Most of the machinery is already there: the job store, the
scheduler, prompt recovery, and handover timing.

Risks:
- The snapshot goes stale while the stack is stopped (a LoRA added on disk
  does not appear until the next flip). This is acceptable, and reported in
  `system_stats` as the snapshot's age.
- The progress websocket shows nothing while the stack is stopped. Agents
  poll; a browser waits.
- vramux must keep up with every route a client uses. Unknown routes while
  the stack is stopped answer 503 with `Retry-After` and never load.

### B. Wake-on-submit proxy

`/m/` is changed so that only `POST /prompt` loads the stack, and every
other call answers 503 while it is stopped. This is small, and requirement 1
holds. It fails requirement 3 in practice: the agent sees an error from a
server it was told to use, which is the condition that produced the
"do not poll" instructions. The load-then-think race is also still there.
`lend_after` covers the race for one entry and is a timer, not a fix.

### C. Teach agents `/gpu/jobs`

Change nothing in the protocol, open jobs to private entries behind identity
(below), and write the instruction page around `/gpu/jobs`. This is the
cheapest option, and it already gives one swap pair per batch. It fails
"the server's ordinary API": every client, workflow tool and node pack that
already speaks the server's API has to be wrapped, and each agent must learn a second
protocol. The current instructions show what that costs: agents learned a
wrapper script and still loaded the stack by hand.

### D. Keep the stack resident beside a smaller chat model

The idle server costs about 1 GB, but the workflows that matter peak at 22
to 24 GB, which is the whole card. This only works for small workflows, and
is ruled out for the rest.

The choice is A with C kept underneath: the stand-in is a server-shaped
face on the job scheduler, not a second scheduler.

## Identity: who may reach a private entry

vramux has no authentication and listens on loopback. A private entry needs
to know which local user is calling.

- **Peer uid from the kernel (recommended).** For a loopback TCP connection,
  `/proc/net/tcp` (and `tcp6`) lists the client socket with its owner's uid.
  vramux looks up the peer port when a request arrives and checks it against
  the entry's `allow_uids`. One rule then covers every route that names the
  tag: the front, `/m/`, load, evict, jobs, and the entry's rows in
  `/gpu/state`. The firewall rule on the stack's own port stays as a second
  wall.
- **One front port per tenant, guarded by an nftables `skuid` rule.** This
  works today and needs no code, but it covers only the front port. Anyone
  can still load or evict the entry through 11434, which moves the card under
  the tenant.
- **A token per tenant.** Requires changes to the client, and workflow-server clients
  have nowhere to put one.

Refused means 403 with a body naming no other tenant's state. An entry with
`allow_uids` never appears in `/api/tags` or `/gpu/jobs` for anyone outside
the list.

## Addresses

Each stand-in entry gets a front port (`front_port:`) on loopback, where it
looks like the server itself at a root path. Workflow-server clients and the
browser front-end assume root paths, so a path prefix on 11434 would
break them. The stack's own port moves to an unpublished one that only vramux
uses. A client configured with the server's old address therefore needs one
change, the port, and nothing else.

## Proof

A script stands in for an agent and needs no LLM of its own beyond a small
chat model it calls between steps:

1. While the stack is stopped, it polls `system_stats`, `queue`,
   `object_info` and `history` in a loop. The chat model stays resident and
   no container starts.
2. It uploads an input, then submits a small workflow (a few steps at
   512 px) through the front with `POST /prompt`.
3. It calls the chat model, then polls history every second until the
   prompt completes, then fetches the output with `/view`.
4. It checks the log: exactly one swap to the stack and one swap back for
   the render.
5. It runs once against the shared entry, and once against a private entry
   as its tenant.
6. As another local user, it tries every route that names the private entry
   (front, `/m/`, load, evict, jobs, state) and expects a refusal from each.

The whole run takes a few minutes and is kept in `tools/` as a repeatable
check. A unit layer with a fake workflow server covers the stand-in answers
and the uid check under pytest.

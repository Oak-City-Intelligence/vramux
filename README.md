# vramux

One ollama-compatible endpoint in front of several inference runtimes, sharing
a single GPU between them.

Local model runtimes each want the whole card, and none of them knows the
others exist. vramux sits on `:11434`, speaks ollama's HTTP API so existing
clients keep working unchanged, and owns the question of what is resident:
when a request arrives for a model that is not loaded, whatever is loaded comes
down first.

More than one model may be resident when the card can prove it fits: admission
compares a *measured* cost against the same budget leases are granted from, and
a model nobody has measured is served alone. Two kinds of backend sit behind the
same endpoint:

| kind | what it runs | for |
|---|---|---|
| `llama-server` | a llama.cpp subprocess on a local GGUF | most models |
| `docker` | a compose service that ships its own OpenAI-compatible server | models llama.cpp cannot load at all |

The second kind is the reason this is not just a llama.cpp wrapper. A model
with custom CUDA kernels on a patched runtime will never be a GGUF, but it
still contends for the same 24 GB, and something has to arbitrate.

**Status: pre-1.0, one operator's setup.** It has run one machine's inference
daily for months, which is a different thing from being ready for yours. Three
things to know before running it:

- **No authentication.** Anything that can reach the port can load models, run
  inference, and evict what is resident. It binds loopback by default; leave it
  there.
- **`models.yml` is a trust boundary.** A `docker` entry makes vramux run
  `docker compose` with the file you name, so whoever can write that config
  chooses what containers start.
- **The docker backend needs membership in the `docker` group**, which is
  root-equivalent on most systems.

`SECURITY.md` states the threat model in full, including what is deliberately
not defended.

## What it implements

- `/api/tags`, `/api/show`, `/api/chat`, `/api/generate`, `/api/embeddings`,
  `/api/ps`, `/api/version`, `/api/pull` (no-op), `/api/delete` (no-op)
- `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`
- ollama `keep_alive: 0` unloads; `format: "json"` becomes a GBNF grammar
- `reasoning_content` deltas surface as ollama's `thinking` field
- streaming tool calls are reassembled across deltas and emitted once
- a wedged backend (process up, `/health` red) is recycled rather than reused
- a container left running by a previous process is stopped at startup
- `GET /gpu/state` — what is resident, what is foreign, what each model cost
- `GET /gpu/events` — the same state as server-sent events, pushed on change
- `GET /gpu/console` — that stream drawn as a page, in one dependency-free file
- `GET /gpu/history` — the recorded usage samples, for drawing where the card
  has been
- `POST /gpu/lease`, `DELETE /gpu/lease/{id}`, `POST /gpu/lease/{id}/renew` —
  memory reserved for consumers vramux does not run
- `POST /gpu/evict` — unload a named resident by hand
- an empty `/api/generate` or `/api/chat` (no prompt, no messages) loads the
  model and answers `done_reason: "load"` — ollama's warm-up, and the load
  path for a resident that speaks no chat API
- `/m/{tag}/{path}` — any request, forwarded verbatim to whatever `tag`
  serves, admitting it first. This is how a non-LLM backend (an image stack)
  is a resident like any other: `POST /m/imagestack:1/prompt` makes room, brings
  the container up, and forwards. Websockets are not proxied; a UI uses the
  backend's own port once it is loaded. For an entry with a `front_port`
  (below) `/m/{tag}/...` is handed to its front instead, websockets
  included, and never loads; an empty `/api/generate` or `/api/chat` naming
  it is refused with 409: only the scheduler starts it
- a docker entry may set `health_path` (default `/health`) for a server that
  says ready elsewhere, and `idle_timeout: 0` for one whose traffic bypasses
  vramux and so can never be seen to be idle
- `busy_path` names such a backend's job queue (a GET answering JSON whose
  top-level lists are queues). A competing load waits until every list is
  empty, and refuses after `--busy-wait` rather than stop it mid-job; a lease
  never evicts it while busy
- `restore_after: N` lends the card instead of giving it up: when a competing
  load displaces the resident, the borrower is unloaded after N idle seconds
  (or when evicted) and the resident is started back up. An explicit evict of
  the resident itself cancels that
- `lend_after: N` holds the resident until its queue has been empty for N
  seconds, counting from when it came up. A client that loads it and then
  uploads and queues is not beaten to the card by a request already parked
  behind the load
- `private: true` keeps the backend's content behind its own port: vramux has
  no authentication, so `/m/{tag}/...` answers 403 rather than hand any local
  caller what a firewall rule on that port refuses them, and the entry cannot
  take `jobs:`. Loading and evicting it work as for any model
- `allow_uids: [0, 1000]` names the local users who may reach an entry, and
  makes it private. vramux reads each caller's uid from the kernel's socket
  table (`/proc/net/tcp` and `tcp6`: the client socket's owner) and checks it
  on every route that names the entry: its front, `/m/`, load and unload,
  `/api/show`, `/gpu/evict`, every `/gpu/jobs` route including the window, and
  chat and completion requests. Anybody else is answered exactly as if the
  tag did not exist (404 "model not found", or that route's own answer for a
  missing name), so a refusal does not reveal the entry. The listings leave
  it out for them, and the leases whose owner names it:
  `/api/tags`, `/v1/models`, `/api/ps`, `/gpu/jobs`, and its rows in
  `/gpu/state` and `/gpu/events` (a process it owns stays on the card's list,
  owner "private", because its memory is real). A caller whose uid cannot be
  found — the table unreadable, a client in another network namespace — is
  refused. Root is not implied: list 0 if root should get in. A forwarder
  running as root (docker-proxy, socat, `ssh -L`) owns the socket vramux
  sees, so whoever connects through one is attributed to root. One kind of
  caller is told apart another way: a front, which accepts its clients on
  its own port and so is the only process that can see who they are. It
  reaches vramux on vramux's socket file (below), not on the port, and
  names each client there in `X-Vramux-For-Uid` (a uid; anything else names
  nobody, who is refused). On the port that header means nothing, whoever
  sends it. With
  `allow_uids` set a private entry may take `jobs:` and a `front_port`, and
  `/m/` answers the listed users. `private: true` without it keeps the old
  meaning. An entry without `allow_uids` is never checked, and no request
  reads the socket table unless some entry has one. Identity is checked only
  at vramux: the backend's own port must be guarded separately — not
  published at all (reachable on a docker network vramux shares), or an
  nftables rule matching `meta skuid` that admits vramux's user alone.
  Published on loopback without one, any local user reaches the stack
  directly
- render jobs, for a workflow-server entry with `jobs: comfy`: the card is
  shared between language models and renders in time slices, not flipped per
  request. `POST /gpu/jobs {model, workflows: [...]}` (or `workflow: {...}`)
  queues a batch and answers `202 {id, state, position}` at once. A scheduler
  holds the jobs while language models work, flips to render when a trigger
  fires, runs every pending workflow one at a time under that one flip, and
  flips back; chat requests that arrive meanwhile park behind it. A flip runs
  the workflows pending when it was decided; jobs submitted during it wait
  for the next one. Triggers,
  typed per entry, each off unless set:
  - `render_start_deadline: S` — the oldest pending job has waited S seconds
  - `render_batch_trigger: N` — N jobs are pending
  - `llm_latency_bound: S` — once a parked chat request has waited S seconds,
    stop after the running workflow and flip back
  With none set, jobs run once no chat request has arrived for ten seconds.
  `GET /gpu/jobs/{id}?wait=1&timeout=S` holds until the job finishes (or S
  seconds; default 300, at most 3600) and returns each workflow's outputs
  with a `/view` URL; `DELETE /gpu/jobs/{id}` cancels what has not started,
  and `?workflow=N` cancels one workflow of the batch instead (with
  `&withdrawn=1`, one already on the stack is marked as deleted there by
  its client: when it vanishes from the stack's queue it is cancelled, not
  submitted again). `GET /gpu/jobs` lists the jobs a caller may see;
  `?model=TAG` keeps one model's and `?prompts=1` adds the graph of each
  workflow that has not finished. `prompts: [...]` in place of `workflows`
  submits whole submit bodies, each as the workflow server's own `/prompt`
  takes one: the graph under `prompt`, and beside it whatever should reach
  the stack with it (`client_id`, `extra_data`, a `prompt_id` of the
  submitter's choosing: a plain token of letters, digits, dots, dashes and
  underscores that begins with a letter or a digit, minted when it gives
  none and refused with 409 while a job on the same model still answers to
  it). The answer then lists each one's `prompt_id` and queue `number`. The
  listing narrows further with `?open=1` (jobs with work left),
  `?settled=1` (jobs with a result; `&last=N` keeps the N that settled most
  recently), `?prompt_id=ID` (the job holding that prompt) and `?ids=1`
  (ids only)
  `POST /gpu/jobs/window {model, jobs: N | minutes: T}` holds render mode for
  somebody at the stack's own UI until N prompts complete or its queue sits
  empty T minutes; `DELETE /gpu/jobs/window` ends it. A window by N also
  closes once the queue has sat empty for 600 s (`WINDOW_IDLE`), so a human
  who walks away does not park the language models for good. Prompts vramux
  submitted do not count toward N. `llm_latency_bound` does not apply inside a
  window — somebody asked for the hold — and jobs submitted during a window
  run in it. Jobs survive a restart
  (`vramux/jobs.json` under the XDG state dir, or `VRAMUX_JOBS_FILE`); each handover
  is timed both ways, logged, and shown by `vramux top`
- `front_port: P`, on a `jobs: comfy` entry, says the stack has a *front*: a
  separate program that answers on `127.0.0.1:P`, at root paths, with the
  workflow server's own API, whether the stack is running or not. An agent
  or a browser uses that address and nothing else, polls as often as it
  likes, and never moves the card by asking. The front is not part of
  vramux and vramux does not listen on the port:
  [`adapters/workflow-front`](adapters/workflow-front/README.md) is the
  program, and its README says what a client sees there. What `front_port`
  changes in vramux is this:
  - the stack runs only while work is queued. Nothing but the scheduler
    starts it (an empty `/api/generate` or `/api/chat` naming it is 409), and
    the scheduler stops it at every flip back, under the render hold, so a
    render batch costs one swap out and one back and the language models
    parked behind it find an empty card. While nobody is parked, a prompt
    submitted during a render runs in it
  - vramux and the front reach each other on socket files, never on a
    port: `vramux-PORT.sock` and `front-P.sock` in `vramux/` under
    `$XDG_RUNTIME_DIR` (or `VRAMUX_RUN_DIR`), a directory only their user
    can enter. A port on loopback says nothing about who listens on it — a
    front that is down for a restart leaves its port to the first local
    user who binds it — so nothing meant for the front is ever sent to one,
    and nothing a front may say is believed on one. vramux serves its whole
    API on its file as on its port. The directory is kept mode 0700, and
    refused if it, or anything above it, is somebody else's to replace: a
    link, another user's, or under a directory others can write to that is
    not sticky. Without it vramux serves its port as ever, and says that an
    entry with a front will not be answered
  - `/m/{tag}/...` is handed to the front, on the front's file, with the
    caller named, so it answers as the front port does
  - the scheduler reaches the stack through the front (`/vramux/stack` on the
    front's file, each request naming the stack's address and the render it
    belongs to), which is how a front sees every prompt go in and every
    result come out. vramux asks the front whether it is there before it
    moves the card for the stack, and while it is not, the card stays where
    it is and that entry's jobs stay queued (another model's still run; a
    render window on the entry is refused); it tells the front before the
    stack is stopped, and waits a few seconds for it. A front that goes away
    during a render is waited for (20 s): restarting one does not cost the
    render. Each finished prompt's history entry is kept with its job, as
    the front handed it back
  - `GET /gpu/fronts` lists the fronted entries a caller may see: `model`,
    `port`, whether the entry is `private`, and `upstream` and `since`, which
    say where the stack answers and when its render began while one has it
    up (both null while it is stopped). Asked on vramux's socket file by a
    front speaking for itself, it lists every entry, and with them the id
    of every job vramux still keeps, so a front can drop what it kept
    beside one that is gone. `GET /gpu/fronts/{tag}` shows one, or answers
    a caller the entry is not for exactly as it answers a missing name
  `restore_after` and `lend_after` are refused beside `front_port` — both
  exist to keep or bring back a stack that is now stopped on purpose. In
  practice the front takes the stack's old port, and the stack's own `port:`
  moves to one only vramux and the front use, so a client changes nothing.
  For a private entry that port must be guarded (see `allow_uids`):
  loopback alone is every local user. vramux never reads the stack's own
  directories

## Install

Requires Python 3.10+, `aiohttp`, `PyYAML`, and — for GGUF models — a
[llama.cpp](https://github.com/ggml-org/llama.cpp) build.

```bash
git clone https://github.com/Oak-City-Intelligence/vramux.git
cd vramux
cp models.example.yml models.yml   # then edit it
python3 -m vramux
```

There is nothing to build. `./install.sh` puts a `vramux` shim on `$PATH` —
which the client commands below need, since `python -m vramux` only resolves
from inside the checkout — and `--service` also installs the systemd user unit:

```bash
./install.sh --service
systemctl --user enable --now vramux
```

An entry with a `front_port` also needs its front running, as the same user.
`--front` installs that unit (`adapters/workflow-front`):

```bash
./install.sh --service --front
systemctl --user enable --now vramux vramux-front
```

Or write the unit by hand:

```bash
mkdir -p ~/.config/systemd/user
sed "s|%CHECKOUT%|$PWD|" systemd/vramux.service > ~/.config/systemd/user/vramux.service
systemctl --user daemon-reload
systemctl --user enable --now vramux
```

## Configuration

Models are configured in `models.yml`. Start from `models.example.yml`, which
documents both backend kinds.

| Env var | Default | Meaning |
|---|---|---|
| `VRAMUX_HOST` | `127.0.0.1` | bind address |
| `VRAMUX_PORT` | `11434` | ollama-compatible port |
| `VRAMUX_UPSTREAM_PORT` | `18080` | first port llama-server backends bind; one per resident, consecutive |
| `VRAMUX_IDLE_TIMEOUT` | `900` | seconds before an idle model is unloaded |
| `VRAMUX_MODEL_DIR` | `./models` | scanned for `*.gguf` |
| `VRAMUX_MODELS_CONFIG` | `./models.yml` | registry file |
| `VRAMUX_LLAMA_SERVER_BIN` | found on `$PATH` | llama.cpp server binary |
| `VRAMUX_UPSTREAM_READ_TIMEOUT` | `300` | seconds of upstream silence before erroring |
| `VRAMUX_LOG_LEVEL` | `INFO` | python logging level |
| `VRAMUX_DEVICE` | `0` | GPU index to observe |
| `VRAMUX_CACHE_DIR` | `~/.cache/vramux` | where measured costs and usage history are written |
| `VRAMUX_RESERVE_MB` | `1024` | headroom held back from every lease |
| `VRAMUX_MAX_RESIDENTS` | `2` | ceiling on models resident at once; the budget is the real limit |
| `VRAMUX_YIELD_WAIT` | `30` | seconds admission waits for a leaseholder to yield before refusing the load; `0` disables asking |
| `VRAMUX_SERVING_PRIORITY` | `7` | what serving outranks; higher wins, leases default to 5 |
| `VRAMUX_QUEUE_WAIT` | `600` | seconds an outranked load request parks behind a higher-priority lease before refusing; `0` fails fast |
| `VRAMUX_SAMPLE_INTERVAL` | `300` | seconds between usage-history samples; clamped up to the 5 s lease sweep it rides on |
| `VRAMUX_EVENT_INTERVAL` | `1` | seconds between readings while a console is watching; nothing is read when none is |
| `VRAMUX_JOBS_FILE` | `vramux/jobs.json` in the XDG state dir | where queued and recent render jobs are kept |
| `VRAMUX_RUN_DIR` | `vramux` in `$XDG_RUNTIME_DIR`, else `vramux/run` in the XDG state dir | the socket files vramux and a front reach each other on; kept mode 0700 |
| `VRAMUX_EVENT_KEEPALIVE` | `15` | seconds of an unchanged card before the event stream sends a comment line |

The older `MYLLAMA_*` names still work, warning once each.

Models are also discovered without configuration: any `*.gguf` under
`VRAMUX_MODEL_DIR`, and an ollama blob store if one exists on the machine.
Discovered models get an 8192-token window; set real sizes in the config's
`ctx_overrides` block.

## Seeing the card

```bash
python -m vramux state
```

```
device 0: NVIDIA GeForce RTX 4090
  total 24564 MiB   used 20149 MiB   free 3958 MiB
  recognised 18972 MiB   foreign 395 MiB   unattributed 782 MiB

       PID      MiB  OWNER              PROCESS
    482931    18972  a-container-model  model::scheduler
      2185      272  — foreign —        compositor
    283219      123  — foreign —        browser
```

**Foreign** is memory vramux did not hand out — a compositor, a browser,
someone else's training run. It is observed, subtracted from what is available,
and never reclaimed. A budget that ignores it is fiction.

**Unattributed** is the gap between what the device reports as used and what
individual processes admit to holding: driver and context overhead belonging to
no one process. It is real memory, which is why process sums alone run
optimistic.

Every managed load is measured and written to `~/.cache/vramux/costs.json`,
keyed by the configuration that determines footprint — context length included,
since the same weights at 16K and 128K differ by gigabytes. A measurement is
discarded rather than recorded when foreign usage moves during the load.

Admission reads those numbers, and only those: a model is packed beside another
when a measured or declared cost fits in what is free. There is deliberately no
estimate, because the cost model is the largest OOM risk in the design and an
underestimate takes the innocent resident down with the new one.

What the card looked like is also sampled on a timer into
`~/.cache/vramux/usage.jsonl`, bounded and appended one JSON object per line,
so foreign usage over time can be read back rather than scrolled past.

### Watching it live

```bash
vramux top
```

```
vramux  NVIDIA GeForce RTX 4090  (gpu0)   streaming
[#######################################::::                              ]
 9 807 / 24 564 MiB used (39%)   grantable 13 733   reserve 1 024   foreign 2 796

 RESIDENT                         COST   PORT  REQ   IDLE
 qwen3.5:9b-4k                   6 195  18080    0     1m

 LEASE OWNER                     GRANT     HELD     OUT   TTL
 batch-pipeline                  2 000    2 386       0   53s

 FOREIGN                           MiB   PID
 compositor                        240   2185
 browser                           170   283219
```

`q` quits. The bar draws the reserve as `:` — neither yours nor free.
**HELD** is what a leaseholder has on the card right now and **OUT** is the
grant it has not allocated against yet; a holder that has just taken a lease
is all OUT, and one still showing OUT an hour later is worth a look. HELD
above the grant is normal: a CUDA context costs a few hundred MiB that nobody
asks for, which is what the reserve is there to cover.

The console streams `/gpu/events` and falls back to polling `/gpu/state` when
it cannot — the header says which. Every watcher shares one reading of the
card, so a second console costs a socket and not a second `nvidia-smi`, and
nothing is sampled at all while nobody is watching.

`vramux top --once` prints a single frame and exits, for logs and pipes.

The same console is at **`http://localhost:11434/gpu/console`** for a browser:
one file, no build step, no fonts or scripts fetched from anywhere, because
the machine that wants this page is usually the machine with no network left.
It reads `/gpu/events` and shows exactly what the terminal view does, plus one
thing the terminal view does not have: a sparkline of the last hour, used and
foreign, drawn from the recorded samples.

### History

The sampler has been writing `~/.cache/vramux/usage.jsonl` since Stage 4, and
`GET /gpu/history` is how anything reads it back:

```bash
curl -s 'localhost:11434/gpu/history?minutes=60' | head -c 200
# {"interval_s": 300.0, "minutes": 60.0, "rows": [{"foreign_mb": 410, ...
```

`minutes` (default 60) and `limit` (default and maximum 2000) bound the answer.
The endpoint reads the file and never the card, so a page redrawing its chart
costs no `nvidia-smi` call at all — which is also why it is a separate endpoint
rather than a field on `/gpu/state`, where an hour of unchanged rows would go
out with every frame.

`interval_s` comes back with the rows because the two only mean something
together: at the default `VRAMUX_SAMPLE_INTERVAL` of five minutes an hour is
twelve points, and a caller that does not know the spacing will draw a smooth
line through data it does not have. The console uses it for both — it labels
the chart with the real cadence, and it breaks the line rather than joining
across a gap wider than a couple of intervals, because a straight line through
the hours a router was down is a claim about memory nobody measured.

## Leases

A lease reserves VRAM for something vramux does not run — an image stack, a
training script, a batch job. vramux does not start it, stop it or reach into
it. It only promises that the memory stays available, and refuses to promise
the same memory to anybody else.

```bash
vramux lease --mb 18000 --owner batch-pipeline -- ./stage2.sh
```

Acquire, run, renew in the background, release on the way out. That is the
whole adoption story: the correct version has to be shorter than the poll loop
it replaces.

```bash
vramux leases          # what is held right now
vramux free --mb 8000  # wait until 8 GB could be granted, then exit
vramux evict some:tag  # unload a resident model by hand
```

The rules worth knowing before writing a client:

- **TTL is mandatory and there is no infinite lease.** Renewal is a heartbeat.
  A holder killed with `SIGKILL` runs no cleanup by definition, so server-side
  expiry — not the wrapper — is what stops a dead holder stranding the card.
  Expiry logs loudly: a lease that expires under a live holder is a bug in that
  holder.
- **`413` and `408` mean different things.** `413` is "more than this card can
  ever provide", which is a configuration error and fails immediately. `408` is
  "not within the time you gave me", after actually waiting.
- **Send your `pid`.** A holder that already has memory on the card — because
  it allocated before asking, or because vramux restarted underneath it — is
  charged only for the shortfall. Attribution follows the process tree, so the
  command a wrapper runs counts as the wrapper.
- **A restart drops every lease and frees nothing.** Holders demote to foreign:
  vramux stops knowing whose memory that is, still sees it, and still subtracts
  it. The budget stays true, which is the invariant that matters.
- **A lease above a model's priority may evict it.** A short lease that waits
  (`wait` > 0) and outranks an idle resident — models sit at
  `VRAMUX_SERVING_PRIORITY` (7) unless `models.yml` says otherwise — has it
  drained and unloaded rather than waiting out its idle timer. The model pays
  a reload later and loses nothing; that is what the managed tier means. The
  default lease priority (5) outranks no model, so a client that never asks
  for more sees no change. Pin a model against this with `priority:` in its
  config.
- **A lease above serving's priority makes serving wait** — which is the
  point: take one when the card must not be disturbed. A model load that
  arrives while such a lease holds the room parks instead of erroring, up to
  `VRAMUX_QUEUE_WAIT` and never past the lease's own TTL horizon; the caller
  sees a slow first token, not a 503. It parks only when releasing the
  outranking leases would actually make the load fit — every other shortfall
  still refuses exactly as before.

Nothing needs a lease to be served a model. Consumers that have not migrated
are foreign, which is a correct state and not a broken one.

### Yield: being asked for it back

A lease can be *asked* to give memory back. It can never be made to.

When a model needs more than is free, or another lease is waiting, vramux marks
the holders below the requester's priority and says how much is wanted. The
holder finds out on its next renewal — the heartbeat it is already sending, so
there is no callback URL and nothing to open a port for:

```json
{"lease": "lse_…", "granted_mb": 20000,
 "yield": {"wanted_mb": 4273, "by": "serving:qwen3.5:9b",
           "priority": 7, "deadline": "2026-08-08T00:24:13+00:00"}}
```

`vramux lease` prints that to stderr and, with `--on-yield term|int|hup`,
forwards that signal to the command it is running. The default is to warn
only: the wrapper does not know what your job is in the middle of, and killing
a stage nine minutes into ten to free memory for a chat request is worse than
the contention it solves.

**Nothing is taken.** A holder that ignores the request keeps every byte.
Serving waits `VRAMUX_YIELD_WAIT` seconds, then returns a retryable 503 rather
than letting llama-server silently put most of a model on CPU. The caller can
retry after the lease releases.

**Priority is higher-wins**, and yield is asked only of holders *strictly
below* the asker — equal never yields, or every default holder would be asking
every other one to move. Three points worth knowing:

| priority | who |
|---|---|
| `1` | batch work: pipelines, renders, anything nobody is watching |
| `5` | the default for a lease |
| `7` | what serving admits with, and how a holder opts out of being asked |

A model can name its own with `priority:` in `models.yml`.

## Layout

```
vramux/
  __main__.py     entry point — `python -m vramux`
  env.py          settings, with the old variable names shimmed
  nvml.py         reading the device — totals and per-process usage
  observer.py     attribution, measurement, the cost cache, usage history
  budget.py       how much there is to hand out — pure arithmetic
  lease.py        the broker: grants, expiry, reclaim by process tree
  cli.py          the client side — `lease`, `free`, `evict`, stdlib only
  console.py      `vramux top` — a pure renderer and an SSE reader, stdlib only
  console.html    the same console as a page, served at /gpu/console
  registry.py     ModelSpec, YAML config, dir scan, ollama-blob discovery
  backends.py     the Backend contract: ProcessBackend + DockerComposeBackend
  residency.py    who is on the card: admission, eviction, drain, idle
  translate.py    OpenAI <-> ollama wire format
  router.py       aiohttp routes
  jobs.py         render jobs: the store, persisted on every change
  scheduler.py    the card's two tenants, language models and renders
  peers.py        a loopback caller's uid, from the kernel's socket tables
  private.py      the socket files vramux and a front reach each other on
tests/            GPU-less; no card, no llama.cpp, no docker required
adapters/
  workflow-front/ a separate program: a workflow server's own API on its
                  front port, stack up or down. It shares no code with
                  vramux and reaches it over the routes above
examples/
  docker-backend/ a complete container backend, and the contract it satisfies
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Everything runs against fakes, so the suite needs no GPU and no model weights.
The front's tests run with it: they start a real vramux app and the front
beside it, and one of them runs the proof below against the pair.

## Smoke test

```bash
curl -s localhost:11434/api/tags | jq '.models[].name'

curl -s localhost:11434/api/chat -d '{
  "model":"your-tag:9b","stream":false,
  "messages":[{"role":"user","content":"hi"}]}'
```

`adapters/workflow-front/tools/standin_proof.py` proves a fronted stack end
to end in a few minutes: polls while it is stopped, uploads, submits, renders
and views through the front, and counts one swap in and one back in the log
of both units. It moves the card, so run it when a render is welcome.
`--as USER` runs it as a private entry's tenant, `--as-other USER` checks a
user outside `allow_uids` is refused on every route, and `--selftest` runs it
against a local fake.

```bash
python3 adapters/workflow-front/tools/standin_proof.py \
  --front http://127.0.0.1:8188 --stack-tag imagestack:1
```

## Where it is going

`DESIGN.md` and `ROADMAP.md` describe the actual destination: a VRAM broker
that leases memory to any consumer on the machine, not just to model serving.
Serving is its first client.

Leases exist, the budget is honest about the card, and serving now draws on it:
a second model is admitted when its measured cost fits in what is free, and a
leaseholder taking memory is enough to keep it out. What is deliberately absent
is estimation — a model with no measured or declared cost gets the card to
itself, because an underestimate is an OOM and an OOM on a shared card can take
the innocent resident down with it.

Serving does not take leases for its own residents. It does not need to: the
budget is anchored on what the device reports, so a resident is accounted for
whether or not anybody wrote it down.

Cooperative eviction exists now: a leaseholder below the requester's priority
is asked for the shortfall on its next heartbeat, and `vramux lease` can pass
that on to the job it is running. What deliberately does not exist is
enforcement — nothing revokes a lease, and a holder that ignores the request
keeps its memory. A promise, not a fence.

## Contributing

`CONTRIBUTING.md`, and `DESIGN.md` before it. The two arguments most worth
reading first are why the budget is anchored on what the device reports, and
why admission refuses to estimate a cost it has not measured.

## License

Apache-2.0. See `LICENSE`.

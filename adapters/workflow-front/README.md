# workflow-front

The front of a workflow server that vramux runs only while work is queued.

An image stack and the chat model that drives an agent cannot share the card,
so vramux gives it to each in turns. That leaves the stack stopped most of
the time, and an agent that polls a stopped server either finds nothing there
or, by asking, takes the card from its own chat model. This program is what
the agent talks to instead. It listens on the port the stack used to have and
speaks the workflow server's ordinary HTTP API there, whether the stack is
running or not.

It is a separate program from vramux. It shares no code with it, and knows
it only as a socket file to ask: every question about the card, the queue or
who may be answered goes over vramux's public routes. vramux, for its part,
knows only that the entry has a front (`front_port:` in `models.yml`).

## What a client sees

At the front port, at root paths, with and without the `/api` prefix:

- **While the stack is stopped**, nothing a client asks starts it.
  `system_stats`, `object_info[/{node}]`, `models[/{folder}]`, `embeddings`
  and `extensions` are answered from a snapshot taken each time the stack
  comes up (`system_stats` gains a `vramux` key with the snapshot's age).
  `queue`, `history[/{id}]` and `GET /prompt` are answered from vramux's
  jobs, in the server's own shapes. `view` serves the copy kept of each
  finished prompt's outputs. `upload/image` and `upload/mask` are held and
  replayed to the stack when it next comes up, before any prompt runs (for at
  most 30 s; a held upload nothing has come for in a day is dropped, and past
  1 GiB held a new one is refused with 413). `/ws` stays open and reports the
  queue. Any other route is 503 with `Retry-After`.
- **While vramux's scheduler has the stack running**, every request is
  forwarded verbatim, the `/ws` websocket included. Nothing is held in
  flight, so an open browser does not keep the card from the language models.
- **`POST /prompt`**, either way, queues a render job on vramux and answers
  `{prompt_id, number, node_errors}` at once. The id is minted here, or the
  client's own `prompt_id` is kept, and the stack is handed the prompt under
  it with the client's `client_id` and `extra_data`, so the id the client
  polls is the one the stack's history and progress messages carry.
- **A prompt the server would certainly refuse** is refused at once, in the
  server's own error shape, and never moves the card: a node with no
  `class_type`, a class the snapshot says is not installed, a missing
  required input, a link that cannot hold, a model file that is not in the
  folder (`validate.py`). `"validate": false` on `/prompt` skips the check
  for a model installed since the snapshot. A prompt the stack itself refuses
  lands in that id's history as an error.
- **A saved workflow**, as the editor saves it, is accepted by `POST /prompt`
  and converted to API format first; `POST /workflow/convert` answers the
  converted `{"prompt": ...}` without queueing it. The conversion
  (`workflow.py`) follows the editor's own export from the snapshot's node
  definitions: widget values by position, hidden seed controls, reroutes,
  primitives and Set/Get pairs followed, muted nodes dropped, bypassed ones
  joined across by type, subgraphs flattened as `outer:inner`, at default
  editor settings. What it cannot convert exactly (a missing node, a widget
  kind it does not model, `{a|b}` text the editor draws at random) is 400
  naming the node; with no snapshot yet it is 503 with `Retry-After`.
- **`POST /interrupt {prompt_id}`** and **`POST /queue {delete: [...]}`** or
  `{clear: true}` cancel what has not started; while the stack runs they also
  go on to it.
- An output that could not be copied is left out of the history entry, and a
  `vramux_outputs_missing` status message names it.

`docs/agents-render.md` at the top of the repository is the page to hand an
agent.

## Running it

It needs Python 3.10+ and `aiohttp`, a running vramux, and to run as the
same user vramux does.

```bash
cd adapters/workflow-front
python3 -m workflow_front                  # the vramux that serves port 11434
VRAMUX_PORT=12000 python3 -m workflow_front
python3 -m workflow_front --socket /run/user/1000/vramux/vramux-11434.sock
```

It asks vramux which entries have a front (`GET /gpu/fronts`), opens each
one's `front_port` on loopback, and asks again every few seconds: an entry
added or moved is picked up, a port that was busy is tried again, and vramux
restarting needs nobody's attention. While vramux is away the ports stay
open and answer 503.

As a service, beside vramux's own unit:

```bash
./install.sh --service --front        # from the top of the repository
systemctl --user enable --now vramux vramux-front
```

or by hand:

```bash
sed "s|%CHECKOUT%|$PWD|" adapters/workflow-front/systemd/vramux-front.service \
  > ~/.config/systemd/user/vramux-front.service
systemctl --user daemon-reload
systemctl --user enable --now vramux-front
```

The unit is tied to vramux's: it starts with it, after it, and restarts with
it. It can also be restarted alone, which touches nothing on the card: no
model is unloaded and no stack is stopped for it, and a render in progress
waits for it (for up to 20 s) and goes on.

| variable | default | what it sets |
|---|---|---|
| `VRAMUX_PORT` | `11434` | which vramux, when `--socket` is not given: the one serving this port |
| `VRAMUX_RUN_DIR` | `vramux` in `$XDG_RUNTIME_DIR`, else `vramux/run` in the XDG state dir | the socket files; the same directory vramux is told |
| `VRAMUX_STANDIN_DIR` | `vramux/standin` in the XDG state dir | snapshots, held uploads and output copies |
| `VRAMUX_LOG_LEVEL` | `INFO` | log level |

What it keeps lives under the state directory, mode 0700: one folder per
entry with `snapshot.json`, `uploads/` and `outputs/<job id>/`. A job's
copies are dropped when vramux forgets the job, which this front learns
from the vramux it asks: a second vramux on the same account needs a state
directory of its own, as it does for its job file. The stack's own
directories are never read.

## Who is who

Who may reach an entry is vramux's to decide, from its `allow_uids`. The
front accepts its clients on its own port, so it is the one process that
can see who they are: it reads each caller's uid from the kernel's socket
table (`/proc/net/tcp` and `tcp6`) and names it to vramux with every call
it makes for them (`X-Vramux-For-Uid`). A caller vramux refuses is answered
here exactly as vramux answers a name that does not exist. An entry
everybody may reach is never looked up.

The front and vramux each have to know it is the other they are talking
to, and a port on loopback cannot tell them: anybody may connect to one,
and anybody may listen on one that is free, as a front's is whenever it
restarts. So they do not meet on a port. Each listens on a socket file in
`vramux/` under `$XDG_RUNTIME_DIR`, a directory only their user can enter:
`vramux-PORT.sock` is vramux, and `front-PORT.sock` the front of the entry
with that `front_port`. What arrives on one came from that user, and what
is sent to one reaches that user. That is the only place a name is
believed, and why the two run as the same user. On the front's port a
caller is the owner of its socket, whatever it sends.

The stack's own port must be guarded separately, as vramux's README says:
identity is checked at vramux and at the front, not at the stack.

## How it talks to vramux

The front calls these routes of vramux and no others (`core.py`), on
vramux's socket file:

| route | for |
|---|---|
| `GET /gpu/fronts` | the entries to front and their ports, and the id of every job vramux still keeps |
| `GET /gpu/fronts/{tag}` | one entry as a caller may see it: whether they may be answered, and where the stack is while a render has it up |
| `GET /gpu/jobs?model=TAG` | the entry's jobs, which `queue` and `history` are drawn from; narrowed with `open=1`, `prompt_id=ID` or `ids=1`, so a poll asks for no more than its answer needs |
| `POST /gpu/jobs` with `prompts` | queue a submit body; the answer carries its prompt id and queue number |
| `DELETE /gpu/jobs/{id}?workflow=N[&withdrawn=1]` | cancel a prompt that has not started, or mark one its client deleted from the stack's queue |

vramux calls the front in two ways, both on the front's socket file. It
hands `/m/{tag}/...` of its own port on, naming the caller, so that route
answers as the front's port does. And its scheduler reaches the stack
*through* the front, at `/vramux/stack`, which is answered only there and
only to a request that names nobody:

- `GET /vramux/stack` asks whether the front is there. vramux asks before it
  moves the card for the stack, and leaves the card where it is until the
  front answers.
- `/vramux/stack/{path}` is the stack itself. Each request names the
  stack's address (`X-Vramux-Upstream`) and the render it belongs to
  (`X-Vramux-Since`), and is forwarded as it is. The front does three things
  on the way: what it holds for the stack goes to it the first time the
  scheduler touches it in a render, and a snapshot is begun beside the
  batch; a finished prompt's outputs are copied before its history entry is
  handed back, so vramux never calls a prompt done whose files are not kept;
  and a prompt whose copy is still being made stays on the queue the
  scheduler reads. A stack that does not answer is a 502, which the
  scheduler reads as a stack it could not reach.
- `DELETE /vramux/stack` says the stack is about to stop. The front finishes
  what it is reading from it, for a few seconds at most, and answers.

## Tests and proof

The tests run with vramux's own (`pytest` at the top of the repository). They
start a real vramux app and the front beside it, with a fake workflow server
behind both, so every answer crosses the same sockets it crosses in use.

`tools/standin_proof.py` proves a fronted stack end to end on a real machine
in a few minutes: it polls while the stack is stopped, uploads, submits,
renders and views through the front, and counts one swap in and one back in
the log of both units. It moves the card, so run it when a render is welcome.
`--as USER` runs it as a private entry's tenant, `--as-other USER` checks a
user outside `allow_uids` is refused on every route, and `--selftest` runs it
against a local fake.

```bash
python3 adapters/workflow-front/tools/standin_proof.py \
  --front http://127.0.0.1:8188 --stack-tag imagestack:1
```

`tools/editor_parity/` checks the converter against the editor itself, on
every saved graph it is pointed at.

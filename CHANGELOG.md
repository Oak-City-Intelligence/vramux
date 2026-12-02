# Changelog

vramux has no version numbers yet. Each entry is dated by the day its
changes reached the public `main`.

## 2026-12-02: the card is lent, not taken

Before this release an exclusive resident had one way off the card: it was
stopped. That works for a language model, which answers through vramux and
can be drained. It fails for an image workflow server, whose jobs arrive on
its own port, where vramux never sees them. A competing load counted zero
requests in flight, stopped the container in the middle of a render, and
nothing ever started it again.

This release makes that hand-off safe in both directions. The case it was
built for: an agent on a language model is suspended while an image stack and
a vision model take the card, then resumes once they are done. The language
model gets the card back without anybody restarting it.

### A resident that is not a language model

An image stack is now a resident like any other model, not something running
beside vramux:

- `health_path` names where a docker backend reports ready, for servers that
  do not answer `/health`.
- An empty `/api/generate` or `/api/chat` (no prompt, no messages) loads the
  model and returns `done_reason: "load"`. That is ollama's warm-up, and it is
  the whole load path for a backend that has no chat API.
- `/m/{tag}/{path}` forwards any request to whatever `tag` serves and admits
  it first. `POST /m/imagestack:1/prompt` makes room, starts the container
  and forwards the request. While a request is in flight the resident cannot
  be evicted from under it.
- `idle_timeout: 0` means the resident is never stopped for being idle, for
  a backend whose traffic bypasses vramux and so never looks busy.

### An exclusive resident is lent and restored

- `busy_path` names a backend's job queue: a GET returning JSON whose
  top-level lists are queues. A competing load waits until every list is
  empty. If they are still not empty after `--busy-wait` (default 900 s), the
  load is refused; the running job is never stopped. A lease never evicts a
  busy resident.
- `restore_after: N` lends the card rather than giving it up. The displaced
  resident is remembered. The model that borrowed the card is unloaded after
  N idle seconds, or when it is evicted, and the resident is started back up.
  An explicit evict of the resident itself cancels the restore.

### A freshly loaded stack is not lent before its client can queue

A client that loads an image stack usually uploads its inputs and queues its
job a moment later. Until then the queue is empty. Before this release, a
request already parked behind that load took the card the moment the stack
reported healthy, and the stack was stopped before its job arrived.

- `lend_after: N` keeps the resident until its queue has been empty for N
  seconds, counted from when it came up or last had work. The queue is read
  again after a slow drain, because a job can arrive during one.
- A wait in the log says what it is waiting on: a running job or the
  `lend_after` window.

### Also in this release

- **Render jobs.** A workflow-server entry can take batches of render jobs.
  A scheduler gives the card to the image stack and the language models in
  turns, so a batch is not cut off partway by chat traffic. `vramux top`
  prints the schedule.
- **Fronts.** An entry with `front_port` gets a separate program that
  answers the workflow server's API while the stack is stopped. It converts
  saved editor graphs into the prompt the editor would queue, and refuses at
  once a prompt the server would reject. vramux and a front talk over socket
  files, not ports.
- **Private entries.** `private: true` and `allow_uids` limit an entry to the
  local users who may reach it. The caller's uid is read from the kernel's
  socket table. Anyone else gets the same answer a missing name would get.
- **Per-model `server_bin`.** A llama-server entry can name its own build, so
  one model on an experimental build does not move every other model onto it.
  `/v1/systemone` is passed through like the rest of `/v1`.
- **Stricter config.** An entry with a key vramux does not know, or with a key
  that only the other backend kind reads, is refused at load and named.
- **Leases survive a router restart**, and nothing is granted while the
  router is shutting down. vramux now stops within systemd's stop timeout.
- **Fixes.** ollama `/api/chat` images reach the model. A forwarded request
  keeps its percent-encoding. A stack that will not start backs off on its own
  count rather than a shared one. The idle watcher re-reads a resident under
  the lock before stopping it.
- **Specs.** `specs/` gains `per-model-server-binary.md` (built), and two
  proposals not yet built: `host-memory-budget.md` (admission that counts
  system RAM for models that keep their weights there) and
  `advertised-context-coherence.md` (what vramux advertises must be what the
  backend serves).

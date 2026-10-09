# Rendering images: the rules for agents

The image stack is at its front address, for example `http://127.0.0.1:8188`
(your operator gives you the real one). Use the workflow server's ordinary
HTTP API there, exactly as the server documents it:

- `POST /prompt` with `{"prompt": <workflow>}`: answers `{prompt_id, number, node_errors}` at once.
  The workflow may be API format or a saved workflow exactly as the editor saved it
- `POST /workflow/convert` with a saved workflow: answers `{"prompt": <API format>}`, queues nothing
- Mistakes (a model not installed, a missing input, a broken link) come back at once from `/prompt` as the server's own 400 with `node_errors`; nothing is queued
- `GET /history/{prompt_id}`: empty `{}` until the prompt finishes
- `GET /view?filename=...&subfolder=...&type=output`: the finished file
- `POST /upload/image` (multipart, field `image`): an input image

Saved workflows: submit them as they are. To change values (prompt text,
seed, steps, size), call `/workflow/convert`, edit values in the result, and
`POST /prompt` that body. Edit values only; never add, remove or rewire
nodes. A workflow vramux cannot convert exactly is refused with 400 naming
the node and why; a 503 means it has no node definitions yet (retry after the
stack has run once, or send API format).

What to expect:

- Poll as often as you like, and keep thinking and chatting between steps.
  Asking never moves the card and never starts anything.
- It always says it is ready. That is true: it will take your prompt.
- Your render starts when the card is handed over, which can take a few
  minutes. Your next chat reply after a render is slow (tens of seconds)
  while your own model loads back. Neither is an outage; do not retry.
- Queue every prompt you need in one go, then poll. A batch costs one
  handover; one prompt per turn costs one each.
- A failure shows up in the prompt's history: `status.status_str` is
  `"error"` and `status.messages` says why.
- A private stack answers 404 "model not found" to anyone not on its list,
  as if it did not exist. That is by design.
  Do not look for another way in.

Do not: load or evict the stack, take a lease for it, call
`/api/generate`, `/m/` or `/gpu/evict` for it, run `docker` or `nvidia-smi`,
or talk to the stack's internal port. The front address is the only one.

## Example: submit, poll, fetch

```python
import json, time, urllib.parse, urllib.request
FRONT = "http://127.0.0.1:8188"
workflow = json.load(open("workflow.api.json"))   # API-format export

def call(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(FRONT + path, data=data,
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req).read()

pid = json.loads(call("/prompt", {"prompt": workflow}))["prompt_id"]
while not (hist := json.loads(call(f"/history/{pid}"))):
    time.sleep(5)                                 # chat freely meanwhile
entry = hist[pid]
if entry["status"]["status_str"] != "success":
    raise SystemExit(entry["status"]["messages"])
for node in entry["outputs"].values():
    for img in node.get("images", []):
        q = urllib.parse.urlencode({k: img[k] for k in ("filename", "subfolder", "type")})
        open(img["filename"], "wb").write(call("/view?" + q))
```

To queue several, call `/prompt` once per workflow first, then poll each id.

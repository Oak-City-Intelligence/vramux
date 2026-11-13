"""Model registry: tag → weights + serving parameters.

Specs come from three sources, each overriding the one before it:

1. an ollama blob store, if one exists on this machine
2. a scan of the configured GGUF directory
3. the YAML config file, which is the only place that can describe a
   ``docker``-kind model and the only place that sets per-model context sizes

Nothing here has a default that points at one particular machine: paths come
from the environment or from locations checked for existence first.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from . import env

log = logging.getLogger("vramux.registry")


DEFAULT_CTX_SIZE = 8192

# Where ollama keeps its blob store, in the order ollama itself looks. Only a
# location that actually exists is used; on a machine that never had ollama
# installed, discovery simply finds nothing.
_OLLAMA_ROOT_CANDIDATES = (
    "/usr/share/ollama/.ollama/models",
    "~/.ollama/models",
)


def _resolve_ollama_root() -> Path:
    override = env.get("OLLAMA_MODELS") or os.environ.get("OLLAMA_MODELS")
    candidates = [override] if override else list(_OLLAMA_ROOT_CANDIDATES)
    for cand in candidates:
        path = Path(cand).expanduser()
        if path.is_dir():
            return path
    # Nothing installed. Return the first candidate anyway so the module-level
    # roots are well-defined Paths; `is_dir()` guards every use of them.
    return Path(candidates[0]).expanduser()


OLLAMA_MODELS_ROOT = _resolve_ollama_root()
MANIFESTS_ROOT = OLLAMA_MODELS_ROOT / "manifests" / "registry.ollama.ai" / "library"
BLOBS_ROOT = OLLAMA_MODELS_ROOT / "blobs"


def _default_model_dir() -> Path:
    """GGUF directory: configured, else `./models` under the working directory."""
    return Path(env.get("MODEL_DIR", "models")).expanduser()


def _default_config_file() -> Path:
    """Config file: configured, else `models.yml` in the working directory,
    else one sitting next to the package (how a git checkout is laid out)."""
    override = env.get("MODELS_CONFIG")
    if override:
        return Path(override).expanduser()
    local = Path.cwd() / "models.yml"
    if local.is_file():
        return local
    return Path(__file__).resolve().parent.parent / "models.yml"


KIND_LLAMA_SERVER = "llama-server"
KIND_DOCKER = "docker"


@dataclass
class ModelSpec:
    """A single servable model.

    Two backend kinds share this shape:

    * ``llama-server`` (default) — a local GGUF served by a llama-server
      subprocess vramux spawns.
    * ``docker`` — an already-built compose service that exposes an
      OpenAI-compatible server on ``port``. Used for models llama.cpp cannot
      load at all — say a 2-bit vendor quant that needs its own CUDA kernels.
      The arbiter brings the container up and down exactly as it starts and
      stops a llama-server, so both kinds are residents under the same
      admission and idle-unload rules.
    """

    tag: str                     # ollama-style "name:variant", e.g. "qwen3.5:27b"
    gguf_path: Optional[Path] = None   # llama-server kind: path to the .gguf / ollama blob
    ctx_size: int = DEFAULT_CTX_SIZE   # context window in tokens
    # None = let llama-server auto-fit layers (`common_fit_params`). Use an
    # explicit int (e.g. 999) only when you want to force-offload regardless
    # of free VRAM — that path bypasses auto-fit and OOMs on large models.
    n_gpu_layers: Optional[int] = None
    extra_args: List[str] = field(default_factory=list)
    # This model's own llama-server, when the global one cannot load it — a new
    # architecture lands as a branch build before it reaches the main tree.
    # None = `VRAMUX_LLAMA_SERVER_BIN`, then $PATH. Scoped to one entry so that
    # trying a new build cannot change what every other model runs on.
    server_bin: Optional[Path] = None
    is_embedding: bool = False
    family: Optional[str] = None  # display only

    # --- docker kind ---------------------------------------------------------
    kind: str = KIND_LLAMA_SERVER
    compose_file: Optional[Path] = None
    compose_service: Optional[str] = None
    port: Optional[int] = None          # host port the container publishes
    # What the container answers 200 on once it is ready. llama-server-style
    # servers say /health; an image stack (a workflow server) has no such path and
    # says /system_stats instead. Readiness and the recycle probe both use it.
    health_path: str = "/health"
    # Model id the upstream server actually answers to. llama-server is told
    # `--alias <tag>` so tag works there; a docker backend has its own served
    # name baked in at container start, so requests must use that.
    served_name_override: Optional[str] = None
    # What this model costs on the card, when nobody has measured it yet.
    # Required for container backends if they are ever to be admitted beside
    # another model: their internals are not introspectable, so there is
    # nothing to estimate from. This is also a floor for measured cost, so a
    # contended partial offload cannot redefine the configuration as cheaper.
    vram_mb: Optional[int] = None
    # This model wants the whole card. Admission evicts every other resident
    # for it and never admits anything beside it. Declaring it is cheaper than
    # discovering it through a failed load.
    exclusive: bool = False
    # What this model outranks when it needs room. Higher wins, matching the
    # lease scale in `lease.py`; the default sits above the lease default so
    # that serving — which is what a human is waiting on — can ask a batch
    # holder to yield, and a lease that does not want to be asked can say so by
    # taking a priority at or above this.
    priority: Optional[int] = None
    # Per-model idle timeout. A container that takes minutes to become ready
    # should not be evicted on the same schedule as a GGUF that loads in
    # seconds. None = use the arbiter default; 0 = never unload on idle, for a
    # backend whose traffic does not pass through vramux (a UI on its own port)
    # and so cannot be seen to be busy — only an explicit evict or another
    # model needing the room takes it down.
    idle_timeout: Optional[float] = None
    # Where a backend whose work bypasses vramux says whether it is working. A
    # GET answering JSON; every top-level list in it is a queue, and the
    # backend is busy while any of them is non-empty (a workflow server's
    # /queue: running and pending). Only then can "in flight" be seen for
    # traffic that never passed through here, so a competing load waits for
    # the job instead of stopping the backend under it.
    busy_path: Optional[str] = None
    # Give the card back. When a competing load displaces this model, it is
    # remembered, the borrower is held to this many idle seconds, and once the
    # card is empty again this model is started back up — so a UI on its own
    # port is interrupted for a borrow, not down until somebody notices.
    # None = displaced means gone, as before. An explicit evict forgets it.
    restore_after: Optional[float] = None
    # Seconds its busy_path queue must have been empty — counting from the
    # moment it came up — before a competing load may displace it. A client
    # that asked for this model loads it, then uploads and queues; without the
    # window, a request already parked behind the load takes the card back in
    # the instant between "healthy" and "queued", and stops the backend under
    # the job it was about to receive. None = displaceable the moment its
    # queue reads empty, as before.
    lend_after: Optional[float] = None
    # Its content is for whoever the backend's own port admits, not for every
    # caller of vramux. vramux has no authentication, so `/m/{tag}/...` would
    # hand any local user what a firewall rule on the backend's port keeps
    # from them; a private model refuses that route, and cannot take jobs,
    # whose listing shows workflows and outputs to every caller. Loading and
    # evicting it are unchanged: they move the card, not the content.
    private: bool = False
    # The local users who may reach this model through vramux, by uid, read
    # off the caller's socket (`peers.py`). Set, it makes the entry private,
    # and it is what lets a private entry be reached at all: every route that
    # names the tag — `/m/`, load, evict, jobs, the front, the listings and
    # the card's state — answers these uids and refuses everybody else,
    # including root unless 0 is listed. None = no identity check.
    allow_uids: Optional[frozenset] = None
    # Loopback port where a front answers for this model: a separate process
    # that speaks the backend's own API to its clients whether the backend is
    # running or not, and turns the work they send into render jobs. vramux
    # does not serve the port. It starts the stack only for queued work,
    # stops it after every batch, reaches it through the front while it runs,
    # and hands `/m/{tag}/...` to the front. Needs `jobs: comfy`; the stack's
    # own `port` then moves to one nothing else uses.
    front_port: Optional[int] = None
    # --- render jobs (see `scheduler.py`) -------------------------------------
    # `jobs: comfy` makes this model take batches of workflows on
    # `/gpu/jobs`, run by the scheduler that hands it the whole card in time
    # slices. The three bounds are the operator's numbers to type, and None
    # means that trigger is off — there is deliberately no default for any.
    jobs: Optional[str] = None
    # Flip the card to render once the oldest pending job is this many seconds
    # old, whatever the language models are doing.
    render_start_deadline: Optional[float] = None
    # Flip once this many jobs are pending.
    render_batch_trigger: Optional[int] = None
    # Once a language-model request has waited this long behind render mode,
    # submit no more workflows: flip back after the one running. None =
    # drain the queue fully before flipping back.
    llm_latency_bound: Optional[float] = None
    # Directory of weights, for size reporting only (docker kind has no single
    # blob to stat).
    weights_dir: Optional[Path] = None
    quantization: str = "Q4_K_M"        # display only

    @property
    def served_name(self) -> str:
        return self.served_name_override or self.tag

    @property
    def size_bytes(self) -> int:
        if self.gguf_path is not None:
            try:
                return self.gguf_path.stat().st_size
            except OSError:
                return 0
        if self.weights_dir is not None:
            try:
                return sum(f.stat().st_size for f in self.weights_dir.rglob("*") if f.is_file())
            except OSError:
                return 0
        return 0

    @property
    def identity(self) -> tuple:
        """Key that distinguishes real models from registry aliases."""
        if self.kind == KIND_DOCKER:
            return (self.kind, str(self.compose_file), self.compose_service, self.ctx_size)
        return (str(self.gguf_path), self.ctx_size)

    def to_ollama_tag_entry(self) -> Dict:
        """Shape matching ollama's /api/tags entry."""
        return {
            "name": self.tag,
            "model": self.tag,
            "modified_at": "2025-01-01T00:00:00Z",
            "size": self.size_bytes,
            "digest": "",
            "details": {
                "format": "gguf" if self.kind == KIND_LLAMA_SERVER else self.kind,
                "family": self.family or self.tag.split(":")[0],
                "parameter_size": self.tag.split(":")[-1].upper(),
                "quantization_level": self.quantization,
            },
        }


def _resolve_ollama_blob(name: str, variant: str) -> Optional[Path]:
    """Read an ollama manifest and return the GGUF blob path."""
    manifest = MANIFESTS_ROOT / name / variant
    if not manifest.is_file():
        return None
    try:
        data = json.loads(manifest.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    for layer in data.get("layers", []):
        if layer.get("mediaType") == "application/vnd.ollama.image.model":
            digest = layer["digest"].replace("sha256:", "sha256-")
            return BLOBS_ROOT / digest
    return None


def _default_specs() -> Dict[str, ModelSpec]:
    """Discover every model under the ollama blob store.

    Discovered models get `DEFAULT_CTX_SIZE`; a manifest says nothing about
    what context window is affordable on the card in front of it. Per-tag
    sizes belong in the config file's `ctx_overrides` block.
    """
    specs: Dict[str, ModelSpec] = {}
    if not MANIFESTS_ROOT.is_dir():
        return specs

    for name_dir in sorted(MANIFESTS_ROOT.iterdir()):
        if not name_dir.is_dir():
            continue
        name = name_dir.name
        for variant_file in sorted(name_dir.iterdir()):
            if not variant_file.is_file():
                continue
            variant = variant_file.name
            blob = _resolve_ollama_blob(name, variant)
            if blob is None or not blob.is_file():
                continue
            tag = f"{name}:{variant}"
            specs[tag] = ModelSpec(
                tag=tag,
                gguf_path=blob,
                ctx_size=DEFAULT_CTX_SIZE,
                is_embedding=name.startswith("nomic-embed"),
                family=name,
            )
            # ollama treats "<name>:latest" and bare "<name>" as the same tag.
            if variant == "latest":
                specs[name] = specs[tag]
    return specs


_FILENAME_TAG_RE = re.compile(r"^(.+?)[-_.](\d+(?:\.\d+)?[bB])(?:[-_.](.+))?$")


def _infer_tag_from_filename(stem: str) -> str:
    """Best-effort: 'Qwen2.5-Coder-7B-Instruct-Q4_K_M' -> 'qwen2.5-coder:7b'."""
    low = stem.lower()
    m = _FILENAME_TAG_RE.match(low)
    if m:
        name, size, _rest = m.groups()
        return f"{name.rstrip('-_.')}:{size}"
    return low


def _scan_model_dir(root: Path) -> Dict[str, ModelSpec]:
    """Discover .gguf files in `root` (recursively) and turn them into specs."""
    specs: Dict[str, ModelSpec] = {}
    if not root.is_dir():
        return specs
    for gguf in sorted(root.rglob("*.gguf")):
        tag = _infer_tag_from_filename(gguf.stem)
        if tag in specs:
            continue  # first match wins; YAML override takes precedence later
        specs[tag] = ModelSpec(
            tag=tag,
            gguf_path=gguf,
            ctx_size=DEFAULT_CTX_SIZE,
            family=tag.split(":")[0],
            is_embedding="embed" in gguf.stem.lower(),
        )
    return specs


# The job API kinds that exist. One today: a workflow server's /prompt and
# /history.
JOB_KINDS = ("comfy",)


def _job_fields(tag: str, entry: Dict) -> Optional[Dict]:
    """The render-job fields of one config entry, typed, or None if any is bad.

    A wrong type here is not a field to ignore: a deadline that silently
    reads as "off" is a queue that never flips, and nobody finds out until a
    job has sat for a day. So the entry is refused, naming the model and the
    field, in one line. Only these fields — the rest of the loader keeps its
    own conversions.
    """
    out: Dict = {}

    def bad(field_name: str, why: str) -> None:
        log.error("%s: %s %s — entry skipped", tag, field_name, why)

    jobs = entry.get("jobs")
    if jobs is not None:
        if jobs not in JOB_KINDS:
            bad("jobs", f"must be one of {', '.join(JOB_KINDS)}, got {jobs!r}")
            return None
        if entry.get("kind", KIND_LLAMA_SERVER) != KIND_DOCKER:
            bad("jobs", "needs a docker-kind entry (the workflow server)")
            return None
        if entry.get("private") and not entry.get("allow_uids"):
            bad("jobs", "cannot be set on a private entry without allow_uids (the job API would show every caller its workflows and outputs)")
            return None
        out["jobs"] = jobs
    for name, typ, floor in (
        ("render_start_deadline", float, 0),
        ("render_batch_trigger", int, 1),
        ("llm_latency_bound", float, 0),
    ):
        value = entry.get(name)
        if value is None:
            continue
        if jobs is None:
            bad(name, "is set but jobs is not")
            return None
        # bool is an int to Python and `true` is not a number of seconds.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            bad(name, f"must be a number, got {value!r}")
            return None
        if typ is int and value != int(value):
            bad(name, f"must be a whole number, got {value!r}")
            return None
        if value < floor:
            bad(name, f"must be at least {floor}, got {value!r}")
            return None
        out[name] = typ(value)
    return out


def _access_fields(tag: str, entry: Dict, fronts: Dict[int, str]) -> Optional[Dict]:
    """`allow_uids` and `front_port`, typed, or None if either is bad.

    Refused rather than ignored for the reason `_job_fields` gives: an
    allow list that silently reads as "nobody checks" is a private stack
    open to every local user. `fronts` is the front ports already taken by
    earlier entries.
    """
    out: Dict = {}

    def bad(field_name: str, why: str) -> None:
        log.error("%s: %s %s — entry skipped", tag, field_name, why)

    uids = entry.get("allow_uids")
    if uids is not None:
        if (
            not isinstance(uids, list) or not uids
            or any(isinstance(u, bool) or not isinstance(u, int) or u < 0 for u in uids)
        ):
            bad("allow_uids", f"must be a non-empty list of uids (whole numbers), got {uids!r}")
            return None
        out["allow_uids"] = frozenset(uids)
    front = entry.get("front_port")
    if front is not None:
        if isinstance(front, bool) or not isinstance(front, int) or not 0 < front < 65536:
            bad("front_port", f"must be a port number, got {front!r}")
            return None
        if entry.get("jobs") != "comfy":
            bad("front_port", "needs jobs: comfy (the front turns POST /prompt into a render job)")
            return None
        for other in ("restore_after", "lend_after"):
            # The stack is stopped after every flip back; a timer that brings
            # it back, or holds the card for a client that will never queue on
            # it directly, would undo exactly that.
            if entry.get(other) is not None:
                bad("front_port", f"cannot be set with {other} (the stack runs only while "
                                  f"work is queued for it)")
                return None
        if entry.get("port") is not None and int(entry["port"]) == front:
            bad("front_port", "must differ from port (the stack moves to its own port behind it)")
            return None
        if front in fronts:
            bad("front_port", f"{front} is already the front of {fronts[front]}")
            return None
        out["front_port"] = front
    return out


# Every key a `models:` entry may carry, by the kind that reads it. A key
# outside all of them is refused, not ignored: a misspelt `private:`, or one
# written for newer code and read by older code, would otherwise serve a
# private model to every caller without a word. A key only the other kind
# reads is refused the same way: `restore_after` on a llama-server entry, or
# `gguf` on a docker one, would otherwise look set and do nothing. Add a key
# here when the loader learns to read it.
COMMON_KEYS = frozenset({
    "kind", "ctx", "family", "quantization", "vram_mb", "exclusive", "priority",
    "idle_timeout", "private", "allow_uids",
})
KIND_KEYS = {
    KIND_LLAMA_SERVER: frozenset({
        "gguf", "n_gpu_layers", "extra_args", "embedding", "server_bin",
    }),
    KIND_DOCKER: frozenset({
        "compose_file", "compose_service", "port", "health_path", "served_name",
        "busy_path", "restore_after", "lend_after", "weights_dir", "front_port",
        # render jobs
        "jobs", "render_start_deadline", "render_batch_trigger", "llm_latency_bound",
    }),
}
ENTRY_KEYS = COMMON_KEYS.union(*KIND_KEYS.values())


def _unknown_keys(tag: str, entry: Dict) -> bool:
    """Log and return True if `entry` carries a key the loader does not read."""
    unknown = sorted(str(k) for k in entry if k not in ENTRY_KEYS)
    if unknown:
        log.error(
            "%s: %s %s not a key vramux knows — entry skipped",
            tag, ", ".join(unknown), "is" if len(unknown) == 1 else "are",
        )
    return bool(unknown)


def _other_kind_keys(tag: str, entry: Dict) -> bool:
    """Log and return True if `entry` names no kind vramux knows, or carries a
    key only the other kind reads."""
    kind = entry.get("kind", KIND_LLAMA_SERVER)
    if kind not in KIND_KEYS:
        log.error(
            "%s: kind must be one of %s, got %r — entry skipped",
            tag, ", ".join(KIND_KEYS), kind,
        )
        return True
    foreign = sorted(str(k) for k in entry if k not in COMMON_KEYS | KIND_KEYS[kind])
    if foreign:
        log.error(
            "%s: %s %s not read for a %s entry — entry skipped",
            tag, ", ".join(foreign), "is" if len(foreign) == 1 else "are", kind,
        )
    return bool(foreign)


class ModelRegistry:
    """Loads model specs from YAML config, with discovery from a model dir
    and a final fallback to ollama-blob manifests."""

    def __init__(
        self,
        config_file: Optional[Path] = None,
        model_dir: Optional[Path] = None,
    ) -> None:
        self.config_file = config_file or _default_config_file()
        self.model_dir = model_dir or _default_model_dir()
        self._specs: Dict[str, ModelSpec] = {}
        self.reload()

    def reload(self) -> None:
        # Precedence (later overrides earlier): ollama blobs < model-dir scan < YAML.
        specs = _default_specs()
        specs.update(_scan_model_dir(self.model_dir))
        data: Dict = {}
        yaml_gguf_paths: set = set()
        if self.config_file.is_file():
            try:
                data = yaml.safe_load(self.config_file.read_text()) or {}
            except (OSError, yaml.YAMLError):
                data = {}
            if not isinstance(data, dict):
                data = {}
            # Context sizes for *discovered* models. A manifest or a filename
            # cannot say what window the local card can afford, so that
            # judgement lives in config rather than in this module.
            for tag, ctx in (data.get("ctx_overrides") or {}).items():
                spec = specs.get(tag)
                if spec is not None:
                    spec.ctx_size = int(ctx)
            fronts: Dict[int, str] = {}
            for tag, entry in (data.get("models") or {}).items():
                if _unknown_keys(tag, entry):
                    continue
                kind = entry.get("kind", KIND_LLAMA_SERVER)
                job_fields = _job_fields(tag, entry)
                if job_fields is None:
                    continue
                access = _access_fields(tag, entry, fronts)
                if access is None:
                    continue
                # After the job and access checks, whose messages say more
                # than this one would about the keys they own.
                if _other_kind_keys(tag, entry):
                    continue
                if access.get("front_port") is not None:
                    fronts[access["front_port"]] = tag
                # allow_uids makes an entry private: it names who may see it.
                private = bool(entry.get("private", False)) or "allow_uids" in access
                if kind == KIND_DOCKER:
                    specs[tag] = ModelSpec(
                        tag=tag,
                        kind=KIND_DOCKER,
                        compose_file=Path(entry["compose_file"]).expanduser(),
                        compose_service=entry.get("compose_service"),
                        port=int(entry["port"]),
                        health_path=str(entry.get("health_path", "/health")),
                        served_name_override=entry.get("served_name"),
                        ctx_size=int(entry.get("ctx", DEFAULT_CTX_SIZE)),
                        idle_timeout=(float(entry["idle_timeout"]) if entry.get("idle_timeout") is not None else None),
                        busy_path=(str(entry["busy_path"]) if entry.get("busy_path") else None),
                        restore_after=(float(entry["restore_after"]) if entry.get("restore_after") is not None else None),
                        lend_after=(float(entry["lend_after"]) if entry.get("lend_after") is not None else None),
                        private=private,
                        **access,
                        weights_dir=(Path(entry["weights_dir"]).expanduser() if entry.get("weights_dir") else None),
                        quantization=entry.get("quantization", "unknown"),
                        family=entry.get("family"),
                        vram_mb=(int(entry["vram_mb"]) if entry.get("vram_mb") is not None else None),
                        exclusive=bool(entry.get("exclusive", False)),
                        priority=(int(entry["priority"]) if entry.get("priority") is not None else None),
                        **job_fields,
                    )
                    continue
                gguf = Path(entry["gguf"]).expanduser()
                yaml_gguf_paths.add(str(gguf))
                server_bin = None
                if entry.get("server_bin"):
                    server_bin = Path(entry["server_bin"]).expanduser()
                    if not (server_bin.is_file() and os.access(server_bin, os.X_OK)):
                        # Refused here, naming the model, rather than at the
                        # first request two minutes into somebody's demo.
                        log.error(
                            "%s: server_bin %s is not an executable file — entry skipped",
                            tag, server_bin,
                        )
                        continue
                specs[tag] = ModelSpec(
                    tag=tag,
                    gguf_path=gguf,
                    ctx_size=int(entry.get("ctx", DEFAULT_CTX_SIZE)),
                    n_gpu_layers=(int(entry["n_gpu_layers"]) if entry.get("n_gpu_layers") is not None else None),
                    extra_args=list(entry.get("extra_args", [])),
                    server_bin=server_bin,
                    is_embedding=bool(entry.get("embedding", False)),
                    family=entry.get("family"),
                    vram_mb=(int(entry["vram_mb"]) if entry.get("vram_mb") is not None else None),
                    exclusive=bool(entry.get("exclusive", False)),
                    priority=(int(entry["priority"]) if entry.get("priority") is not None else None),
                    idle_timeout=(float(entry["idle_timeout"]) if entry.get("idle_timeout") is not None else None),
                    quantization=str(entry.get("quantization", ModelSpec.quantization)),
                    private=private,
                    **access,
                )
        # Drop auto-discovered specs whose GGUF is already covered by YAML —
        # keeps the listed-tags clean and avoids ugly filename-derived names.
        if yaml_gguf_paths:
            specs = {
                tag: spec
                for tag, spec in specs.items()
                if not (tag not in (data.get("models") or {})
                        and str(spec.gguf_path) in yaml_gguf_paths)
            }
        self._specs = specs

    def get(self, tag: str) -> Optional[ModelSpec]:
        if tag in self._specs:
            return self._specs[tag]
        # Tolerate "name" without :variant — pick "name:latest" or first match.
        if ":" not in tag:
            cand = self._specs.get(f"{tag}:latest")
            if cand:
                return cand
            for spec_tag, spec in self._specs.items():
                if spec_tag.startswith(f"{tag}:"):
                    return spec
        return None

    def all(self) -> List[ModelSpec]:
        # Deduplicate by gguf_path+ctx — registry intentionally aliases tags
        # (e.g., "qwen3.5:latest" → same blob as "qwen3.5:9b") and we don't
        # want to list each alias separately.
        seen = set()
        out: List[ModelSpec] = []
        for spec in self._specs.values():
            key = spec.identity
            if key in seen:
                continue
            seen.add(key)
            out.append(spec)
        return out

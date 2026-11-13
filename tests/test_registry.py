"""Registry loading: both backend kinds, aliasing, dedup, precedence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from vramux.registry import KIND_DOCKER, KIND_LLAMA_SERVER, ModelRegistry, ModelSpec


def write_yaml(path: Path, models: dict) -> Path:
    path.write_text(yaml.safe_dump({"models": models}))
    return path


def gguf(dirpath: Path, name: str, size: int = 16) -> Path:
    dirpath.mkdir(parents=True, exist_ok=True)
    p = dirpath / name
    p.write_bytes(b"\0" * size)
    return p


# ---- YAML loading ---------------------------------------------------------


def test_loads_both_kinds(isolated_registry, tmp_path):
    blob = gguf(tmp_path / "m", "Qwen3.5-9B-Instruct-Q4_K_M.gguf")
    cfg = write_yaml(tmp_path / "models.yml", {
        "qwen3.5:9b": {"gguf": str(blob), "ctx": 16384, "family": "qwen3.5"},
        "container-model:35b": {
            "kind": "docker",
            "compose_file": str(tmp_path / "docker-compose.yml"),
            "compose_service": "runtime",
            "port": 30000,
            "served_name": "vendor/Some-35B",
            "ctx": 131072,
            "idle_timeout": 3600,
        },
    })
    reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")

    gguf_spec = reg.get("qwen3.5:9b")
    assert gguf_spec.kind == KIND_LLAMA_SERVER
    assert gguf_spec.gguf_path == blob and gguf_spec.ctx_size == 16384
    assert gguf_spec.served_name == "qwen3.5:9b"  # llama-server gets --alias

    doc = reg.get("container-model:35b")
    assert doc.kind == KIND_DOCKER
    assert doc.port == 30000 and doc.compose_service == "runtime"
    assert doc.idle_timeout == 3600.0
    # A docker backend answers to its own baked-in id, not our tag.
    assert doc.served_name == "vendor/Some-35B"


def test_docker_entry_without_served_name_falls_back_to_tag(isolated_registry, tmp_path):
    cfg = write_yaml(tmp_path / "models.yml", {
        "x:1b": {"kind": "docker", "compose_file": str(tmp_path / "c.yml"), "port": 1},
    })
    assert ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope").get("x:1b").served_name == "x:1b"


def test_unreadable_config_does_not_crash_the_registry(isolated_registry, tmp_path):
    cfg = tmp_path / "models.yml"
    cfg.write_text("models: [this is: not: valid")
    reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")
    assert reg.all() == []


def test_missing_config_file_is_fine(isolated_registry, tmp_path):
    reg = ModelRegistry(config_file=tmp_path / "absent.yml", model_dir=tmp_path / "nope")
    assert reg.all() == []


# ---- directory scan and precedence ---------------------------------------


def test_scan_infers_tags_from_filenames(isolated_registry, tmp_path):
    models = tmp_path / "gguf"
    gguf(models, "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf")
    reg = ModelRegistry(config_file=tmp_path / "absent.yml", model_dir=models)
    assert reg.get("qwen2.5-coder:7b") is not None


def test_scan_flags_embedding_models(isolated_registry, tmp_path):
    models = tmp_path / "gguf"
    gguf(models, "nomic-embed-text-v1.5.gguf")
    reg = ModelRegistry(config_file=tmp_path / "absent.yml", model_dir=models)
    assert any(s.is_embedding for s in reg.all())


def test_yaml_overrides_scanned_entry_for_same_tag(isolated_registry, tmp_path):
    models = tmp_path / "gguf"
    blob = gguf(models, "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf")
    cfg = write_yaml(tmp_path / "models.yml", {
        "qwen2.5-coder:7b": {"gguf": str(blob), "ctx": 32768, "n_gpu_layers": 999,
                             "extra_args": ["--flash-attn"]},
    })
    reg = ModelRegistry(config_file=cfg, model_dir=models)
    spec = reg.get("qwen2.5-coder:7b")
    assert spec.ctx_size == 32768
    assert spec.n_gpu_layers == 999
    assert spec.extra_args == ["--flash-attn"]


def test_scanned_alias_for_a_yaml_gguf_is_dropped(isolated_registry, tmp_path):
    """The scan derives an ugly filename tag for a blob the YAML already names
    properly. Listing both would show the same model twice."""
    models = tmp_path / "gguf"
    blob = gguf(models, "Some-Weird-Name-9B-Q4.gguf")
    cfg = write_yaml(tmp_path / "models.yml", {"pretty:9b": {"gguf": str(blob), "ctx": 8192}})
    reg = ModelRegistry(config_file=cfg, model_dir=models)
    tags = [s.tag for s in reg.all()]
    assert tags == ["pretty:9b"]


def test_scan_first_match_wins_for_colliding_tags(isolated_registry, tmp_path):
    models = tmp_path / "gguf"
    gguf(models / "a", "Model-7B-Q4_K_M.gguf")
    gguf(models / "b", "Model-7B-Q8_0.gguf")
    reg = ModelRegistry(config_file=tmp_path / "absent.yml", model_dir=models)
    assert len([s for s in reg.all() if s.tag == "model:7b"]) == 1


# ---- ollama blob discovery ------------------------------------------------


def test_ollama_manifests_are_discovered_and_latest_is_aliased(isolated_registry, tmp_path, monkeypatch):
    reg_mod = isolated_registry
    manifests = tmp_path / "manifests" / "library"
    blobs = tmp_path / "blobs"
    blobs.mkdir(parents=True)
    digest = "sha256:" + "ab" * 32
    (blobs / digest.replace("sha256:", "sha256-")).write_bytes(b"\0" * 8)
    (manifests / "gemma3").mkdir(parents=True)
    (manifests / "gemma3" / "latest").write_text(json.dumps({
        "layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": digest}]
    }))
    monkeypatch.setattr(reg_mod, "MANIFESTS_ROOT", manifests)
    monkeypatch.setattr(reg_mod, "BLOBS_ROOT", blobs)

    reg = ModelRegistry(config_file=tmp_path / "absent.yml", model_dir=tmp_path / "nope")
    assert reg.get("gemma3:latest") is not None
    # ollama treats bare "<name>" and "<name>:latest" as the same tag...
    assert reg.get("gemma3") is reg.get("gemma3:latest")
    # ...and the alias must not be listed as a second model.
    assert [s.tag for s in reg.all()] == ["gemma3:latest"]


def test_manifest_without_a_model_layer_is_skipped(isolated_registry, tmp_path, monkeypatch):
    manifests = tmp_path / "manifests" / "library"
    (manifests / "broken").mkdir(parents=True)
    (manifests / "broken" / "latest").write_text(json.dumps({"layers": [{"mediaType": "other"}]}))
    monkeypatch.setattr(isolated_registry, "MANIFESTS_ROOT", manifests)
    reg = ModelRegistry(config_file=tmp_path / "absent.yml", model_dir=tmp_path / "nope")
    assert reg.all() == []


# ---- lookup ---------------------------------------------------------------


def test_bare_name_resolves_to_a_variant(isolated_registry, tmp_path):
    cfg = write_yaml(tmp_path / "models.yml", {"qwen3.5:9b": {"gguf": str(gguf(tmp_path / "m", "a.gguf"))}})
    reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")
    assert reg.get("qwen3.5").tag == "qwen3.5:9b"


def test_unknown_tag_returns_none(isolated_registry, tmp_path):
    reg = ModelRegistry(config_file=tmp_path / "absent.yml", model_dir=tmp_path / "nope")
    assert reg.get("nope:1b") is None


# ---- dedup identity -------------------------------------------------------


def test_same_blob_at_different_ctx_are_distinct_models(isolated_registry, tmp_path):
    blob = gguf(tmp_path / "m", "a.gguf")
    cfg = write_yaml(tmp_path / "models.yml", {
        "q:9b": {"gguf": str(blob), "ctx": 16384},
        "q:9b-96k": {"gguf": str(blob), "ctx": 98304},
    })
    reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")
    assert len(reg.all()) == 2


def test_docker_identity_does_not_collide_with_gguf_identity():
    a = ModelSpec(tag="a", gguf_path=None, ctx_size=8192)
    b = ModelSpec(tag="b", kind=KIND_DOCKER, compose_file=None, compose_service=None, ctx_size=8192)
    assert a.identity != b.identity


# ---- tag entry shape ------------------------------------------------------


def test_tag_entry_reports_size_and_format_per_kind(isolated_registry, tmp_path):
    blob = gguf(tmp_path / "m", "a.gguf", size=1234)
    weights = tmp_path / "w"
    weights.mkdir()
    (weights / "model.safetensors").write_bytes(b"\0" * 99)
    cfg = write_yaml(tmp_path / "models.yml", {
        "q:9b": {"gguf": str(blob), "family": "qwen"},
        "d:35b": {"kind": "docker", "compose_file": str(tmp_path / "c.yml"), "port": 1,
                  "weights_dir": str(weights), "quantization": "vendor-2bit"},
    })
    reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")
    entries = {s.tag: s.to_ollama_tag_entry() for s in reg.all()}
    assert entries["q:9b"]["size"] == 1234
    assert entries["q:9b"]["details"]["format"] == "gguf"
    # A docker model has no single blob to stat; size comes from the weights dir.
    assert entries["d:35b"]["size"] == 99
    assert entries["d:35b"]["details"]["format"] == "docker"
    assert entries["d:35b"]["details"]["quantization_level"] == "vendor-2bit"


def test_size_is_zero_when_weights_are_absent():
    assert ModelSpec(tag="x", gguf_path=Path("/nonexistent/x.gguf")).size_bytes == 0
    assert ModelSpec(tag="x").size_bytes == 0


# ---- render-job fields ----------------------------------------------------


def _stack(tmp_path, **fields):
    return {
        "kind": "docker", "compose_file": str(tmp_path / "c.yml"),
        "port": 8188, "exclusive": True, **fields,
    }


def test_render_job_fields_are_typed(isolated_registry, tmp_path):
    cfg = write_yaml(tmp_path / "models.yml", {"img:1": _stack(
        tmp_path, jobs="comfy", render_start_deadline=300,
        render_batch_trigger=3, llm_latency_bound=45.5,
    )})
    s = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope").get("img:1")
    assert s.jobs == "comfy"
    assert s.render_start_deadline == 300.0 and isinstance(s.render_start_deadline, float)
    assert s.render_batch_trigger == 3 and isinstance(s.render_batch_trigger, int)
    assert s.llm_latency_bound == 45.5


def test_render_bounds_default_to_off(isolated_registry, tmp_path):
    cfg = write_yaml(tmp_path / "models.yml", {"img:1": _stack(tmp_path, jobs="comfy")})
    s = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope").get("img:1")
    assert (s.render_start_deadline, s.render_batch_trigger, s.llm_latency_bound) == (
        None, None, None,
    )


@pytest.mark.parametrize("fields, needle", [
    ({"jobs": "comfy", "render_start_deadline": "soon"}, "render_start_deadline must be a number"),
    ({"jobs": "comfy", "render_start_deadline": -1}, "render_start_deadline must be at least 0"),
    ({"jobs": "comfy", "render_batch_trigger": 0}, "render_batch_trigger must be at least 1"),
    ({"jobs": "comfy", "render_batch_trigger": 2.5}, "render_batch_trigger must be a whole number"),
    ({"jobs": "comfy", "llm_latency_bound": True}, "llm_latency_bound must be a number"),
    ({"jobs": "a1111"}, "jobs must be one of comfy"),
    ({"render_batch_trigger": 3}, "render_batch_trigger is set but jobs is not"),
    ({"jobs": "comfy", "private": True}, "jobs cannot be set on a private entry"),
])
def test_a_bad_render_field_rejects_the_model_by_name(
    isolated_registry, tmp_path, caplog, fields, needle,
):
    cfg = write_yaml(tmp_path / "models.yml", {
        "img:1": _stack(tmp_path, **fields),
        "other:1": _stack(tmp_path),
    })
    with caplog.at_level("ERROR", logger="vramux.registry"):
        reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")
    assert reg.get("img:1") is None, "a bad field refuses the entry, it is not ignored"
    assert reg.get("other:1") is not None
    [record] = [r for r in caplog.records if r.levelname == "ERROR"]
    assert record.getMessage().startswith("img:1: ") and needle in record.getMessage()


def test_jobs_on_a_llama_server_entry_is_refused(isolated_registry, tmp_path, caplog):
    blob = gguf(tmp_path / "m", "a.gguf")
    cfg = write_yaml(tmp_path / "models.yml", {"a:1": {"gguf": str(blob), "jobs": "comfy"}})
    with caplog.at_level("ERROR", logger="vramux.registry"):
        reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")
    assert reg.get("a:1") is None
    assert "a:1: jobs needs a docker-kind entry" in caplog.text


def test_private_is_read_and_defaults_off(isolated_registry, tmp_path):
    cfg = write_yaml(tmp_path / "models.yml", {
        "mine:1": _stack(tmp_path, private=True),
        "shared:1": _stack(tmp_path),
    })
    reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")
    assert reg.get("mine:1").private is True
    assert reg.get("shared:1").private is False


# ---- allow_uids and front_port ------------------------------------------------


@pytest.mark.parametrize("fields, needle", [
    ({"allow_uids": []}, "allow_uids must be a non-empty list"),
    ({"allow_uids": 1000}, "allow_uids must be a non-empty list"),
    ({"allow_uids": [1000, "root"]}, "allow_uids must be a non-empty list"),
    ({"allow_uids": [True]}, "allow_uids must be a non-empty list"),
    ({"allow_uids": [-1]}, "allow_uids must be a non-empty list"),
    ({"front_port": 8190}, "front_port needs jobs: comfy"),
    ({"jobs": "comfy", "front_port": "8190"}, "front_port must be a port number"),
    ({"jobs": "comfy", "front_port": 70000}, "front_port must be a port number"),
    ({"jobs": "comfy", "front_port": 8188}, "front_port must differ from port"),
    ({"jobs": "comfy", "front_port": 8190, "restore_after": 60}, "cannot be set with restore_after"),
    ({"jobs": "comfy", "front_port": 8190, "lend_after": 60}, "cannot be set with lend_after"),
    # The front needs jobs, and jobs on a private entry need allow_uids: a
    # private front open to every local user cannot be configured.
    ({"jobs": "comfy", "front_port": 8190, "private": True},
     "jobs cannot be set on a private entry without allow_uids"),
])
def test_a_bad_access_field_rejects_the_model_by_name(
    isolated_registry, tmp_path, caplog, fields, needle,
):
    cfg = write_yaml(tmp_path / "models.yml", {
        "img:1": _stack(tmp_path, **fields),
        "other:1": _stack(tmp_path),
    })
    with caplog.at_level("ERROR", logger="vramux.registry"):
        reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")
    assert reg.get("img:1") is None, "a bad field refuses the entry, it is not ignored"
    assert reg.get("other:1") is not None
    [record] = [r for r in caplog.records if r.levelname == "ERROR"]
    assert record.getMessage().startswith("img:1: ") and needle in record.getMessage()


def test_two_entries_cannot_share_a_front_port(isolated_registry, tmp_path, caplog):
    cfg = write_yaml(tmp_path / "models.yml", {
        "a:1": _stack(tmp_path, jobs="comfy", front_port=8190),
        "b:1": _stack(tmp_path, jobs="comfy", front_port=8190, port=8189),
    })
    with caplog.at_level("ERROR", logger="vramux.registry"):
        reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")
    assert reg.get("a:1").front_port == 8190
    assert reg.get("b:1") is None
    assert "b:1: front_port 8190 is already the front of a:1" in caplog.text


def test_allow_uids_makes_an_entry_private_and_lets_it_take_jobs(isolated_registry, tmp_path):
    blob = gguf(tmp_path / "m", "a.gguf")
    cfg = write_yaml(tmp_path / "models.yml", {
        "img:1": _stack(tmp_path, jobs="comfy", front_port=8190, allow_uids=[0, 1000]),
        "also:1": _stack(tmp_path, jobs="comfy", private=True, allow_uids=[1000], port=8191),
        "chat:1": {"gguf": str(blob), "allow_uids": [1001]},
    })
    reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")
    img = reg.get("img:1")
    assert img.private and img.allow_uids == frozenset({0, 1000})
    assert img.jobs == "comfy" and img.front_port == 8190
    assert reg.get("also:1").jobs == "comfy"
    assert reg.get("chat:1").private and reg.get("chat:1").allow_uids == frozenset({1001})


# ---- unknown keys ---------------------------------------------------------


@pytest.mark.parametrize("kind", ["llama-server", "docker"])
def test_an_unknown_key_refuses_the_entry_by_model_and_key(
    isolated_registry, tmp_path, caplog, kind,
):
    # A misspelt `private:` read as nothing at all is a private model served
    # to everyone; so is a key added by newer code, read by older code.
    blob = gguf(tmp_path / "m", "a.gguf")
    entry = _stack(tmp_path) if kind == "docker" else {"gguf": str(blob)}
    cfg = write_yaml(tmp_path / "models.yml", {
        "mine:1": {**entry, "privat": True},
        "other:1": dict(entry),
    })
    with caplog.at_level("ERROR", logger="vramux.registry"):
        reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")
    assert reg.get("mine:1") is None, "an unknown key refuses the entry, it is not ignored"
    assert reg.get("other:1") is not None
    [record] = [r for r in caplog.records if r.levelname == "ERROR"]
    assert record.getMessage().startswith("mine:1: ")
    assert "privat" in record.getMessage()


def test_the_example_config_has_no_unknown_keys(isolated_registry, tmp_path, caplog):
    example = Path(__file__).resolve().parent.parent / "models.example.yml"
    with caplog.at_level("ERROR", logger="vramux.registry"):
        reg = ModelRegistry(config_file=example, model_dir=tmp_path / "nope")
    assert not [r for r in caplog.records if "not a key vramux knows" in r.getMessage()]
    tags = set(yaml.safe_load(example.read_text())["models"])
    assert all(reg.get(t) is not None for t in tags)


# ---- keys of the other kind -----------------------------------------------


def test_a_llama_server_entry_reads_idle_timeout_and_quantization(isolated_registry, tmp_path):
    # Both are set on llama-server entries in real configs: a vision model that
    # should leave the card sooner than the default, a quant named for /api/tags.
    blob = gguf(tmp_path / "m", "a.gguf")
    cfg = write_yaml(tmp_path / "models.yml", {
        "vl:4b": {"gguf": str(blob), "idle_timeout": 120, "quantization": "Q8_0"},
        "plain:1": {"gguf": str(blob), "ctx": 2048},
    })
    reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")
    vl = reg.get("vl:4b")
    assert vl.idle_timeout == 120.0
    assert vl.quantization == "Q8_0"
    assert vl.to_ollama_tag_entry()["details"]["quantization_level"] == "Q8_0"
    plain = reg.get("plain:1")
    assert plain.idle_timeout is None and plain.quantization == ModelSpec.quantization


@pytest.mark.parametrize("key,value", [
    ("port", 9000),
    ("compose_file", "/srv/x/compose.yml"),
    ("compose_service", "x"),
    ("restore_after", 60),
    ("lend_after", 60),
    ("busy_path", "/queue"),
    ("health_path", "/ready"),
    ("served_name", "x"),
    ("weights_dir", "/srv/x"),
])
def test_a_docker_key_on_a_llama_server_entry_is_refused(
    isolated_registry, tmp_path, caplog, key, value,
):
    blob = gguf(tmp_path / "m", "a.gguf")
    cfg = write_yaml(tmp_path / "models.yml", {
        "mine:1": {"gguf": str(blob), key: value},
        "other:1": {"gguf": str(blob)},
    })
    with caplog.at_level("ERROR", logger="vramux.registry"):
        reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")
    assert reg.get("mine:1") is None, f"{key} looks set on a llama-server entry and does nothing"
    assert reg.get("other:1") is not None
    [record] = [r for r in caplog.records if r.levelname == "ERROR"]
    assert record.getMessage() == f"mine:1: {key} is not read for a llama-server entry — entry skipped"


@pytest.mark.parametrize("key,value", [
    ("gguf", "/srv/a.gguf"),
    ("n_gpu_layers", 99),
    ("extra_args", ["--flash-attn"]),
    ("embedding", True),
])
def test_a_llama_server_key_on_a_docker_entry_is_refused(
    isolated_registry, tmp_path, caplog, key, value,
):
    cfg = write_yaml(tmp_path / "models.yml", {
        "mine:1": {**_stack(tmp_path), key: value},
        "other:1": _stack(tmp_path),
    })
    with caplog.at_level("ERROR", logger="vramux.registry"):
        reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")
    assert reg.get("mine:1") is None
    assert reg.get("other:1") is not None
    [record] = [r for r in caplog.records if r.levelname == "ERROR"]
    assert record.getMessage() == f"mine:1: {key} is not read for a docker entry — entry skipped"


def test_an_unknown_kind_is_refused_by_name(isolated_registry, tmp_path, caplog):
    cfg = write_yaml(tmp_path / "models.yml", {
        "mine:1": {**_stack(tmp_path), "kind": "dokcer"},
    })
    with caplog.at_level("ERROR", logger="vramux.registry"):
        reg = ModelRegistry(config_file=cfg, model_dir=tmp_path / "nope")
    assert reg.get("mine:1") is None
    assert "mine:1: kind must be one of llama-server, docker, got 'dokcer'" in caplog.text

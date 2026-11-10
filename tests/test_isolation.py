"""The suite never touches the machine it runs on.

It is run from the checkout vramux serves from, beside a live `models.yml`
whose `docker` entries are real stacks. These tests hold the line that
conftest draws: no test sees that file, and no test can reach real docker.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from vramux.registry import ModelRegistry
from vramux.residency import ResidencyArbiter
from vramux.router import make_app

from conftest import docker_calls

CHECKOUT = Path(__file__).resolve().parent.parent


def test_a_bare_registry_reads_no_config_from_the_checkout():
    config = ModelRegistry().config_file.resolve()
    assert CHECKOUT not in config.parents, config
    assert not config.exists()


def test_the_working_directory_is_not_the_checkout():
    assert Path.cwd().resolve() != CHECKOUT


def test_docker_on_path_is_the_shim(no_live_config):
    found = shutil.which("docker")
    assert found is not None
    assert Path(found).parent == no_live_config.parent / "bin"


async def test_startup_with_a_docker_model_stops_nothing_real(no_live_config, tmp_path):
    """The shape of the original accident: an app started over a config with a
    docker entry reconciles it at startup. Here that lands on the shim."""
    cfg = tmp_path / "with-docker.yml"
    cfg.write_text(
        "models:\n"
        "  stack:latest:\n"
        "    kind: docker\n"
        f"    compose_file: {tmp_path / 'compose.yml'}\n"
        "    compose_service: stack\n"
        "    port: 1\n"
    )
    registry = ModelRegistry(config_file=cfg)
    client = TestClient(TestServer(make_app(registry, ResidencyArbiter(observer=None), None)))
    await client.start_server()
    await client.close()

    calls = docker_calls(no_live_config)
    assert calls and calls[0].startswith("compose -f ")
    # The shim did its job; clear the log so the guard does not fail this test.
    os.remove(no_live_config)


def test_no_test_can_reach_the_socket_files_of_the_machine_it_runs_on():
    # vramux and a front answer each other on socket files under the user's
    # runtime directory. Under the suite that directory is the test's own,
    # so nothing here binds, replaces or connects to a live one.
    from vramux import private

    run = private.run_dir().resolve()
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime:
        assert Path(runtime).resolve() not in run.parents, run
    assert CHECKOUT not in run.parents
    assert private.own_socket(11434).parent == private.run_dir()
    assert len(str(private.front_socket(65535))) < 100, "short enough to be a socket's path"

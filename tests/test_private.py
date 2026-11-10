"""The directory vramux and a front keep their socket files in, and what
makes a file in it one of theirs."""

from __future__ import annotations

import os
import socket
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from vramux import private
from vramux.__main__ import _socket_for_fronts

from conftest import short_dir


@pytest.fixture
def run(monkeypatch):
    """A place to make run directories in, with nothing cached about it."""
    base = short_dir()
    private._parents_safe.cache_clear()
    yield base
    private._parents_safe.cache_clear()


def _listen(path: Path) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(str(path))
    sock.listen(1)
    return sock


def test_the_directory_is_made_closed_and_one_left_open_is_closed(run, monkeypatch):
    monkeypatch.setenv("VRAMUX_RUN_DIR", str(run / "made"))
    made = private.ensure_run_dir()
    assert stat.S_IMODE(made.stat().st_mode) == 0o700
    opened = run / "open"
    opened.mkdir(mode=0o755)
    os.chmod(opened, 0o755)
    (opened / "ours.sock").touch()
    monkeypatch.setenv("VRAMUX_RUN_DIR", str(opened))
    assert stat.S_IMODE(private.ensure_run_dir().stat().st_mode) == 0o700
    assert (opened / "ours.sock").exists(), "what is ours stays"


def test_what_somebody_else_left_in_a_directory_that_stood_open_goes(run, monkeypatch):
    # Nobody but root can make a file another user owns, so the stranger's
    # file is one of ours that the listing says is theirs.
    opened = run / "open"
    opened.mkdir(mode=0o777)
    os.chmod(opened, 0o777)
    planted, kept = opened / "front-8188.sock", opened / "vramux-11434.sock"
    planted.touch()
    kept.touch()
    real = os.scandir

    def scandir(path):
        for entry in real(path):
            theirs = entry.name == planted.name
            yield SimpleNamespace(
                name=entry.name, path=entry.path,
                stat=lambda follow_symlinks=True, theirs=theirs: SimpleNamespace(
                    st_uid=os.getuid() + (1 if theirs else 0)))

    monkeypatch.setenv("VRAMUX_RUN_DIR", str(opened))
    with monkeypatch.context() as listing:
        listing.setattr(private.os, "scandir", scandir)
        private.ensure_run_dir()
    assert not planted.exists() and kept.exists()


def test_a_directory_that_is_not_this_users_or_not_a_directory_is_refused(run, monkeypatch):
    real = run / "real"
    real.mkdir(mode=0o700)
    link = run / "link"
    link.symlink_to(real)
    monkeypatch.setenv("VRAMUX_RUN_DIR", str(link))
    with pytest.raises(NotADirectoryError):
        private.ensure_run_dir()
    monkeypatch.setenv("VRAMUX_RUN_DIR", str(real))
    private.ensure_run_dir()
    monkeypatch.setattr(private.os, "getuid", lambda: os.geteuid() + 1)
    with pytest.raises(PermissionError, match="belongs to uid"):
        private.ensure_run_dir()


def test_a_directory_others_could_put_another_in_the_place_of_is_refused(run, monkeypatch):
    # Anybody who can write to what is above it can move it aside and stand
    # their own there. A sticky directory is the exception: nobody renames
    # what is not theirs in one.
    shared = run / "shared"
    shared.mkdir()
    os.chmod(shared, 0o777)
    monkeypatch.setenv("VRAMUX_RUN_DIR", str(shared / "vramux"))
    with pytest.raises(PermissionError, match="writable by others"):
        private.ensure_run_dir()
    assert not private.ours(shared / "vramux" / "front-8188.sock")
    os.chmod(shared, 0o1777)
    private._parents_safe.cache_clear()
    assert private.ensure_run_dir() == shared / "vramux"


def test_only_this_users_socket_in_a_closed_directory_is_one_to_connect_to(run, monkeypatch):
    monkeypatch.setenv("VRAMUX_RUN_DIR", str(run / "vramux"))
    made = private.ensure_run_dir()
    path = made / "front-8188.sock"
    assert not private.ours(path), "nothing there"
    path.touch()
    assert not private.ours(path), "a file is not a socket"
    path.unlink()
    listening = _listen(path)
    try:
        assert private.ours(path) and private.answering(path)
        link = made / "front-8189.sock"
        link.symlink_to(path)
        assert not private.ours(link), "a link to one is not one"
        os.chmod(made, 0o755)
        assert not private.ours(path), "others can get in"
        os.chmod(made, 0o700)
        monkeypatch.setattr(private.os, "getuid", lambda: os.geteuid() + 1)
        assert not private.ours(path), "somebody else's"
    finally:
        listening.close()
    monkeypatch.undo()
    assert not private.answering(path), "a file nobody listens on answers nothing"


def test_a_path_too_long_for_a_socket_file_is_said_and_vramux_serves_without_one(
        run, monkeypatch, caplog):
    assert private.fits("/run/user/1000/vramux/front-65535.sock")
    long = run / ("d" * 120)
    monkeypatch.setenv("VRAMUX_RUN_DIR", str(long))
    assert not private.fits(private.own_socket(11434))
    # Not a reason to serve nothing: the port works as ever without it.
    assert _socket_for_fronts(11434) is None
    assert "too long a path" in caplog.text
    monkeypatch.setenv("VRAMUX_RUN_DIR", str(run / "ok"))
    assert _socket_for_fronts(11434) == str(run / "ok" / "vramux-11434.sock")

"""The socket files vramux and a front reach each other on.

vramux and a front are two processes of one user, and each has to believe
the other about things no stranger may say. The front tells vramux which
local user each of its clients is. vramux hands the front a tenant's prompts
on their way to the stack, and takes back what the stack made of them.

A TCP port on loopback cannot carry that. Anybody may connect to one, and
anybody may listen on one that happens to be free: a front that is down for
a restart leaves its port to the first local user who binds it, and whatever
vramux then sent there would be theirs.

So neither uses a port for it. Each listens on a socket file in a directory
only their user can enter, and what arrives on that file came from that user
and what is sent to it reaches that user. The filesystem says so; nothing is
looked up and nobody's word is taken. The TCP ports stay what they were, for
clients, where a caller is whoever owns the connecting socket and no header
is believed.

The directory is `vramux/` under `$XDG_RUNTIME_DIR` (else under the XDG state
dir), or `VRAMUX_RUN_DIR`. Each file is named for the port its owner serves,
so a second vramux on another port, or another front, has its own.
"""

from __future__ import annotations

import logging
import os
import socket
import stat
from functools import lru_cache
from pathlib import Path

log = logging.getLogger("vramux.private")

# The longest path a socket file may have, in bytes (sun_path, less its NUL).
PATH_MAX = 107


def run_dir() -> Path:
    override = os.environ.get("VRAMUX_RUN_DIR")
    if override:
        return Path(override).expanduser()
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime:
        return Path(runtime) / "vramux"
    state = os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state")
    return Path(state) / "vramux" / "run"


@lru_cache(maxsize=None)
def _parents_safe(directory: str) -> None:
    """Refuse a directory somebody else could put another in the place of.

    Every directory above it must belong to root or to this user, and be
    writable by nobody else — or be sticky, where nobody can rename what is
    not theirs. Otherwise whoever can write to one of them can move ours
    aside and stand their own in its place, socket files and all. Checked
    once per directory: what is above it does not change hands.
    """
    uid = os.getuid()
    for parent in Path(os.path.realpath(directory)).parents:
        found = os.stat(parent)
        if found.st_uid not in (0, uid):
            raise PermissionError(
                f"{parent} belongs to uid {found.st_uid}, who could put another "
                f"directory in the place of {directory}")
        if found.st_mode & 0o022 and not found.st_mode & stat.S_ISVTX:
            raise PermissionError(
                f"{parent} is writable by others, any of whom could put another "
                f"directory in the place of {directory}")


def _closed_dir(path) -> os.stat_result:
    """`path` as it is, which must be a directory of this user's — itself,
    not a link to one. Raises OSError otherwise."""
    found = os.lstat(path)
    if not stat.S_ISDIR(found.st_mode):
        raise NotADirectoryError(f"{path} is not a directory (a link to one will not do)")
    if found.st_uid != os.getuid():
        raise PermissionError(f"{path} belongs to uid {found.st_uid}, not to this user")
    return found


def ensure_run_dir() -> Path:
    """The directory, made if need be, ours and closed to everybody else.
    Raises OSError when it cannot be both: a socket file somebody else can
    reach, or replace, is worse than none."""
    path = run_dir()
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    found = _closed_dir(path)
    _parents_safe(str(path))
    if stat.S_IMODE(found.st_mode) != 0o700:
        os.chmod(path, 0o700)
        # It stood open until now, so what is in it that is not ours was put
        # there by somebody else, to be found: it goes.
        for entry in os.scandir(path):
            if entry.stat(follow_symlinks=False).st_uid != os.getuid():
                log.warning("%s was open to other users; removing %s, which is not ours",
                            path, entry.name)
                os.unlink(entry.path)
    return path


def ours(path) -> bool:
    """Whether `path` is a socket file of this user's, in a directory of
    this user's that nobody else can enter or replace: the only kind worth
    connecting to. A missing file, a link, or anything of another user's is
    not, and reads as nothing listening."""
    try:
        directory = os.path.dirname(str(path))
        if stat.S_IMODE(_closed_dir(directory).st_mode) != 0o700:
            return False
        _parents_safe(directory)
        found = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISSOCK(found.st_mode) and found.st_uid == os.getuid()


def fits(path) -> bool:
    """Whether a path is short enough to be a socket file's."""
    return len(os.fsencode(str(path))) <= PATH_MAX


def own_socket(port: int) -> Path:
    """Where the vramux that serves TCP `port` also listens, for its fronts."""
    return run_dir() / f"vramux-{port}.sock"


def front_socket(front_port: int) -> Path:
    """Where the front of the entry with `front_port` listens, for vramux."""
    return run_dir() / f"front-{front_port}.sock"


def private(request) -> bool:
    """Whether a request arrived on a socket file rather than a port: from a
    process of the user this one runs as, and from nobody else."""
    transport = getattr(request, "transport", None)
    sock = transport.get_extra_info("socket") if transport is not None else None
    return sock is not None and getattr(sock, "family", None) == socket.AF_UNIX


def answering(path: Path) -> bool:
    """Whether something is listening on a socket file. Asked before taking
    a path over: a stale file is replaced, one a live process answers on is
    left to it."""
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(1.0)
    try:
        probe.connect(str(path))
        return True
    except OSError:
        return False
    finally:
        probe.close()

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

import os
import socket
import stat
from pathlib import Path


def run_dir() -> Path:
    override = os.environ.get("VRAMUX_RUN_DIR")
    if override:
        return Path(override).expanduser()
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime:
        return Path(runtime) / "vramux"
    state = os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state")
    return Path(state) / "vramux" / "run"


def ensure_run_dir() -> Path:
    """The directory, made if need be, ours and closed to everybody else.
    Raises OSError when it cannot be both: a socket file somebody else can
    reach, or replace, is worse than none."""
    path = run_dir()
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    found = path.stat()
    if found.st_uid != os.getuid():
        raise PermissionError(f"{path} belongs to uid {found.st_uid}, not to this user")
    if stat.S_IMODE(found.st_mode) != 0o700:
        os.chmod(path, 0o700)
    return path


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

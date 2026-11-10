"""Which local user is on the other end of a loopback connection.

vramux has no authentication and listens on loopback, so the only identity a
caller has is the one the kernel already keeps: every TCP socket in
`/proc/net/tcp` (and `tcp6`) is listed with the uid that owns it. A request's
peer address and port name the *client's* socket, whose row reads
local = the peer, remote = the address vramux accepted it on; that row's uid
is the caller.

Nothing here decides anything. `PeerUids.uid_of` answers a uid or None, and
the router compares it with an entry's `allow_uids`. None — not found, a
table that cannot be read, a caller in another network namespace — is refused
there, never guessed at.

One kind of caller is told apart another way: a front, which accepts its
clients on its own port and so is the only process that can see who they
are. It reaches vramux on vramux's socket file (`private.py`), not on the
port, and names each client there in `X-Vramux-For-Uid`. On the port that
header means nothing, whoever sends it.

The reader is injectable so a test can hand it a table without a kernel.
"""

from __future__ import annotations

import ipaddress
import logging
import pwd
from pathlib import Path
from typing import Callable, Iterator, Optional, Tuple

log = logging.getLogger("vramux.peers")

TABLES = ("/proc/net/tcp", "/proc/net/tcp6")

# TCP states a live client socket cannot be in: TIME_WAIT rows belong to a
# connection that is over (and read as uid 0), LISTEN rows to a server.
_NOT_LIVE = {"06", "0A"}

Address = Tuple[object, int]

# How a front names the user it forwards for, on vramux's socket file: a uid,
# or anything else ("unknown") for a caller it could not find.
FOR_UID = "X-Vramux-For-Uid"


def _read(path: str) -> str:
    return Path(path).read_text()


def _ip(value: str):
    """An address as the request reports it, normalised for comparison."""
    ip = ipaddress.ip_address(value.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def _hex_address(text: str) -> Address:
    """`0100007F:1F90` → (127.0.0.1, 8080). The kernel prints each 32-bit word
    of the address in host order, which on every machine this runs on is
    little-endian, so each word's bytes are reversed."""
    addr, port = text.split(":")
    raw = bytes.fromhex(addr)
    raw = b"".join(raw[i:i + 4][::-1] for i in range(0, len(raw), 4))
    ip = ipaddress.ip_address(raw)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip, int(port, 16)


def parse_table(text: str) -> Iterator[Tuple[Address, Address, str, int]]:
    """(local, remote, state, uid) of every row of a /proc/net/tcp table."""
    for line in text.splitlines()[1:]:
        cols = line.split()
        if len(cols) < 8:
            continue
        try:
            yield _hex_address(cols[1]), _hex_address(cols[2]), cols[3], int(cols[7])
        except ValueError:
            continue


class PeerUids:
    """Looks a request's caller up in the kernel's socket tables."""

    def __init__(self, reader: Callable[[str], str] = _read) -> None:
        self._reader = reader

    def lookup(self, peer: Tuple[str, int], local: Tuple[str, int]) -> Optional[int]:
        """The uid owning the socket at `peer` connected to `local`, or None."""
        try:
            want_local = (_ip(peer[0]), int(peer[1]))
            want_remote = (_ip(local[0]), int(local[1]))
        except (TypeError, ValueError, IndexError):
            return None
        for path in TABLES:
            try:
                text = self._reader(path)
            except OSError:
                continue
            for row_local, row_remote, state, uid in parse_table(text):
                if state in _NOT_LIVE:
                    continue
                if row_local == want_local and row_remote == want_remote:
                    return uid
        return None

    def uid_of(self, request) -> Optional[int]:
        """The uid owning the socket a request arrived from, or None. Cached
        on the request."""
        try:
            return request["vramux_uid"]
        except (KeyError, TypeError):
            pass
        uid = None
        transport = getattr(request, "transport", None)
        if transport is not None:
            peer = transport.get_extra_info("peername")
            local = transport.get_extra_info("sockname")
            if peer and local:
                uid = self.lookup(tuple(peer[:2]), tuple(local[:2]))
        if uid is None:
            log.debug("no uid found for a caller at %s", transport and transport.get_extra_info("peername"))
        try:
            request["vramux_uid"] = uid
        except TypeError:
            pass
        return uid


def named_uid(value: str) -> Optional[int]:
    """The uid a front names, or None when it names none."""
    value = value.strip()
    # A uid is thirty-two bits: ten digits at most.
    return int(value) if value.isascii() and value.isdigit() and len(value) <= 10 else None


def name_uid(uid: Optional[int]) -> str:
    """A uid as a front is named it, or names it: `named_uid` reads it back."""
    return "unknown" if uid is None else str(uid)


def describe(uid: Optional[int]) -> str:
    """"uid 1003 (its user name)", "uid 1003" with no such user, or "uid unknown":
    who a log line or the console says sent something."""
    if uid is None:
        return "uid unknown"
    try:
        return f"uid {uid} ({pwd.getpwuid(uid).pw_name})"
    except (KeyError, OverflowError, TypeError):
        return f"uid {uid}"

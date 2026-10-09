"""The caller's uid, read from the kernel's socket tables."""

from __future__ import annotations

import os
import socket

from vramux.peers import PeerUids, parse_table

HEADER = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"


def row(local: str, remote: str, state: str, uid: int) -> str:
    return f"   0: {local} {remote} {state} 00000000:00000000 00:00000000 00000000  {uid}        0 1 1\n"


# 127.0.0.1:40000 -> 127.0.0.1:8188, as the kernel prints it.
V4_CLIENT = row("0100007F:9C40", "0100007F:1FFC", "01", 1001)
V4_SERVER = row("0100007F:1FFC", "0100007F:9C40", "01", 1000)


def test_a_v4_row_parses_to_addresses_and_uid():
    rows = list(parse_table(HEADER + V4_CLIENT))
    (local, remote, state, uid), = rows
    assert (str(local[0]), local[1]) == ("127.0.0.1", 40000)
    assert (str(remote[0]), remote[1]) == ("127.0.0.1", 8188)
    assert state == "01" and uid == 1001


def test_the_client_side_row_is_the_caller_not_the_server_side():
    ids = PeerUids(reader=lambda p: HEADER + V4_SERVER + V4_CLIENT if p.endswith("tcp") else HEADER)
    assert ids.lookup(("127.0.0.1", 40000), ("127.0.0.1", 8188)) == 1001


def test_a_time_wait_row_is_not_a_caller():
    stale = row("0100007F:9C40", "0100007F:1FFC", "06", 0)
    ids = PeerUids(reader=lambda p: HEADER + stale if p.endswith("tcp") else HEADER)
    assert ids.lookup(("127.0.0.1", 40000), ("127.0.0.1", 8188)) is None


def test_v6_loopback_and_v4_mapped_rows_match():
    # ::1 is three zero words and 0x00000001 in host order.
    v6 = row("00000000000000000000000001000000:9C40",
             "00000000000000000000000001000000:1FFC", "01", 1002)
    # ::ffff:127.0.0.1 on a dual-stack socket.
    mapped = row("0000000000000000FFFF00000100007F:9C41",
                 "0000000000000000FFFF00000100007F:1FFC", "01", 1003)
    ids = PeerUids(reader=lambda p: HEADER + (v6 + mapped if p.endswith("tcp6") else ""))
    assert ids.lookup(("::1", 40000), ("::1", 8188)) == 1002
    assert ids.lookup(("127.0.0.1", 40001), ("::ffff:127.0.0.1", 8188)) == 1003


def test_unreadable_tables_and_unknown_peers_are_none():
    def broken(_p):
        raise OSError("no /proc")

    assert PeerUids(reader=broken).lookup(("127.0.0.1", 1), ("127.0.0.1", 2)) is None
    assert PeerUids(reader=lambda p: HEADER).lookup(("127.0.0.1", 1), ("127.0.0.1", 2)) is None
    assert PeerUids(reader=lambda p: HEADER).lookup(("not an ip", 1), ("127.0.0.1", 2)) is None


def test_a_real_loopback_connection_is_owned_by_this_process_uid():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    client = socket.create_connection(server.getsockname())
    accepted, peer = server.accept()
    try:
        assert PeerUids().lookup(peer, accepted.getsockname()) == os.getuid()
    finally:
        for s in (client, accepted, server):
            s.close()

"""An operator dumping a lease: `vramux evict <lease-id|owner>`.

The override for a holder that ignored a yield request. The broker never does
this by itself; the properties here are that it stops the holder, that it only
gives the memory back once nothing is left running, and that it names an
ambiguous owner rather than guessing.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from vramux.lease import InvalidRequest, UnknownLease

from test_lease import FakeObserver, broker, snapshot


async def test_revoke_stops_the_holders_process_and_drops_the_lease():
    b = broker(FakeObserver(snapshot(used=1000)), sweep_interval=60)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        lease = await b.acquire(mb=2000, owner="styled-draft", pids=[child.pid])
        result = await b.revoke("styled-draft", grace=2)
        child.wait(timeout=5)
        assert result["released"] and result["denied"] == []
        assert child.pid in result["signalled"]
        with pytest.raises(UnknownLease):
            b.get(lease.id)
    finally:
        if child.poll() is None:
            child.kill()


async def test_a_revoked_lease_says_so_on_the_holders_next_heartbeat():
    b = broker(FakeObserver(snapshot(used=1000)), sweep_interval=60)
    lease = await b.acquire(mb=2000, owner="a")
    assert lease.to_json()["revoked"] is False
    lease.revoked = True
    assert (await b.renew(lease.id)).to_json()["revoked"] is True


async def test_a_process_it_may_not_signal_keeps_the_lease(monkeypatch):
    b = broker(FakeObserver(snapshot(used=1000)), sweep_interval=60)
    lease = await b.acquire(mb=2000, owner="theirs", pids=[4242])

    def deny(pid, sig):
        raise PermissionError

    monkeypatch.setattr("vramux.lease.os.kill", deny)
    monkeypatch.setattr("vramux.lease._pid_alive", lambda pid: True)
    result = await b.revoke(lease.id, grace=0)
    assert result["denied"] == [4242] and not result["released"]
    assert b.get(lease.id).revoked


async def test_an_ambiguous_or_unknown_owner_is_named_not_guessed():
    b = broker(FakeObserver(snapshot(used=1000)), sweep_interval=60)
    await b.acquire(mb=1000, owner="same")
    await b.acquire(mb=1000, owner="same")
    with pytest.raises(InvalidRequest):
        await b.revoke("same")
    with pytest.raises(UnknownLease):
        await b.revoke("nobody")


async def test_dump_revokes_every_lease_without_being_told_a_name():
    b = broker(FakeObserver(snapshot(used=1000)), sweep_interval=60)
    kids = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            for _ in range(2)]
    try:
        for i, kid in enumerate(kids):
            await b.acquire(mb=1000, owner=f"anon{i}", pids=[kid.pid])
        results = await b.dump(grace=2)
        assert len(results) == 2 and all(r["released"] for r in results)
        for kid in kids:
            kid.wait(timeout=5)
        assert b.leases == []
    finally:
        for kid in kids:
            if kid.poll() is None:
                kid.kill()

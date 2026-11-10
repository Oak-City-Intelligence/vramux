"""The listeners: one per fronted entry, kept in step with what vramux lists.

vramux's config names the entries that have a front and the port each is
answered on; this process learns both by asking (`GET /gpu/fronts`) and asks
again every few seconds, so an entry added or moved is picked up, a port
that was busy is tried again, and vramux being away for a restart needs
nobody's attention: the ports stay open and say so until it is back.

The same listing names the jobs vramux still keeps for each entry, which is
when the copies kept beside a job it has forgotten are dropped.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Dict, Optional, Tuple

from aiohttp import web

from .core import Away, Core
from .front import Front
from .peers import PeerUids
from .standin import StandIn

log = logging.getLogger("workflow_front.serve")

# How often vramux is asked what it fronts, and how soon it is asked again
# while it is not answering.
SYNC_S = 5.0
AWAY_S = 1.0


class Fronts:
    def __init__(self, core: Core, standin: StandIn, identity: Optional[PeerUids] = None,
                 host: str = "127.0.0.1") -> None:
        self.core = core
        self.standin = standin
        self.identity = identity or PeerUids()
        self.host = host
        self.fronts: Dict[str, Front] = {}
        self._listening: Dict[str, Tuple[int, web.AppRunner]] = {}
        self._refused: set = set()
        self._unloaded_logged = False

    def front(self, tag: str) -> Front:
        if tag not in self.fronts:
            self.fronts[tag] = Front(tag, self.core, self.standin, self.identity)
        return self.fronts[tag]

    async def sync(self) -> None:
        """Ask vramux what it fronts, and listen for exactly that."""
        asked = time.time()
        listing = await self.core.fronts()
        wanted = {
            f["model"]: f for f in listing["fronts"]
            if isinstance(f, dict) and isinstance(f.get("model"), str)
            and isinstance(f.get("port"), int)
        }
        for tag, (port, runner) in list(self._listening.items()):
            if tag not in wanted or wanted[tag]["port"] != port:
                del self._listening[tag]
                await runner.cleanup()
                log.info("%s: no longer fronted on %s:%d", tag, self.host, port)
        loaded = bool(listing.get("jobs_loaded"))
        if not loaded and not self._unloaded_logged:
            # vramux set its job file aside: its jobs are unknown, not gone.
            log.warning("job file was not loaded; keeping every output copy")
        self._unloaded_logged = not loaded
        for tag, view in wanted.items():
            front = self.front(tag)
            front.private = bool(view.get("private"))
            if tag not in self._listening:
                await self._listen(tag, view["port"])
            if loaded and isinstance(view.get("jobs"), list):
                self.standin.sweep(tag, view["jobs"], asked)

    async def _listen(self, tag: str, port: int) -> None:
        """A listener on loopback for one fronted entry. One that cannot
        bind is logged once and tried again: the rest still serve."""
        runner = web.AppRunner(self.front(tag).app(), access_log=None)
        await runner.setup()
        try:
            await web.TCPSite(runner, self.host, port).start()
        except OSError as exc:
            if (tag, port) not in self._refused:
                self._refused.add((tag, port))
                log.error("%s: cannot listen on front port %d: %s", tag, port, exc)
            await runner.cleanup()
            return
        self._refused.discard((tag, port))
        self._listening[tag] = (port, runner)
        log.info("%s: fronted on %s:%d", tag, self.host, port)

    async def run(self) -> None:
        away = False
        while True:
            try:
                await self.sync()
                if away:
                    log.info("vramux is answering again at %s", self.core.base)
                away, delay = False, SYNC_S
            except Away as exc:
                if not away:
                    log.warning("vramux is not answering at %s (%s); asking until it does",
                                self.core.base, exc)
                away, delay = True, AWAY_S
            await asyncio.sleep(delay)

    async def close(self) -> None:
        for _port, runner in self._listening.values():
            await runner.cleanup()
        self._listening.clear()
        for front in self.fronts.values():
            await front.close()
        await self.standin.close()
        await self.core.close()

"""The listeners: two per fronted entry, kept in step with what vramux lists.

vramux's config names the entries that have a front and the port each is
answered on; this process learns both by asking (`GET /gpu/fronts`) and asks
again every few seconds, so an entry added or moved is picked up, a port
that was busy is tried again, and vramux being away for a restart needs
nobody's attention: the ports stay open and say so until it is back.

Each entry is answered in two places. Its port, on loopback, is for clients.
Its socket file (`private.py`) is for vramux, which hands `/m/{tag}/...` on
to it and reaches the stack through it.

The same listing names the jobs vramux still keeps, which is when the copies
kept beside a job it has forgotten are dropped.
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
from .private import answering, ensure_run_dir, front_socket
from .standin import StandIn

log = logging.getLogger("workflow_front.serve")

# How often vramux is asked what it fronts, and how soon it is asked again
# while it is not answering.
SYNC_S = 5.0
AWAY_S = 1.0

# How long a listener being closed waits for requests in flight. A client's
# progress socket stays open for as long as the client likes, and a stop
# that waited for it would never come.
SHUTDOWN_S = 2.0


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
            and isinstance(f.get("port"), int) and not isinstance(f["port"], bool)
        }
        for tag, (port, runner) in list(self._listening.items()):
            if tag not in wanted or wanted[tag]["port"] != port:
                del self._listening[tag]
                await runner.cleanup()
                log.info("%s: no longer fronted on %s:%d", tag, self.host, port)
            elif not front_socket(port).is_socket():
                # Its socket file is gone from under it (a tidied runtime
                # directory): the port still answers clients, but vramux
                # cannot reach it, and nothing renders. Listen afresh.
                del self._listening[tag]
                await runner.cleanup()
                log.warning("%s: its socket file %s is gone; listening again",
                            tag, front_socket(port))
        for tag, view in wanted.items():
            self.front(tag).private = bool(view.get("private"))
            if tag not in self._listening:
                await self._listen(tag, view["port"])
        loaded = bool(listing.get("jobs_loaded"))
        if not loaded and not self._unloaded_logged:
            # vramux set its job file aside: its jobs are unknown, not gone.
            log.warning("job file was not loaded; keeping every output copy")
        self._unloaded_logged = not loaded
        if loaded and isinstance(listing.get("jobs"), list):
            self.standin.sweep([j for j in listing["jobs"] if isinstance(j, str)], asked)

    async def _listen(self, tag: str, port: int) -> None:
        """One entry's two listeners. The port first: while it cannot be had
        (something else holds it) nothing is touched, it is said once, and
        it is tried again. The socket file only then, so a second front
        started by mistake never takes the file from under the first."""
        runner = web.AppRunner(self.front(tag).app(), access_log=None,
                               shutdown_timeout=SHUTDOWN_S)
        await runner.setup()
        try:
            await web.TCPSite(runner, self.host, port).start()
            path = front_socket(port)
            ensure_run_dir()
            if answering(path):
                raise OSError(f"{path} is already answered by another front")
            await web.UnixSite(runner, str(path)).start()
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
            delay = SYNC_S
            try:
                await self.sync()
                if away:
                    log.info("vramux is answering again at %s", self.core.path)
                away = False
            except Away as exc:
                if not away:
                    log.warning("vramux is not answering at %s (%s); asking until it does",
                                self.core.path, exc)
                away, delay = True, AWAY_S
            except Exception:
                # One pass that broke is not the last: the ports stay open,
                # and the next pass may find what this one tripped on gone.
                log.exception("keeping in step with vramux failed; trying again")
            await asyncio.sleep(delay)

    async def close(self) -> None:
        # All at once: each waits a moment for what it has in flight, and
        # the stop is not to take that moment once per entry.
        await asyncio.gather(*(runner.cleanup() for _port, runner in self._listening.values()),
                             return_exceptions=True)
        self._listening.clear()
        for front in self.fronts.values():
            await front.close()
        await self.standin.close()
        await self.core.close()

"""Entry point: `python -m workflow_front`.

Runs beside vramux, as the same user, and is told nothing but which vramux:
the entries to front, their ports and everything about the card are asked of
it, on the socket file only that user can open.
"""

import argparse
import asyncio
import logging
import os
import signal

from .core import Core, default_socket
from .serve import Fronts
from .standin import StandIn, default_standin_dir

log = logging.getLogger("workflow_front")


async def _serve(args: argparse.Namespace) -> int:
    fronts = Fronts(Core(args.socket), StandIn(default_standin_dir()), host=args.host)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    running = asyncio.create_task(fronts.run())
    told = asyncio.create_task(stop.wait())
    try:
        await asyncio.wait({running, told}, return_when=asyncio.FIRST_COMPLETED)
        if not stop.is_set():
            # It keeps going until told to stop. Ending on its own is a
            # fault: say so and leave, so whatever started it starts it again.
            log.error("the front stopped keeping in step with vramux: %r",
                      running.exception() if not running.cancelled() else "cancelled")
            return 1
        return 0
    finally:
        for task in (running, told):
            task.cancel()
        await asyncio.gather(running, told, return_exceptions=True)
        await fronts.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="workflow_front",
        description="the front of a workflow server that vramux runs only for queued work",
    )
    parser.add_argument("--socket", default=str(default_socket()),
                        help="vramux's socket file (default: the one of the vramux that "
                             "serves VRAMUX_PORT, else 11434, under the runtime directory)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address the front ports are opened on; clients are told "
                             "apart by the owner of their loopback socket, so leave it")
    parser.add_argument("--log-level", default=os.environ.get("VRAMUX_LOG_LEVEL", "INFO"))
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )
    raise SystemExit(asyncio.run(_serve(args)))


if __name__ == "__main__":
    main()

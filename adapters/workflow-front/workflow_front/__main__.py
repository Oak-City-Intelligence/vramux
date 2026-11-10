"""Entry point: `python -m workflow_front`.

Runs beside vramux, as the same user, and needs nothing but its address: the
entries to front, their ports and everything about the card are asked of it.
"""

import argparse
import asyncio
import logging
import os
import signal

from .core import Core, default_url
from .serve import Fronts
from .standin import StandIn, default_standin_dir


async def _serve(args: argparse.Namespace) -> None:
    fronts = Fronts(Core(args.vramux), StandIn(default_standin_dir()), host=args.host)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    running = asyncio.create_task(fronts.run())
    try:
        await stop.wait()
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await fronts.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="workflow_front",
        description="the front of a workflow server that vramux runs only for queued work",
    )
    parser.add_argument("--vramux", default=default_url(),
                        help="where vramux listens (default: from VRAMUX_HOST and "
                             "VRAMUX_PORT, else http://127.0.0.1:11434)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address the front ports are opened on; clients are told "
                             "apart by the owner of their loopback socket, so leave it")
    parser.add_argument("--log-level", default=os.environ.get("VRAMUX_LOG_LEVEL", "INFO"))
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )
    asyncio.run(_serve(args))


if __name__ == "__main__":
    main()

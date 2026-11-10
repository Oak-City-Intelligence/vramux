"""vramux, as a front reaches it: its public HTTP routes and nothing else.

Every call made for a client names that client (`X-Vramux-For-Uid`), so who
may see or queue what is decided in one place, by vramux, from the entry's
`allow_uids`. A front running as vramux's own user is believed when it names
somebody; this module never asks for more than its caller could.

* `GET /gpu/fronts`: the entries that have a front, and for each the port to
  answer on, where its stack is while a render has it up, and the ids of the
  jobs vramux still keeps for it. Asked as the front itself.
* `GET /gpu/fronts/{tag}`: one entry as a caller may see it, or the 404 they
  get for a name that does not exist.
* `GET /gpu/jobs?model=TAG&prompts=1`: the entry's jobs, with the graph of
  every prompt still queued.
* `POST /gpu/jobs` with `prompts`: queue whole submit bodies; the answer
  carries each one's prompt id and queue number.
* `DELETE /gpu/jobs/{id}?workflow=N[&withdrawn=1]`: cancel one prompt that
  has not started, or mark one its client deleted from the stack's queue.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import aiohttp

from .peers import FOR_UID, name_uid

# Per call. These are loopback requests for a few kilobytes of JSON.
_TIMEOUT = 15.0


class Away(Exception):
    """vramux did not answer, or answered with something that is not its API."""


class _Self:
    """The front asking for itself, naming nobody."""


SELF = _Self()


def default_url() -> str:
    """Where vramux listens, from the settings its own unit carries."""
    host = os.environ.get("VRAMUX_HOST") or "127.0.0.1"
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    return f"http://{host}:{os.environ.get('VRAMUX_PORT') or 11434}"


class Core:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")
        self._session: Optional[aiohttp.ClientSession] = None

    def session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=_TIMEOUT),
            )
        return self._session

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def call(self, method: str, path: str, who: Any = SELF, *,
                   json: Any = None, params: Optional[Dict[str, str]] = None,
                   ) -> Tuple[int, Any]:
        """(status, body). `who` is the uid the call is made for (None for a
        caller nobody could find), or `SELF`."""
        headers = {} if who is SELF else {FOR_UID: name_uid(who)}
        try:
            async with self.session().request(
                method, self.base + path, headers=headers, json=json, params=params,
            ) as resp:
                try:
                    body = await resp.json(content_type=None)
                except ValueError:
                    body = None
                return resp.status, body
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise Away(f"{method} {path}: {exc or type(exc).__name__}") from None

    # ---- fronts ---------------------------------------------------------------

    async def fronts(self) -> Dict[str, Any]:
        status, body = await self.call("GET", "/gpu/fronts")
        if status != 200 or not isinstance(body, dict) or not isinstance(body.get("fronts"), list):
            raise Away(f"GET /gpu/fronts answered {status}")
        return body

    async def front(self, tag: str, who: Any) -> Tuple[Optional[Dict[str, Any]], int, Any]:
        """(the entry as `who` may see it, status, body). The entry is None
        when vramux refuses it to them: status and body are then its
        refusal, to hand on as it stands."""
        status, body = await self.call("GET", f"/gpu/fronts/{quote(tag, safe=':')}", who)
        if status == 200 and isinstance(body, dict):
            return body, status, body
        if status == 404:
            return None, status, body
        raise Away(f"GET /gpu/fronts/{tag} answered {status}")

    # ---- jobs -----------------------------------------------------------------

    async def jobs(self, tag: str, who: Any, prompts: bool = False) -> List[Dict[str, Any]]:
        params = {"model": tag}
        if prompts:
            params["prompts"] = "1"
        status, body = await self.call("GET", "/gpu/jobs", who, params=params)
        if status != 200 or not isinstance(body, dict) or not isinstance(body.get("jobs"), list):
            raise Away(f"GET /gpu/jobs answered {status}")
        return [j for j in body["jobs"] if isinstance(j, dict) and j.get("model") == tag]

    async def submit(self, tag: str, who: Any, bodies: List[Dict[str, Any]]) -> Tuple[int, Any]:
        return await self.call("POST", "/gpu/jobs", who, json={"model": tag, "prompts": bodies})

    async def cancel(self, job_id: str, index: int, who: Any, withdrawn: bool = False) -> bool:
        """Cancel one workflow of a job if it has not started; with
        `withdrawn`, mark one already on the stack as deleted there by its
        client. True if it is cancelled, or marked."""
        params = {"workflow": str(index)}
        if withdrawn:
            params["withdrawn"] = "1"
        status, body = await self.call(
            "DELETE", f"/gpu/jobs/{quote(job_id, safe='')}", who, params=params,
        )
        if status != 200 or not isinstance(body, dict):
            return False
        try:
            row = body["workflows"][index]
        except (KeyError, IndexError, TypeError):
            return False
        return bool(row.get("withdrawn")) if withdrawn else row.get("state") == "cancelled"

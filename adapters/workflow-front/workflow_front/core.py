"""vramux, as a front reaches it: its public HTTP routes and nothing else.

They are reached on vramux's socket file, not its port (`private.py`). The
routes are the same; the file is the one place vramux believes a caller
about whom it speaks for, and the one place a front can be sure it is vramux
that answers.

Every call made for a client names that client (`X-Vramux-For-Uid`), so who
may see or queue what is decided in one place, by vramux, from the entry's
`allow_uids`. This module never asks for more than its caller could.

* `GET /gpu/fronts`: the entries that have a front and the port each is
  answered on, and the id of every job vramux still keeps. Asked as the
  front itself.
* `GET /gpu/fronts/{tag}`: one entry as a caller may see it — where its
  stack is while a render has it up — or the 404 they get for a name that
  does not exist.
* `GET /gpu/jobs?model=TAG`, narrowed with `open=1`, `settled=1&last=N`,
  `prompt_id=ID` or `ids=1`, and with `prompts=1` for the graph of every
  prompt still queued.
* `POST /gpu/jobs` with `prompts`: queue whole submit bodies; the answer
  carries each one's prompt id and queue number.
* `DELETE /gpu/jobs/{id}?workflow=N[&withdrawn=1]`: cancel one prompt that
  has not started, or mark one its client deleted from the stack's queue.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import aiohttp

from .peers import FOR_UID, name_uid
from .private import ours, own_socket

# Per call. These are requests on a socket file for a few kilobytes of JSON.
_TIMEOUT = 15.0

# Any name: the connection is the socket file's, whatever the URL says.
_BASE = "http://vramux"


class Away(Exception):
    """vramux did not answer, or answered with something that is not its API."""


class _Self:
    """The front asking for itself, naming nobody."""


SELF = _Self()


def default_socket() -> Path:
    """vramux's socket file, from the port its own unit is told to serve."""
    return own_socket(int(os.environ.get("VRAMUX_PORT") or 11434))


class Core:
    def __init__(self, socket_path) -> None:
        self.path = str(socket_path)
        self._session: Optional[aiohttp.ClientSession] = None

    def session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                connector=aiohttp.UnixConnector(path=self.path),
                timeout=aiohttp.ClientTimeout(total=_TIMEOUT),
                # Calls made for every client share this session.
                cookie_jar=aiohttp.DummyCookieJar(),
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
        if not ours(self.path):
            # No file, or one that is not this user's in a directory closed
            # to everybody else: whatever answers there is not vramux.
            raise Away(f"{method} {path}: no socket file of vramux's at {self.path}")
        try:
            async with self.session().request(
                method, _BASE + path, headers=headers, json=json, params=params,
            ) as resp:
                try:
                    body = await resp.json(content_type=None)
                except ValueError:
                    body = None
                return resp.status, body
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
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

    async def jobs(self, tag: str, who: Any, *, prompts: bool = False, open: bool = False,
                   prompt_id: Optional[str] = None, ids: bool = False,
                   settled: Optional[int] = None) -> List[Dict[str, Any]]:
        """The entry's jobs, oldest first, no more of them than is asked
        for: a listing is drawn for every poll of a queue or a history.
        `settled=N` is the N jobs with a result that settled most recently."""
        params = {"model": tag}
        if prompts:
            params["prompts"] = "1"
        if open:
            params["open"] = "1"
        if settled is not None:
            params["settled"], params["last"] = "1", str(settled)
        if prompt_id is not None:
            params["prompt_id"] = prompt_id
        if ids:
            params["ids"] = "1"
        status, body = await self.call("GET", "/gpu/jobs", who, params=params)
        if status != 200 or not isinstance(body, dict) or not isinstance(body.get("jobs"), list):
            raise Away(f"GET /gpu/jobs answered {status}")
        return [j for j in body["jobs"] if isinstance(j, dict) and j.get("model") == tag]

    async def submit(self, tag: str, who: Any, bodies: List[Dict[str, Any]]) -> Tuple[int, Any]:
        return await self.call("POST", "/gpu/jobs", who, json={"model": tag, "prompts": bodies})

    async def cancel(self, job_id: str, index: int, who: Any,
                     withdrawn: bool = False) -> Optional[Dict[str, Any]]:
        """Cancel one workflow of a job if it has not started; with
        `withdrawn`, mark one already on the stack as deleted there by its
        client. The workflow as vramux then has it, or None if it would not
        say: its `state` tells whether it was cancelled, or had started."""
        params = {"workflow": str(index)}
        if withdrawn:
            params["withdrawn"] = "1"
        status, body = await self.call(
            "DELETE", f"/gpu/jobs/{quote(job_id, safe='')}", who, params=params,
        )
        if status != 200 or not isinstance(body, dict):
            return None
        try:
            row = body["workflows"][index]
        except (KeyError, IndexError, TypeError):
            return None
        return row if isinstance(row, dict) else None

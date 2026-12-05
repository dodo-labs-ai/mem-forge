"""How many requests a process keeps in flight to one model endpoint, learned from its answers.

A provider's rate limit is not known in advance and differs between
installations, so the limit is found the way TCP finds a path's capacity:
additive increase, multiplicative decrease. A request answered while the
limit was in full use raises it by ``1/limit``, about one more request per
round of ``limit`` requests; a limit that is not being used up is not raised,
since its answers say nothing about a larger one. A throttling answer (429,
or 503 for an overloaded server) halves it, once for the requests that were
already in flight when it came, and never below one. A ``Retry-After`` on a
throttling answer also holds every request that waits for room until it has
passed; a request whose deadline comes first fails at once instead. The limit never exceeds ``MAX_IN_FLIGHT``.

A request that someone is waiting for, such as the embedding of a search
query, does not wait for room: it is sent at once and counts toward the
requests in flight, so background work never delays it.

The limit is kept per event loop and per endpoint, model and credential, so
every runtime a process builds for one model shares what was learned, and
two credentials with their own rate limits do not slow each other down.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

from memforge.llm.providers import ResolvedInvocation

MAX_IN_FLIGHT = 8
"""The most requests the limit admits to one endpoint, however well it answers."""

INITIAL_LIMIT = 1
"""The requests in flight before the endpoint has answered any; the limit then grows from it."""

_THROTTLING_STATUSES = frozenset({429, 503})


class EndpointHeld(Exception):
    """The endpoint asked for a pause that lasts past the waiting request's deadline."""

    def __init__(self, held_s: float) -> None:
        super().__init__(f"The endpoint asked to wait {held_s:.1f}s, past the request's deadline")
        self.held_s = held_s


@dataclass(frozen=True)
class RequestSlot:
    """One request's place among the requests in flight."""

    # The limit generation it was granted under; a throttling answer halves
    # the limit only once per generation.
    generation: int
    # Whether the limit was in full use when it was granted, so that its
    # answer is evidence the endpoint takes that many.
    at_limit: bool


class AdaptiveConcurrency:
    """The in-flight limit of one endpoint, raised by answers at the limit and halved by throttling."""

    def __init__(self, *, ceiling: int = MAX_IN_FLIGHT, clock: Callable[[], float] = time.monotonic) -> None:
        self._ceiling = max(1, ceiling)
        self._limit = float(min(INITIAL_LIMIT, self._ceiling))
        self._in_flight = 0
        self._generation = 0
        self._resume_at = 0.0
        self._clock = clock
        self._changed = asyncio.Condition()

    @property
    def limit(self) -> int:
        """How many requests may be in flight now."""
        return int(self._limit)

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @asynccontextmanager
    async def slot(self, *, wait: bool = True, within_s: float | None = None) -> AsyncIterator[RequestSlot]:
        """Hold one place among the requests in flight while the request is made.

        With ``wait`` the request first waits for room under the limit and
        for any requested pause to pass; a pause that lasts ``within_s`` or
        longer raises ``EndpointHeld`` at once, since the request could not be
        sent in time. Without ``wait`` the request is sent at once: someone is
        waiting for its answer.
        """
        give_up_at = None if within_s is None else self._clock() + within_s
        async with self._changed:
            while wait:
                now = self._clock()
                if give_up_at is not None and self._resume_at >= give_up_at:
                    raise EndpointHeld(self._resume_at - now)
                wait_s = self._resume_at - now
                if wait_s <= 0 and self._in_flight < self.limit:
                    break
                try:
                    await asyncio.wait_for(self._changed.wait(), timeout=wait_s if wait_s > 0 else None)
                except TimeoutError:
                    pass
            self._in_flight += 1
            granted = RequestSlot(self._generation, at_limit=self._in_flight >= self.limit)
        try:
            yield granted
        finally:
            # Nothing holds the lock across an await, so the release takes it
            # without waiting and always runs, cancellation included.
            async with self._changed:
                self._in_flight -= 1
                self._changed.notify_all()

    def answered(self, slot: RequestSlot) -> None:
        """Record that the endpoint answered the request holding ``slot``."""
        if slot.at_limit:
            self._limit = min(float(self._ceiling), self._limit + 1.0 / self._limit)

    def throttled(self, slot: RequestSlot, *, retry_after_s: float | None) -> None:
        """Record a throttling answer to the request holding ``slot``.

        The limit halves once per generation: the other requests already in
        flight under the old limit were sent before the endpoint said so, and
        their throttling answers carry no news.
        """
        if slot.generation == self._generation:
            self._limit = max(1.0, self._limit / 2.0)
            self._generation += 1
        if retry_after_s:
            self._resume_at = max(self._resume_at, self._clock() + retry_after_s)


def is_throttling_status(status_code: int | None) -> bool:
    """Whether a provider answer says the endpoint is taking more requests than it can."""
    return status_code in _THROTTLING_STATUSES


_LIMITS: dict[asyncio.AbstractEventLoop, dict[tuple[str, str | None, str], AdaptiveConcurrency]] = {}


def concurrency_for(invocation: ResolvedInvocation) -> AdaptiveConcurrency:
    """The in-flight limit this event loop keeps for the endpoint, model and credential of ``invocation``."""
    loop = asyncio.get_running_loop()
    # A closed loop's limits can no longer be used. They are dropped here, not
    # by reference: a limit's condition refers to its loop.
    for closed in [known for known in _LIMITS if known.is_closed()]:
        del _LIMITS[closed]
    per_loop = _LIMITS.setdefault(loop, {})
    credential = hashlib.sha256((invocation.api_key or "").encode()).hexdigest()
    key = (invocation.route, invocation.api_base, credential)
    limit = per_loop.get(key)
    if limit is None:
        limit = per_loop[key] = AdaptiveConcurrency()
    return limit

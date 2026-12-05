"""The adaptive in-flight limit of a model endpoint, and the Embedding Runtime's parallel requests under it."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from memforge.llm.embedding import (
    EmbeddingDeadlineExceeded,
    EmbeddingProviderError,
    EmbeddingRuntime,
    EmbeddingSettings,
)
from memforge.llm.providers import ResolvedInvocation
from memforge.llm.request_concurrency import (
    MAX_IN_FLIGHT,
    EndpointHeld,
    AdaptiveConcurrency,
    RequestSlot,
    concurrency_for,
    is_throttling_status,
)
from tests.embedding_fixture import embedding_response

_AT_LIMIT = RequestSlot(generation=0, at_limit=True)
_ENDPOINT = ResolvedInvocation(route="openai/embedding-model", api_base="https://embeddings.example.com/v1", api_key="k1")


def test_the_limit_starts_at_one_and_answers_raise_it_to_the_ceiling() -> None:
    limit = AdaptiveConcurrency(ceiling=4)
    assert limit.limit == 1

    grown = []
    for _ in range(12):
        limit.answered(_AT_LIMIT)
        grown.append(limit.limit)

    # One more request per round of ``limit`` answers, never past the ceiling.
    assert grown[:4] == [2, 2, 2, 3]
    assert max(grown) == 4 and grown[-1] == 4


async def test_throttling_halves_the_limit_once_for_the_requests_already_in_flight() -> None:
    limit = AdaptiveConcurrency(ceiling=8)
    for _ in range(60):
        limit.answered(_AT_LIMIT)
    assert limit.limit == 8

    async with limit.slot() as first, limit.slot() as second:
        limit.throttled(first, retry_after_s=None)
        limit.throttled(second, retry_after_s=None)
    assert limit.limit == 4

    async with limit.slot() as later:
        limit.throttled(later, retry_after_s=None)
    assert limit.limit == 2


async def test_the_limit_never_falls_below_one() -> None:
    limit = AdaptiveConcurrency(ceiling=8)
    for _ in range(5):
        async with limit.slot() as slot:
            limit.throttled(slot, retry_after_s=None)
    assert limit.limit == 1


async def test_requests_in_flight_never_exceed_the_limit() -> None:
    limit = AdaptiveConcurrency(ceiling=3)
    for _ in range(10):
        limit.answered(_AT_LIMIT)
    assert limit.limit == 3
    highest = 0

    async def request() -> None:
        nonlocal highest
        async with limit.slot():
            highest = max(highest, limit.in_flight)
            await asyncio.sleep(0.01)

    await asyncio.gather(*(request() for _ in range(12)))

    assert highest == 3
    assert limit.in_flight == 0


async def test_a_retry_after_holds_every_new_request_until_it_has_passed() -> None:
    limit = AdaptiveConcurrency(ceiling=4)
    async with limit.slot() as slot:
        limit.throttled(slot, retry_after_s=0.1)

    started = time.monotonic()
    async with limit.slot():
        waited = time.monotonic() - started

    assert waited >= 0.09


@pytest.mark.parametrize(("status_code", "throttling"), [(429, True), (503, True), (500, False), (None, False)])
def test_throttling_is_429_or_503(status_code, throttling) -> None:
    assert is_throttling_status(status_code) is throttling


async def test_runtimes_of_one_endpoint_and_credential_share_one_limit() -> None:
    other_key = ResolvedInvocation(route=_ENDPOINT.route, api_base=_ENDPOINT.api_base, api_key="k2")

    assert concurrency_for(_ENDPOINT) is concurrency_for(_ENDPOINT)
    assert concurrency_for(_ENDPOINT) is not concurrency_for(other_key)


def test_answers_below_the_limit_do_not_raise_it() -> None:
    limit = AdaptiveConcurrency()

    for _ in range(20):
        limit.answered(RequestSlot(generation=0, at_limit=False))

    assert limit.limit == 1


def test_a_closed_event_loops_limits_are_dropped() -> None:
    loop = asyncio.new_event_loop()
    try:
        old = loop.run_until_complete(_limit_in_loop())
    finally:
        loop.close()

    fresh = asyncio.new_event_loop()
    try:
        assert fresh.run_until_complete(_limit_in_loop()) is not old
        assert loop not in __import__("memforge.llm.request_concurrency", fromlist=["_LIMITS"])._LIMITS
    finally:
        fresh.close()


async def _limit_in_loop() -> AdaptiveConcurrency:
    return concurrency_for(_ENDPOINT)


class CountingProvider:
    """Answer after a short wait, counting the requests in flight; fail chosen requests."""

    def __init__(self) -> None:
        self.in_flight = 0
        self.highest = 0
        self.requests = 0
        self.rate_limit_next = 0
        self.refuse: set[str] = set()
        self.hold: asyncio.Event | None = None

    async def __call__(self, *, input: list[str], **_request: Any) -> dict[str, Any]:
        self.requests += 1
        self.in_flight += 1
        self.highest = max(self.highest, self.in_flight)
        try:
            if self.hold is not None and any(text.startswith("held") for text in input):
                await self.hold.wait()
            await asyncio.sleep(0.01)
            if self.rate_limit_next:
                self.rate_limit_next -= 1
                raise _Answered(429)
            if self.refuse & set(input):
                raise _Answered(400)
            return embedding_response([[float(len(text)), 1.0] for text in input])
        finally:
            self.in_flight -= 1


class _Answered(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"provider answered {status_code}")
        self.status_code = status_code


@pytest.fixture(autouse=True)
def short_pauses(monkeypatch) -> None:
    monkeypatch.setattr("memforge.llm.embedding.random.uniform", lambda low, high: low)


def _runtime(provider: CountingProvider, **settings: Any) -> EmbeddingRuntime:
    return EmbeddingRuntime(
        EmbeddingSettings(
            invocation=_ENDPOINT, max_inputs_per_request=2, retry_pauses_s=(0.02,), **settings,
        ),
        transport=provider,
    )


async def test_background_slices_are_requested_in_parallel_as_the_endpoint_answers() -> None:
    provider = CountingProvider()
    runtime = _runtime(provider)

    await runtime.embed_documents([f"warm {n}" for n in range(16)], background=True)
    vectors = await runtime.embed_documents([f"text {n:02d}" for n in range(32)], background=True)

    assert vectors == [[7.0, 1.0]] * 32
    assert 1 < provider.highest <= MAX_IN_FLIGHT


async def test_rate_limited_answers_spend_no_retry_budget() -> None:
    provider = CountingProvider()
    provider.rate_limit_next = 4

    vectors = await _runtime(provider, num_retries=1).embed_documents(["alpha"], background=True)

    assert vectors == [[5.0, 1.0]]
    assert provider.requests == 5


async def test_a_rate_limited_endpoint_gets_fewer_requests_in_flight() -> None:
    provider = CountingProvider()
    runtime = _runtime(provider)
    await runtime.embed_documents([f"warm {n:02d}" for n in range(64)], background=True)
    limit = concurrency_for(_ENDPOINT)
    before = limit.limit

    provider.rate_limit_next = 1
    await runtime.embed_documents(["after a rate limit"], background=True)

    assert limit.limit < before


async def test_a_request_someone_waits_for_does_not_wait_for_room() -> None:
    provider = CountingProvider()
    provider.hold = asyncio.Event()
    runtime = _runtime(provider)
    assert concurrency_for(_ENDPOINT).limit == 1
    background = asyncio.create_task(runtime.embed_documents(["held work"], background=True))
    await asyncio.sleep(0.01)

    vector = await asyncio.wait_for(runtime.embed_query("search query"), timeout=1.0)

    assert vector == [12.0, 1.0]
    provider.hold.set()
    await background


async def test_the_deadline_can_pass_while_background_work_waits_for_room() -> None:
    provider = CountingProvider()
    provider.hold = asyncio.Event()
    runtime = _runtime(provider, timeout_s=0.2)
    blocking = asyncio.create_task(_runtime(provider).embed_documents(["held work"], background=True))
    await asyncio.sleep(0.01)

    with pytest.raises(EmbeddingDeadlineExceeded):
        await runtime.embed_documents(["waiting"], background=True)

    provider.hold.set()
    await blocking
    assert concurrency_for(_ENDPOINT).in_flight == 0


async def test_a_refused_slice_cancels_the_others_and_frees_their_places() -> None:
    provider = CountingProvider()
    provider.refuse = {"bad"}
    runtime = _runtime(provider)
    await runtime.embed_documents([f"warm {n:02d}" for n in range(32)], background=True)

    with pytest.raises(EmbeddingProviderError) as raised:
        await runtime.embed_documents(["bad", "x", *[f"good {n:02d}" for n in range(14)]], background=True)

    assert raised.value.status_code == 400
    assert concurrency_for(_ENDPOINT).in_flight == 0


async def test_a_pause_past_the_waiting_requests_deadline_fails_at_once() -> None:
    limit = AdaptiveConcurrency()
    async with limit.slot() as slot:
        limit.throttled(slot, retry_after_s=30.0)

    started = time.monotonic()
    with pytest.raises(EndpointHeld):
        async with limit.slot(within_s=1.0):
            pass

    assert time.monotonic() - started < 0.1
    assert limit.in_flight == 0


async def test_background_work_meets_a_pause_past_its_deadline_as_a_rate_limit() -> None:
    provider = CountingProvider()
    limit = concurrency_for(_ENDPOINT)
    async with limit.slot() as slot:
        limit.throttled(slot, retry_after_s=30.0)

    with pytest.raises(EmbeddingProviderError) as raised:
        await _runtime(provider, timeout_s=0.5).embed_documents(["alpha"], background=True)

    assert raised.value.status_code == 429
    assert provider.requests == 0


async def test_a_call_someone_waits_for_sends_at_most_the_cap_at_once() -> None:
    provider = CountingProvider()

    await _runtime(provider).embed_documents([f"text {n:03d}" for n in range(64)])

    assert provider.requests == 32
    assert provider.highest == MAX_IN_FLIGHT

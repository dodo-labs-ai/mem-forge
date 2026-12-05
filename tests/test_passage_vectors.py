"""Source Passage vectors: the drain that keeps the passage collection in step, and the index record that names it."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

import chromadb
import pytest

from memforge.llm.embedding import EmbeddingRuntime, EmbeddingSettings
from memforge.retrieval.passage_vectors import PassageVectorDelivery, passage_vector_metadata
from memforge.retrieval.vector_metadata import embedding_text_hash
from memforge.source_access_transition import SourceAccessTransitionService
from memforge.retrieval.vector_index import VectorCollection
from memforge.source_structure.source_passages import passage_id
from memforge.storage.adapters.context import AccessScope
from memforge.storage.adapters.sqlite import SqlitePassageStore, SqlitePassageVectorStore, SqliteVectorStore
from memforge.storage.database import Database
from memforge.storage.filters import MemorySourceFilter, MemoryTimeRange
from memforge.vector_corpora import MEMORY_CORPUS, PASSAGE_CORPUS
from tests.source_passage_fixture import NoVectors, outbox_statuses, page_projection, table_rows
from tests.embedding_fixture import embedding_invocation, embedding_response


ALICE = AccessScope(user_id="alice", include_private=False, allowed_statuses=("active",), active_project=None, scope_mode="project-first")


class _Refused(Exception):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class Provider:
    """An embedding provider that records each request and can fail for chosen texts."""

    def __init__(self) -> None:
        self.requests: list[list[str]] = []
        self.failing: set[str] = set()
        self.rate_limited = False
        self.before_answer: Any = None

    async def __call__(self, *, input: list[str], **_request: Any) -> dict[str, Any]:
        self.requests.append(list(input))
        if self.before_answer is not None:
            await self.before_answer()
        if self.rate_limited:
            raise _Refused("slow down", status_code=429)
        if any(text in self.failing for text in input):
            raise _Refused("the provider refused the text")
        return embedding_response([[float(len(text) % 7 + 1), 1.0, 0.5] for text in input])

    def runtime(self, **settings: Any) -> EmbeddingRuntime:
        return EmbeddingRuntime(EmbeddingSettings(invocation=embedding_invocation(), **settings), transport=self)


@pytest.fixture
async def db(tmp_path):
    database = Database(str(tmp_path / "passages.db"))
    await database.connect()
    await database.upsert_source(
        "src-1", "notion", "Handbook", "{}", "workspace", "alice",
        created_by_user_id="alice", project_binding={"mode": "fixed", "project_key": "PAYR"},
    )
    await database.record_source_projection(page_projection("run-1", "rev-1"))
    yield database
    await database.close()


@pytest.fixture
def collection(tmp_path):
    return chromadb.PersistentClient(path=str(tmp_path / "chroma")).get_or_create_collection(
        "passages-test", metadata={"hnsw:space": "cosine"},
    )


@pytest.fixture
def provider() -> Provider:
    return Provider()


def _delivery(db: Database, collection: Any, provider: Provider) -> PassageVectorDelivery:
    return PassageVectorDelivery(SqlitePassageStore(db), SqliteVectorStore(collection), provider.runtime())


def _stored(collection: Any) -> dict[str, tuple[list[float], dict[str, Any]]]:
    stored = collection.get(include=["embeddings", "metadatas"])
    return {
        record_id: ([round(float(value), 4) for value in vector], metadata)
        for record_id, vector, metadata in zip(stored["ids"], stored["embeddings"], stored["metadatas"], strict=True)
    }


async def _items(db: Database):
    store = SqlitePassageStore(db)
    return await store.vector_items(await store.list_ids(limit=10))


async def _attempts(db: Database) -> dict[str, tuple[str, int]]:
    return {row[0]: (row[1], row[2]) for row in await table_rows(db, "SELECT passage_id, status, attempts FROM passage_vector_outbox")}


async def test_a_queued_passage_gets_a_vector_with_the_metadata_a_query_filters_on(db, collection, provider) -> None:
    result = await _delivery(db, collection, provider).deliver_once()

    items = await _items(db)
    assert (result.attempted_tasks, result.delivered_tasks, result.failed_tasks) == (2, 2, 0)
    # One request carries the slice's texts.
    assert [sorted(request) for request in provider.requests] == [sorted(item.text for item in items)]
    stored = _stored(collection)
    assert set(stored) == {item.passage_id for item in items}
    for item in items:
        assert stored[item.passage_id][1].items() >= {
            "source_id": "src-1",
            "project_key": "PAYR",
            "visibility": "workspace",
            "document_time": "2026-07-01T00:00:00Z",
            "embedding_text_hash": embedding_text_hash(item.text),
        }.items()
        assert item.text.startswith("Notion page\nTitle: Payroll guide\nPayroll")
    assert set((await outbox_statuses(db)).values()) == {"completed"}
    assert (await _delivery(db, collection, provider).deliver_once()).attempted_tasks == 0


async def test_an_access_change_rewrites_the_metadata_and_keeps_the_vector(db, collection, provider) -> None:
    await _delivery(db, collection, provider).deliver_once()
    before = _stored(collection)
    service = SourceAccessTransitionService(db=db, memory_store=NoVectors())
    transition = await service.start(
        source_id="src-1", actor_user_id="alice", target_policy="private", idempotency_key="private-once",
    )
    await service.run(transition["operation_id"])
    requests = len(provider.requests)

    result = await _delivery(db, collection, provider).deliver_once()

    assert result.delivered_tasks == 2
    assert len(provider.requests) == requests
    after = _stored(collection)
    for identifier, (vector, metadata) in after.items():
        assert vector == before[identifier][0]
        assert (metadata["visibility"], metadata["owner_user_id"]) == ("private", "alice")


async def test_a_new_unit_title_embeds_the_passages_again(db, collection, provider) -> None:
    await _delivery(db, collection, provider).deliver_once()
    await db.record_source_projection(page_projection("run-2", "rev-1", title="Payroll handbook"))
    requests = len(provider.requests)

    await _delivery(db, collection, provider).deliver_once()

    assert [sorted(request) for request in provider.requests[requests:]] == [
        sorted(item.text for item in await _items(db))
    ]
    items = await _items(db)
    assert {
        passage_id: metadata["embedding_text_hash"] for passage_id, (_vector, metadata) in _stored(collection).items()
    } == {item.passage_id: embedding_text_hash(item.text) for item in items}


async def test_a_passage_no_longer_stored_loses_its_vector(db, collection, provider) -> None:
    await _delivery(db, collection, provider).deliver_once()

    await db.delete_source_cascade("src-1")
    result = await _delivery(db, collection, provider).deliver_once()

    assert result.delivered_tasks == 2
    assert _stored(collection) == {}
    assert set((await outbox_statuses(db)).values()) == {"completed"}


async def test_a_failed_embedding_backs_off_while_the_other_passages_are_delivered(db, collection, provider) -> None:
    items = await _items(db)
    failing, delivered = items
    provider.failing = {failing.text}

    result = await _delivery(db, collection, provider).deliver_once()

    assert (result.attempted_tasks, result.delivered_tasks, result.failed_tasks) == (2, 1, 1)
    assert await _attempts(db) == {failing.passage_id: ("failed", 1), delivered.passage_id: ("completed", 0)}
    assert set(_stored(collection)) == {delivered.passage_id}
    (retry_at,) = (await table_rows(db, "SELECT next_attempt_at FROM passage_vector_outbox WHERE status = 'failed'"))[0]
    assert retry_at > SqlitePassageStore(db).read_time()
    # The backoff holds the failed work back.
    assert (await _delivery(db, collection, provider).deliver_once()).attempted_tasks == 0


@pytest.mark.parametrize("index", ["none", "another_model"])
async def test_the_work_waits_while_no_index_can_take_the_vectors(db, collection, provider, index) -> None:
    if index == "none":

        async def no_index() -> None:
            return None

        vector = SqliteVectorStore.of_index_in_use(no_index)
    else:
        vector = SqliteVectorStore(collection, index_fingerprint="another-model")

    result = await PassageVectorDelivery(SqlitePassageStore(db), vector, provider.runtime()).deliver_once()

    assert (result.delivered_tasks, result.failed_tasks) == (0, 0)
    assert result.error_types in {("NoVectorIndex",), ("EmbeddingIndexMismatch",)}
    assert set((await _attempts(db)).values()) == {("pending", 0)}


async def test_work_queued_again_while_the_drain_embeds_stays_pending(db, collection, provider) -> None:
    async def requeue() -> None:
        provider.before_answer = None
        await db.db.execute(
            "UPDATE passage_vector_outbox SET updated_at = ?", (SqlitePassageStore(db).read_time(),),
        )
        await db.db.commit()

    provider.before_answer = requeue

    result = await _delivery(db, collection, provider).deliver_once()

    assert result.delivered_tasks == 2
    assert set((await outbox_statuses(db)).values()) == {"pending"}


async def test_passage_vector_metadata_is_the_items_metadata_with_its_text_hash(db) -> None:
    (item, _other) = await _items(db)

    assert passage_vector_metadata(item) == {**item.metadata, "embedding_text_hash": embedding_text_hash(item.text)}


async def test_the_migration_gives_each_index_a_collection_per_corpus(tmp_path) -> None:
    path = tmp_path / "upgrade.db"
    database = Database(str(path))
    await database.connect()
    await database.close()
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(
            """DELETE FROM schema_migrations WHERE version >= 137;
               DROP TABLE vector_index_collections;
               ALTER TABLE vector_indexes ADD COLUMN collection_name TEXT NOT NULL DEFAULT '';
               ALTER TABLE vector_indexes ADD COLUMN memory_count INTEGER;
               ALTER TABLE vector_indexes ADD COLUMN vector_count INTEGER NOT NULL DEFAULT 0;
               INSERT INTO vector_indexes
                   (id, fingerprint, collection_name, state, adopted, dimension, memory_count, vector_count, created_at)
               VALUES ('in-use', 'f', 'memories-f', 'active', 0, 3, 5, 5, '2026-10-14T00:00:00+00:00'),
                      ('adopted', 'g', 'memories', 'retired', 1, 3, NULL, 2, '2026-10-13T00:00:00+00:00');"""
        )
        connection.commit()

    upgraded = Database(str(path))
    await upgraded.connect()
    try:
        assert (await upgraded.get_active_vector_index())["collections"] == {
            MEMORY_CORPUS: {"collection_name": "memories-f", "item_count": 5, "vector_count": 5},
            PASSAGE_CORPUS: {"collection_name": "passages-f", "item_count": None, "vector_count": 0},
        }
        (retired,) = await upgraded.list_vector_indexes("retired")
        assert {corpus: c["collection_name"] for corpus, c in retired["collections"].items()} == {
            MEMORY_CORPUS: "memories",
            PASSAGE_CORPUS: "passages",
        }
        columns = {row[1] for row in await table_rows(upgraded, "PRAGMA table_info(vector_indexes)")}
        assert not columns & {"collection_name", "memory_count", "vector_count"}
    finally:
        await upgraded.close()


async def test_a_vector_query_applies_project_mode_and_the_facets_before_its_limit(db, collection, provider) -> None:
    await db.upsert_source(
        "src-2", "notion", "Runbook", "{}", "workspace", "alice",
        created_by_user_id="alice", project_binding={"mode": "fixed", "project_key": "OPS"},
    )
    await db.record_source_projection(page_projection(
        "run-2", "rev-2", "# Runbook\n\nThe ops rota.\n", unit="unit-2", source_id="src-2",
        observed_at="2026-09-01T00:00:00Z",
    ))
    await _delivery(db, collection, provider).deliver_once()

    async def open_index() -> VectorCollection:
        return VectorCollection(collection=collection, fingerprint=None)

    vectors = SqlitePassageVectorStore(open_index)
    runbook = [passage_id("rev-2", 0)]
    guide = {passage_id("rev-1", 0), passage_id("rev-1", 1)}

    # The query is a guide passage's own vector, so unfiltered a guide passage comes first.
    query = [float(value) for value in collection.get(ids=[passage_id("rev-1", 0)], include=["embeddings"])["embeddings"][0]]

    async def nearest(scope=ALICE, *, source_filter=None, time_range=None, limit=1) -> list[str]:
        hits = await vectors.query(query, scope, limit, source_filter=source_filter, time_range=time_range)
        return [identifier for identifier, _ in hits]

    assert (await nearest())[0] in guide
    assert await nearest(source_filter=MemorySourceFilter(source_ids=("src-2",))) == runbook
    assert await nearest(time_range=MemoryTimeRange(after=datetime(2026, 8, 1, tzinfo=timezone.utc))) == runbook
    assert await nearest(time_range=MemoryTimeRange(before=datetime(2026, 7, 1, tzinfo=timezone.utc))) == []
    assert set(await nearest(replace(ALICE, scope_mode="project", active_project="PAYR"), limit=10)) == guide
    assert await nearest(replace(ALICE, scope_mode="project", active_project="OPS"), limit=10) == runbook
    # A facet passages do not carry admits none.
    by_repository = MemorySourceFilter(repo_identifiers=("github.example.com/acme/payroll",))
    assert await nearest(source_filter=by_repository, limit=10) == []
    memory_time = MemoryTimeRange(after=datetime(2020, 1, 1, tzinfo=timezone.utc), date_type="memory_updated_at")
    assert await nearest(time_range=memory_time, limit=10) == []


async def test_a_rate_limited_slice_fails_as_a_whole_without_a_request_per_passage(db, collection, provider) -> None:
    provider.rate_limited = True
    runtime = provider.runtime(timeout_s=0.3, retry_pauses_s=(0.05,))

    result = await PassageVectorDelivery(SqlitePassageStore(db), SqliteVectorStore(collection), runtime).deliver_once()

    assert (result.attempted_tasks, result.delivered_tasks, result.failed_tasks) == (2, 0, 2)
    # Every request carried the whole slice; none was sent for one passage.
    assert {len(request) for request in provider.requests} == {2}
    assert {status for status, _ in (await _attempts(db)).values()} == {"failed"}


async def test_a_rate_limit_pause_past_the_deadline_fails_the_slice_without_a_request(db, collection, provider) -> None:
    from memforge.llm.request_concurrency import concurrency_for

    runtime = provider.runtime(timeout_s=0.3)
    limit = concurrency_for(runtime.settings.invocation)
    async with limit.slot() as slot:
        limit.throttled(slot, retry_after_s=30.0)

    result = await PassageVectorDelivery(SqlitePassageStore(db), SqliteVectorStore(collection), runtime).deliver_once()

    assert (result.attempted_tasks, result.failed_tasks) == (2, 2)
    assert provider.requests == []
    assert {status for status, _ in (await _attempts(db)).values()} == {"failed"}

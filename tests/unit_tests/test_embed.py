import pytest

import embed


class FakeVector:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class FakeMatrix:
    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(FakeVector(row) for row in self.rows)


class FakeModel:
    def __init__(self, matrix=None):
        self.matrix = matrix or FakeMatrix([[0.1, 0.2]])
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        return self.matrix


class FakeCursor:
    def __init__(self):
        self.executed = []
        self.records = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, statement, params=None):
        self.executed.append((statement, params))

    def executemany(self, statement, records):
        self.records = records


class FakeConnection:
    def __init__(self):
        self.cursor_instance = FakeCursor()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def cursor(self):
        return self.cursor_instance


def make_store(model):
    store = embed.EmbeddingStore.__new__(embed.EmbeddingStore)
    store.model = model
    store.dimension = 2
    return store


def test_store_chunks_skips_empty_input(monkeypatch):
    model = FakeModel()
    store = make_store(model)
    monkeypatch.setattr(embed, "ensure_embedding_schema", lambda dimension: None)
    monkeypatch.setattr(embed.psycopg, "connect", lambda **kwargs: pytest.fail("unexpected DB connection"))

    assert store.store_chunks([], 7) is None
    assert model.calls == []


def test_store_chunks_persists_content_source_and_page_metadata(monkeypatch):
    model = FakeModel(FakeMatrix([[0.1, 0.2], [0.3, 0.4]]))
    store = make_store(model)
    connection = FakeConnection()
    monkeypatch.setattr(embed.psycopg, "connect", lambda **kwargs: connection)
    monkeypatch.setattr(embed, "register_vector", lambda conn: None)
    monkeypatch.setattr(embed, "ensure_embedding_schema", lambda dimension: None)
    chunks = [
        {"chunk_id": 4, "text": "First", "page_start": 1, "page_end": 2},
        {"chunk_id": 5, "text": "Second", "page_start": 3, "page_end": 3},
    ]

    store.store_chunks(chunks, 42)

    assert model.calls[0][0] == ["First", "Second"]
    assert model.calls[0][1]["normalize_embeddings"] is True
    records = connection.cursor_instance.records
    assert [record[:4] for record in records] == [
        (4, "First", 1, 2),
        (5, "Second", 3, 3),
    ]
    for record, expected in zip(records, [[0.1, 0.2], [0.3, 0.4]]):
        assert record[4].to_list() == pytest.approx(expected)
    assert [record[5] for record in records] == [42, 42]
    assert connection.cursor_instance.executed == []


def test_store_chunks_rejects_wrong_embedding_dimension_before_connect(monkeypatch):
    model = FakeModel(FakeMatrix([[0.1, 0.2, 0.3]]))
    store = make_store(model)
    monkeypatch.setattr(embed, "ensure_embedding_schema", lambda dimension: None)
    monkeypatch.setattr(embed.psycopg, "connect", lambda **kwargs: pytest.fail("DB should not be reached"))

    with pytest.raises(ValueError, match="Expected 2 dimensions"):
        store.store_chunks([{"chunk_id": 1, "text": "content"}], 7)


def test_store_chunks_retries_transient_embedding_failure(monkeypatch):
    class FlakyModel:
        def __init__(self):
            self.calls = 0

        def encode(self, texts, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("temporary encoding failure")
            return FakeMatrix([[0.1, 0.2]])

    monkeypatch.setenv("MAX_ATTEMPTS", "2")
    monkeypatch.setenv("RETRY_DELAY_SECONDS", "0")
    model = FlakyModel()
    store = make_store(model)
    connection = FakeConnection()
    monkeypatch.setattr(embed.psycopg, "connect", lambda **kwargs: connection)
    monkeypatch.setattr(embed, "register_vector", lambda conn: None)
    monkeypatch.setattr(embed, "ensure_embedding_schema", lambda dimension: None)

    store.store_chunks([{"chunk_id": 1, "text": "content"}], 7)

    assert model.calls == 2


def test_store_chunks_does_not_retry_invalid_embedding_dimension(monkeypatch):
    model = FakeModel(FakeMatrix([[0.1, 0.2, 0.3]]))
    store = make_store(model)
    monkeypatch.setattr(embed, "ensure_embedding_schema", lambda dimension: None)
    monkeypatch.setattr(embed.psycopg, "connect", lambda **kwargs: pytest.fail("DB should not be reached"))

    with pytest.raises(ValueError, match="Expected 2 dimensions"):
        store.store_chunks([{"chunk_id": 1, "text": "content"}], 7)


def test_store_chunks_propagates_database_errors(monkeypatch):
    store = make_store(FakeModel())
    monkeypatch.setattr(embed, "register_vector", lambda conn: None)
    monkeypatch.setattr(embed, "ensure_embedding_schema", lambda dimension: None)
    monkeypatch.setattr(
        embed.psycopg,
        "connect",
        lambda **kwargs: (_ for _ in ()).throw(OSError("database unavailable")),
    )

    with pytest.raises(OSError, match="database unavailable"):
        store.store_chunks([{"chunk_id": 1, "text": "content"}], 7)

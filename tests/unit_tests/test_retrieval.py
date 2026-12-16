from array import array

import pytest

import retrival
from configs import database


class FakeModel:
    def __init__(self):
        self.calls = []

    def encode(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return array("f", [0.1, 0.2])


class FakeCursor:
    def __init__(self, vector_rows, keyword_rows):
        self.vector_rows = vector_rows
        self.keyword_rows = keyword_rows
        self.rows = []
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, statement, params=None):
        self.executed.append((statement, params))
        if "information_schema.columns" in statement:
            self.rows = [("document_id",), ("owner_username",), ("source",)]
        elif "SELECT EXISTS" in statement:
            self.rows = [(False,)]
        elif "to_regclass" in statement:
            self.rows = self.vector_rows
        else:
            self.rows = self.keyword_rows if "content_tsv @@" in statement else self.vector_rows

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class FakeConnection:
    def __init__(self, vector_rows, keyword_rows):
        self.cursor_instance = FakeCursor(vector_rows, keyword_rows)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def cursor(self):
        return self.cursor_instance

    def commit(self):
        self.committed = True


def test_build_tsquery_deduplicates_case_insensitively():
    assert retrival.build_tsquery("What can landlord LANDLORD do?") == (
        "What | can | landlord | do"
    )
    assert retrival.build_tsquery("a I") == ""


def test_reciprocal_rank_fusion_combines_ranked_lists():
    fused = retrival.reciprocal_rank_fusion([1, 2], [2, 3])

    assert [item_id for item_id, _ in fused] == [2, 1, 3]
    assert fused[0][1] > fused[1][1] > fused[2][1]


def test_ensure_fts_column_skips_when_table_does_not_exist(monkeypatch):
    monkeypatch.setattr(retrival, "_fts_ready", False)
    monkeypatch.setattr(database, "ensure_auth_schema", lambda: None)
    connection = FakeConnection([(None,)], [])
    connection.committed = False

    retrival.ensure_fts_column(connection)

    assert len(connection.cursor_instance.executed) == 1
    assert connection.committed is False
    assert retrival._fts_ready is False


def test_ensure_fts_column_creates_column_and_index(monkeypatch):
    monkeypatch.setattr(retrival, "_fts_ready", False)
    monkeypatch.setattr(database, "ensure_auth_schema", lambda: None)
    connection = FakeConnection([("document_embeddings",)], [])
    connection.committed = False

    retrival.ensure_fts_column(connection)

    statements = [statement for statement, _ in connection.cursor_instance.executed]
    assert len(statements) == 14
    assert "ALTER TABLE document_embeddings" in statements[2]
    assert "information_schema.columns" in statements[3]
    assert "INSERT INTO documents" in statements[4]
    assert "UPDATE document_embeddings AS embedding" in statements[5]
    assert "FOREIGN KEY (document_id) REFERENCES documents(id)" in statements[9]
    assert "CREATE INDEX IF NOT EXISTS document_embeddings_document_idx" in statements[10]
    assert "DROP COLUMN owner_username" in statements[11]
    assert "DROP COLUMN source" in statements[12]
    assert "CREATE INDEX IF NOT EXISTS document_embeddings_tsv_idx" in statements[13]
    assert connection.committed is True
    assert retrival._fts_ready is True


def test_ensure_fts_column_returns_when_already_ready(monkeypatch):
    monkeypatch.setattr(retrival, "_fts_ready", True)

    retrival.ensure_fts_column(object())


def test_search_retries_transient_query_embedding_failure(monkeypatch):
    monkeypatch.setenv("MAX_ATTEMPTS", "2")
    monkeypatch.setenv("RETRY_DELAY_SECONDS", "0")

    class FlakyModel:
        def __init__(self):
            self.calls = 0

        def encode(self, query, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("temporary embedding failure")
            return array("f", [0.1, 0.2])

    vector_rows = [(1, 11, "one.pdf", "Result", 1, 1, 0.2)]
    model = FlakyModel()
    connection = FakeConnection(vector_rows, [])
    monkeypatch.setattr(retrival.psycopg, "connect", lambda **kwargs: connection)
    monkeypatch.setattr(retrival, "register_vector", lambda conn: None)
    monkeypatch.setattr(retrival, "ensure_fts_column", lambda conn: None)

    retriever = retrival.Retriever(model, use_reranker=False)
    results = retriever.search("landlord", user_id=1, top_k=1, candidates=1)

    assert len(results) == 1
    assert model.calls == 2


def test_search_rejects_blank_query_before_embedding():
    model = FakeModel()
    retriever = retrival.Retriever(model, use_reranker=False)

    with pytest.raises(ValueError, match="cannot be empty"):
        retriever.search("  ", user_id=1)

    assert model.calls == []


def test_search_fuses_candidates_and_returns_rank_metadata(monkeypatch):
    vector_rows = [
        (1, 11, "one.pdf", "Vector result", 1, 1, 0.2),
        (2, 22, "two.pdf", "Shared result", 2, 3, 0.4),
    ]
    keyword_rows = [
        (2, 22, "two.pdf", "Shared result", 2, 3, 0.4),
        (3, 33, "three.pdf", "Keyword result", None, None, 0.7),
    ]
    model = FakeModel()
    connection = FakeConnection(vector_rows, keyword_rows)
    monkeypatch.setattr(retrival.psycopg, "connect", lambda **kwargs: connection)
    monkeypatch.setattr(retrival, "register_vector", lambda conn: None)
    monkeypatch.setattr(retrival, "ensure_fts_column", lambda conn: None)

    retriever = retrival.Retriever(model, use_reranker=False)
    results = retriever.search("landlord rights", user_id=1, top_k=2, candidates=5)

    assert [item["id"] for item in results] == [2, 1]
    assert results[0]["vector_rank"] == 2
    assert results[0]["keyword_rank"] == 1
    assert results[0]["similarity"] == 0.6
    assert results[1]["vector_rank"] == 1
    assert results[1]["keyword_rank"] is None
    assert results[1]["content"] == "Vector result"
    assert model.calls[0][0] == "landlord rights"
    assert len(connection.cursor_instance.executed) == 2
    assert all("document.user_id = %s" in query for query, _ in connection.cursor_instance.executed)
    assert connection.cursor_instance.executed[0][1][1] == 1
    assert connection.cursor_instance.executed[1][1][1] == 1


def test_search_uses_reranker_when_enabled(monkeypatch):
    vector_rows = [
        (1, 11, "one.pdf", "First result", 1, 1, 0.2),
        (2, 22, "two.pdf", "Second result", 2, 2, 0.4),
    ]
    model = FakeModel()
    connection = FakeConnection(vector_rows, [])
    monkeypatch.setattr(retrival.psycopg, "connect", lambda **kwargs: connection)
    monkeypatch.setattr(retrival, "register_vector", lambda conn: None)
    monkeypatch.setattr(retrival, "ensure_fts_column", lambda conn: None)

    class FakeReranker:
        def __init__(self):
            self.query = None
            self.candidates = None

        def rerank(self, query, candidates):
            self.query = query
            self.candidates = candidates
            return list(reversed(candidates))

    reranker = FakeReranker()
    retriever = retrival.Retriever(model, reranker=reranker)

    results = retriever.search("landlord", user_id=1, top_k=1, candidates=2)

    assert reranker.query == "landlord"
    assert len(reranker.candidates) == 2
    assert results == list(reversed(reranker.candidates))[:1]

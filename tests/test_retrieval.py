from array import array

import pytest

import retrival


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
        self.rows = self.keyword_rows if "WHERE content_tsv" in statement else self.vector_rows

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self, vector_rows, keyword_rows):
        self.cursor_instance = FakeCursor(vector_rows, keyword_rows)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def cursor(self):
        return self.cursor_instance


def test_build_tsquery_deduplicates_case_insensitively():
    assert retrival.build_tsquery("What can landlord LANDLORD do?") == (
        "What | can | landlord | do"
    )
    assert retrival.build_tsquery("a I") == ""


def test_reciprocal_rank_fusion_combines_ranked_lists():
    fused = retrival.reciprocal_rank_fusion([1, 2], [2, 3])

    assert [item_id for item_id, _ in fused] == [2, 1, 3]
    assert fused[0][1] > fused[1][1] > fused[2][1]


def test_search_rejects_blank_query_before_embedding():
    model = FakeModel()
    retriever = retrival.Retriever(model, use_reranker=False)

    with pytest.raises(ValueError, match="cannot be empty"):
        retriever.search("  ")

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
    results = retriever.search("landlord rights", top_k=2, candidates=5)

    assert [item["id"] for item in results] == [2, 1]
    assert results[0]["vector_rank"] == 2
    assert results[0]["keyword_rank"] == 1
    assert results[0]["similarity"] == 0.6
    assert results[1]["vector_rank"] == 1
    assert results[1]["keyword_rank"] is None
    assert results[1]["content"] == "Vector result"
    assert model.calls[0][0] == "landlord rights"
    assert len(connection.cursor_instance.executed) == 2

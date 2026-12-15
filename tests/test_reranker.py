import pytest

from reranker import CrossEncoderReranker


class FakeCrossEncoder:
    def __init__(self, scores):
        self.scores = scores
        self.pairs = None

    def predict(self, pairs, **kwargs):
        self.pairs = pairs
        return self.scores


def test_rerank_formats_candidates_and_sorts_by_score():
    model = FakeCrossEncoder([0.2, 0.9])
    candidates = [
        {"source": "/docs/first.pdf", "page_start": 2, "page_end": 4, "content": "First"},
        {"source": "second.pdf", "page": 7, "content": "Second"},
    ]
    reranker = CrossEncoderReranker(model=model)

    results = reranker.rerank("query", candidates)

    assert [item["content"] for item in results] == ["Second", "First"]
    assert [item["rerank_score"] for item in results] == [0.9, 0.2]
    assert model.pairs == [
        ("query", "Source: first.pdf\nPage: 2-4\nContent:\nFirst"),
        ("query", "Source: second.pdf\nPage: 7\nContent:\nSecond"),
    ]
    assert candidates[0] == {
        "source": "/docs/first.pdf",
        "page_start": 2,
        "page_end": 4,
        "content": "First",
    }


def test_rerank_returns_empty_without_loading_model():
    reranker = CrossEncoderReranker(model=None)

    assert reranker.rerank("query", []) == []


def test_rerank_rejects_mismatched_score_count():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder([0.5]))

    with pytest.raises(ValueError, match="different number of scores"):
        reranker.rerank("query", [{"content": "one"}, {"content": "two"}])


def test_rerank_rejects_multiple_scores_per_candidate():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder([[0.5, 0.6]]))

    with pytest.raises(ValueError, match="one relevance score"):
        reranker.rerank("query", [{"content": "one"}])


def test_reranker_requires_positive_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        CrossEncoderReranker(batch_size=0)

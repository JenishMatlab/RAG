from array import array

import pytest
import sys
from types import ModuleType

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


def test_rerank_converts_array_like_scores():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder(array("f", [0.75])))

    results = reranker.rerank("query", [{"content": "one"}])

    assert results[0]["rerank_score"] == 0.75


def test_rerank_wraps_scalar_score():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder(0.75))

    results = reranker.rerank("query", [{"content": "one"}])

    assert results[0]["rerank_score"] == 0.75


def test_rerank_unwraps_single_score_per_candidate():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder([[0.75]]))

    results = reranker.rerank("query", [{"content": "one"}])

    assert results[0]["rerank_score"] == 0.75


def test_get_model_loads_and_caches_cross_encoder(monkeypatch):
    monkeypatch.setattr(CrossEncoderReranker, "_models", {})
    calls = []
    model =FakeCrossEncoder([0.1, 0.2])

    def fake_cross_encoder(model_name, max_length):
        calls.append((model_name, max_length))
        return model

    fake_module = ModuleType("sentence_transformers")
    fake_module.CrossEncoder = fake_cross_encoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    first = CrossEncoderReranker(model_name="test-reranker")
    loaded = first._get_model()
    second = CrossEncoderReranker(model_name="test-reranker")

    assert loaded is model
    assert second._get_model() is loaded
    assert calls == [("test-reranker", 512)]

def test_rerank_retries_transient_inference_failure(monkeypatch):
    monkeypatch.setenv("MAX_ATTEMPTS", "2")
    monkeypatch.setenv("RETRY_DELAY_SECONDS", "0")

    class FlakyCrossEncoder:
        def __init__(self):
            self.calls = 0

        def predict(self, pairs, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("temporary reranker failure")
            return [0.8]

    model = FlakyCrossEncoder()
    reranker = CrossEncoderReranker(model=model)

    results = reranker.rerank("query", [{"content": "candidate"}])

    assert results[0]["rerank_score"] == 0.8
    assert model.calls == 2


def test_reranker_requires_positive_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        CrossEncoderReranker(batch_size=0)

import logging
import threading
import time
import os
from utils.retry_utils import retry_sync, is_model_retryable
from dotenv import load_dotenv
load_dotenv()
from pathlib import Path

logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("RERANKER_MODEL_NAME")


class CrossEncoderReranker:
    _models = {}
    _model_lock = threading.Lock()

    def __init__(self, model_name=MODEL_NAME, batch_size=16, model=None):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = model

    def _get_model(self):
        if self._model is not None:
            return self._model

        with self._model_lock:
            if self.model_name not in self._models:
                from sentence_transformers import CrossEncoder

                self._models[self.model_name] = retry_sync(
                    lambda: CrossEncoder(
                        self.model_name,
                        max_length=512,
                    ),
                    is_model_retryable,
                    "Reranker model loading",
                )
            self._model = self._models[self.model_name]

        return self._model

    @staticmethod
    def _format_candidate(candidate):
        source_value = candidate.get("source")
        source = Path(str(source_value)).name if source_value else "unknown source"
        page_start = candidate.get("page_start", candidate.get("page"))
        page_end = candidate.get("page_end")

        if page_start is None:
            page = "unknown"
        elif page_end is not None and page_end != page_start:
            page = f"{page_start}-{page_end}"
        else:
            page = str(page_start)

        return (
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content:\n{candidate.get('content', '')}"
        )

    def rerank(self, query, candidates):
        if not candidates:
            return []

        pairs = [
            (query, self._format_candidate(candidate))
            for candidate in candidates
        ]
        start_time = time.perf_counter()
        raw_scores = retry_sync(
            lambda: self._get_model().predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            ),
            is_model_retryable,
            "Reranker inference",
        )

        if hasattr(raw_scores, "tolist"):
            raw_scores = raw_scores.tolist()
        if not isinstance(raw_scores, (list, tuple)):
            raw_scores = [raw_scores]
        if len(raw_scores) != len(candidates):
            raise ValueError(
                "Cross-encoder returned a different number of scores "
                "than candidates"
            )

        scored_candidates = []
        for candidate, score in zip(candidates, raw_scores):
            if isinstance(score, (list, tuple)):
                if len(score) != 1:
                    raise ValueError(
                        "Expected one relevance score per candidate"
                    )
                score = score[0]
            scored_candidates.append(
                {**candidate, "rerank_score": float(score)}
            )

        ranked = sorted(
            scored_candidates,
            key=lambda candidate: candidate["rerank_score"],
            reverse=True,
        )
        logger.info(
            "Cross-encoder reranking completed | Candidates: %d | Latency: %.3f seconds",
            len(candidates),
            time.perf_counter() - start_time,
        )
        return ranked
import json
import time
from pydantic import BaseModel
from opentelemetry import trace
from retrival import Retriever
from llm import generator
from embed import EmbeddingStore
from reranker import CrossEncoderReranker
from dotenv import load_dotenv
from pathlib import Path
from configs.logging_config import setup_logging
from app.services.chat_services import save_chat
setup_logging()
import logging

logger = logging.getLogger(__name__)
load_dotenv()

tracer = trace.get_tracer("rag")


class AnswerResponse(BaseModel):
    Answer: str
    Source: list[str]

    class Config:
        populate_by_name = True


def retrieve_chunks(query, user_id):
    with tracer.start_as_current_span("rag.retrieval") as retrieval_span:
        embedding_store = EmbeddingStore()
        retriever = Retriever(embedding_store.model, use_reranker=False)
        retrieval_start = time.perf_counter()
        results = retriever.search(query, user_id=user_id, top_k=20)
        retrieval_span.set_attribute("retrieval.chunk_count", len(results))
        retrieval_span.set_attribute(
            "retrieval.chunks",
            json.dumps(results, ensure_ascii=False, default=str),
        )
        retrieval_span.set_attribute(
            "retrieval.search_latency_seconds",
            round(time.perf_counter() - retrieval_start, 2),
        )

    ce = CrossEncoderReranker()
    with tracer.start_as_current_span("rag.reranker") as reranker_span:
        reranker_start = time.perf_counter()
        reranked_results = ce.rerank(query, results)[:5]
        reranker_span.set_attribute("reranker.model", str(ce.model_name))
        reranker_span.set_attribute("reranker.input_count", len(results))
        reranker_span.set_attribute("reranker.output_count", len(reranked_results))
        reranker_span.set_attribute(
            "reranker.chunks",
            json.dumps(reranked_results, ensure_ascii=False, default=str),
        )
        reranker_span.set_attribute(
            "reranker.latency_seconds",
            round(time.perf_counter() - reranker_start, 2),
        )
    results = reranked_results
    content = [item["content"] for item in results]
    return content,results

def generate_answer(query, user_id):
    answer_start = time.perf_counter()
    with tracer.start_as_current_span("rag.answer") as answer_span:
        answer_span.set_attribute("query.length_chars", len(query))
        content,metadata = retrieve_chunks(query, user_id)
        generated_answer = generator(content,query)
        source =[Path(item["source"]).name for item in metadata]
        chunks_id =[item["chunk_id"] for item in metadata]
        chunks = [item["content"] for item in metadata]
        answer_span.set_attribute("answer.chunk_count", len(metadata))
        answer_span.set_attribute("answer.source_count", len(set(source)))
        answer_span.set_attribute("answer.length_chars", len(generated_answer))
        answer_span.set_attribute(
            "answer.total_latency_seconds",
            round(time.perf_counter() - answer_start, 2),
        )
        response = AnswerResponse(
            Answer=generated_answer,
            Source=list(dict.fromkeys(source)),
        )
        save_chat(user_id, query, response.Answer, response.Source)
        return response

import os
import json
import time
from groq import Groq
from dotenv import load_dotenv
load_dotenv()

from opentelemetry import trace
from utils.prompt_templates import load_system_prompt
import logging
from configs.logging_config import setup_logging
from utils.retry_utils import RetryExhausted, retry_sync, is_groq_retryable
setup_logging()

logger = logging.getLogger(__name__)
tracer = trace.get_tracer("rag")

SYSTEM_PROMPT = load_system_prompt()
api_key=os.environ.get("GROQ_API_KEY")
GROQ_MODEL_NAME=os.environ.get("GROQ_MODEL_NAME")

client = Groq(
    api_key=api_key,
    max_retries=0,
)

MAX_ATTEMPTS = int(os.getenv("MAX_ATTEMPTS",5))
RETRY_DELAY_SECONDS = int(os.getenv("RETRY_DELAY_SECONDS",5))

def _parse_answer(content):
    parsed = json.loads(content)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("Answer"), str):
        raise ValueError("Groq response does not contain a string Answer field")
    return parsed["Answer"]


def generator(context, question):
    with tracer.start_as_current_span("rag.answer_generation") as span:
        span.set_attribute("llm.model", str(GROQ_MODEL_NAME))
        span.set_attribute(
            "generation.context_chunk_count",
            len(context) if isinstance(context, (list, tuple)) else 1,
        )
        if not context:
            logger.info("No context is provided")
            answer = "I cannot answer because the retrieved context is empty."
            span.set_attribute("generation.answer_length_chars", len(answer))
            return answer

        context_text = "\n\n---\n\n".join(map(str, context)) if isinstance(context, (list, tuple)) else str(context)
        span.set_attribute("generation.context_length_chars", len(context_text))

        logger.info(f"Model: {GROQ_MODEL_NAME}")
        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": f"""Context:
                    {context_text}
            
                    Question:
                    {question}
                    """
            }
        ]

        def generate_once():
            response = client.chat.completions.create(
                model=GROQ_MODEL_NAME,
                messages=messages,
                temperature=float(os.getenv("TEMPERATURE", 0.5)),
                max_completion_tokens=1024,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content
            return _parse_answer(content)

        def on_retry(attempt, retry_delay, exc):
            span.add_event(
                "llm.retry",
                attributes={
                    "attempt": attempt,
                    "retry_delay_seconds": retry_delay,
                    "error_type": type(exc).__name__,
                },
            )

        def is_llm_retryable(exc):
            malformed_json = isinstance(
                exc,
                (json.JSONDecodeError, AttributeError, TypeError, ValueError),
            )
            return malformed_json or is_groq_retryable(exc)

        try:
            answer = retry_sync(
                generate_once,
                is_llm_retryable,
                "Groq answer generation",
                sleep=time.sleep,
                on_retry=on_retry,
            )
        except RetryExhausted as exc:
            raise RuntimeError(
                f"Groq answer generation failed after {exc.max_attempts} attempts: "
                f"{type(exc.original_exception).__name__}: "
                f"{str(exc.original_exception)[:300]}"
            ) from exc.original_exception

        span.set_attribute("generation.answer_length_chars", len(answer))
        return answer

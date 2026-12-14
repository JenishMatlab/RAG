import os
from groq import Groq
from dotenv import load_dotenv
load_dotenv()
from opentelemetry import trace
from prompt_templates import load_system_prompt
import logging
from configs.logging_config import setup_logging
setup_logging()

logger = logging.getLogger(__name__)
tracer = trace.get_tracer("rag")

SYSTEM_PROMPT = load_system_prompt()
api_key=os.environ.get("GROQ_API_KEY")
GROQ_MODEL_NAME=os.environ.get("GROQ_MODEL_NAME")

client = Groq(
    api_key=api_key,
)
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
        response=client.chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=[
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
            ],
            temperature=0.7,
            max_completion_tokens=1024
        )
        answer = response.choices[0].message.content
        span.set_attribute("generation.answer_length_chars", len(answer or ""))
        return answer

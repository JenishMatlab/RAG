import os
from groq import Groq
from dotenv import load_dotenv
load_dotenv()
from prompt_templates import load_system_prompt
import logging
from logging_config import setup_logging
setup_logging()

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = load_system_prompt()
api_key=os.environ.get("GROQ_API_KEY")
GROQ_MODEL_NAME=os.environ.get("GROQ_MODEL_NAME")

client = Groq(
    api_key=api_key,
)
def generator(context, question):
    if not context:
        logger.info("No context is provided")
        return "I cannot answer because the retrieved context is empty."

    context_text = "\n\n---\n\n".join(map(str, context)) if isinstance(context, (list, tuple)) else str(context)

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
    return response.choices[0].message.content

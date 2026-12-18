import os
from utils.prompt_templates import load_router_prompt
from app.schemas.router_schema import RouterOutput
from groq import Groq
from dotenv import load_dotenv
load_dotenv()

model_name = os.getenv("TOOL_ROUTER_MODEL_NAME")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
response_format = {
    "type": "json_schema",
    "json_schema": {
        "name": "router_output",
        "schema": RouterOutput.model_json_schema(),
        "strict": True
    }
}

system_prompt = load_router_prompt()
def route_query(user_query: str):

    messages = [
        {
            "role":"system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_query
        }
    ]

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        response_format=response_format,
        temperature=0
    )

    result = response.choices[0].message.content

    return RouterOutput.model_validate_json(result)
from pydantic import BaseModel,ConfigDict
from typing import Literal

class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str

class RouterArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str | None

class RouterOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool_name: Literal[
        "get_all_documents",
        "generate_answer"
    ]
    arguments: RouterArguments
    reason: str
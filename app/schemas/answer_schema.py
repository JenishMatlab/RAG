from pydantic import BaseModel

class AnswerResponse(BaseModel):
    Answer: str
    Source: list[str]

    class Config:
        populate_by_name = True

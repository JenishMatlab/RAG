
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent
SYSTEM_PROMPT_PATH = BASE_DIR / "prompts" /"SYSTEM_PROMPT.md"
JUDGE_SYSTEM_PATH = BASE_DIR / "prompts" / "JUDGE_LLM.md"


def load_system_prompt():
    with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as file:
        return file.read()

def load_judge_prompt():
    with open(JUDGE_SYSTEM_PATH, "r", encoding="utf-8") as file:
        return file.read()
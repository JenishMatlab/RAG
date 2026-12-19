
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROMPT_DIR = BASE_DIR / "prompts"
SYSTEM_PROMPT_PATH = BASE_DIR / "prompts" /"SYSTEM_PROMPT.md"
JUDGE_SYSTEM_PATH = BASE_DIR / "prompts" / "JUDGE_LLM.md"
ROUTER_PROMPT_PATH = BASE_DIR / "prompts" / "ROUTER.md"


def load_system_prompt():
    with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as file:
        return file.read()

def load_judge_prompt():
    with open(JUDGE_SYSTEM_PATH, "r", encoding="utf-8") as file:
        return file.read()

def load_prompt(filename: str) -> str:
    prompt_path = PROMPT_DIR / filename
    with open(prompt_path, "r", encoding="utf-8") as file:
        return file.read()

def load_router_prompt():
    get_docs_prompt = load_prompt("GET_DOCS.md")
    answer_prompt = load_prompt("ANSWER_GENRATION.md")

    tool_names = f"""
    {get_docs_prompt}

    {answer_prompt}
    """
    router_prompt = load_prompt("ROUTER.md")

    final_prompt = router_prompt.replace(
        "{tool_names}",
        tool_names
    )

    return final_prompt
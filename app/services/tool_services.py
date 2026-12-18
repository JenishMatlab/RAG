
from app.services.document_services import get_all_documents
from app.services.generation_services import generate_answer
from configs.auth_config import UserInDB
from components.tool_router import route_query


def execute_tool(tool_info, user_id):
    tool_name = tool_info.tool_name
    arguments = tool_info.arguments
    if tool_name == "get_all_documents":
        result = get_all_documents(user_id)

    elif tool_name == "generate_answer":
        question = arguments.question
        result = generate_answer(
            question,
            user_id
        )

    else:
        raise ValueError(f"Unknown tool: {tool_name}")

    return result


def handle_query(user_query: str,user_id: int) -> UserInDB:
    tool_info = route_query(user_query)

    print("Selected Tool:", tool_info.tool_name)
    print("Arguments:", tool_info.arguments)
    print("Reason:", tool_info.reason)
    result = execute_tool(tool_info,user_id)

    return {
        "tool_name": tool_info.tool_name,
        "result": result,
        "reason": tool_info.reason,
    }
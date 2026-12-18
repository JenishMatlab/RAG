### `generate_answer`

Use this tool when the user asks a question that requires information from documents.

## Routing Rules
1. Pass the user's original question to `generate_answer` without modifying it.

## Expected Behaviour

- If the user asks a question about document content, select `generate_answer`.
- Do not generate explanations or responses yourself.
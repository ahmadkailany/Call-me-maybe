from typing import Any

def build_router_prompt(user_prompt: str, functions: list[Any]) -> str:
    """Builds the Step 1 context to help the LLM choose the correct function."""
    router_context = "Task: Identify the correct function for the user request.\n\nAvailable Functions:\n"
    for f in functions:
        router_context += f"- {f.name}: {f.description}\n"
   
    router_context += f"\nUser Request: {user_prompt}\nFunction Name:"
    return router_context


def build_extractor_prompt(user_prompt: str, current_function: Any) -> str:
    """Builds the Phase 2 context with deterministic JSON rules and edge cases."""
    
    tools_json = f"- {current_function.name}: {current_function.description}\n"
    for p_name, p_def in current_function.parameters.items():
        tools_json += f"    * {p_name} ({p_def.type})\n"

    system_prompt = r"""[SYSTEM_INSTRUCTION]
You are a deterministic JSON generator for tool selection.
Rules:
- Extract parameter values EXACTLY as they appear in the user query. Copy them literally.
- For string parameters, extract the exact text from the query, preserving every character.
- For number parameters, output numbers as floats.
- For regex parameters, use the simplest standard regex pattern (e.g. use \d+ not [0-9]+).
- SPECIAL CASE 1: For regex vowels, use exactly [aeiouAEIOU].
- SPECIAL CASE: If the user asks for "asterisks" (plural), you MUST output exactly ONE asterisk: "*"

[AVAILABLE_TOOLS]
""" + tools_json + r"""
[EXAMPLES]

Query: "Replace all digits in 'abc 42' with X"
Output: {"prompt": "Replace all digits in 'abc 42' with X", "name": "fn_substitute_string_with_regex", "parameters": {"source_string": "abc 42", "regex": "\d+", "replacement": "X"}}

Query: "Replace all vowels in 'Programming is fun' with asterisks"
Output: {"prompt": "Replace all vowels in 'Programming is fun' with asterisks", "name": "fn_substitute_string_with_regex", "parameters": {"source_string": "Programming is fun", "regex": "[aeiouAEIOU]", "replacement": "*"}}
"""
    
    system_prompt += (
        f'\nQuery: "{user_prompt}"\n'
        f'Output: {{"prompt": "{user_prompt}", "name": "{current_function.name}", "parameters": {{'
    )
    
    return system_prompt
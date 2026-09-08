from typing import Any


def build_router_prompt(user_prompt: str, functions: list[Any]) -> str:
    """
    Builds the Step 1 context to help the LLM choose the correct function.
    """
    r_context = "Task: Identify the correct function for the user request."
    r_context += "\n\nAvailable Functions:\n"
    for f in functions:
        r_context += f"- {f.name}: {f.description}\n"

    r_context += f"\nUser Request: {user_prompt}\nFunction Name:"
    return r_context


def build_extractor_prompt(user_prompt: str, current_function: Any) -> str:
    """
    Builds the Phase 2 context with deterministic JSON rules and edge cases.
    """

    tools_json = f"- {current_function.name}: {current_function.description}\n"
    for p_name, p_def in current_function.parameters.items():
        tools_json += f"    * {p_name} ({p_def.type})\n"

    system_prompt = r"""[SYSTEM_INSTRUCTION]
You are a deterministic JSON generator for tool selection.
Rules:
"""
    if "regex" in current_function.parameters:
        system_prompt += r"""
- For regex parameters,
use the simplest standard regex pattern (e.g. use \d+ not [0-9]+).
- For regex vowels, use exactly [aeiouAEIOU].
- If the user asks for "asterisks" (plural),
you MUST output exactly ONE asterisk: "*"
"""
    else:
        system_prompt += r"""
- Extract parameter values EXACTLY as they appear in the user input.
Copy them literally.
- For string parameters, extract the exact text from the query,
preserving every character.
- For number parameters, output numbers as floats."""
    system_prompt += r"""
[AVAILABLE_TOOLS]
""" + tools_json + r"""
[EXAMPLES]"""
    if "regex" in current_function.parameters:
        system_prompt += r"""

Input: "Replace all digits in 'abc 42' with X"
Output: {"prompt": "Replace all digits in 'abc 42' with X",
"name": "fn_substitute_string_with_regex", "parameters":
{"source_string": "abc 42", "regex": "\d+", "replacement": "X"}}

Input: "Replace all vowels in 'Programming is fun' with asterisks"
Output: {"prompt": "Replace all vowels in 'Programming is fun' with asterisks",
"name": "fn_substitute_string_with_regex",
"parameters": {"source_string": "Programming is fun",
"regex": "[aeiouAEIOU]", "replacement": "*"}}
"""
    else:
        system_prompt += r"""
        Input: "What is the sum of -2 and -3?"
        Output: {"prompt": "What is the sum of -2 and -3?",
        "name": "fn_sum", "parameters": {"a": -2, "b": -3}}

        Input: "What is the square root of 4?"
        Output: {"prompt": "What is the square root of 4?",
        "name": "fn_sqrt", "parameters": {"x": 4}}

        Input: "Greet shrek"
        Output: {"prompt": "Greet shrek",
        "name": "fn_greet", "parameters": {"name": "shrek"}}

        Input: "Format template: Hello {user}'s profile!"
        Output: {"prompt": "Format template: Hello {user}'s profile!",
        "name": "fn_format_template",
        "parameters": {"template": "Hello {user}'s profile!"}}
       """

    system_prompt += (
        f'\nInput: "{user_prompt}"\n'
        f'Output: {{"prompt": "{user_prompt}", "name": '
        f'"{current_function.name}", "parameters": {{'
    )

    return system_prompt

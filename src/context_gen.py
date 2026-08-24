from typing import Any

def build_router_prompt(user_prompt: str, functions: list[Any]) -> str:
    """Builds the Step 1 context to help the LLM choose the correct function."""
    router_context = "Task: Identify the correct function for the user request.\n\nAvailable Functions:\n"
    for f in functions:
        router_context += f"- {f.name}: {f.description}\n"
        
    router_context += f"\nUser Request: {user_prompt}\nFunction Name:"
    return router_context

def build_extractor_prompt(user_prompt: str, current_function: Any) -> str:
    """Builds the Step 2 context with explicit instructions for the 0.6B model."""
    extractor_context = (
        f"You are extracting parameters for the function '{current_function.name}'.\n"
        f"Description: {current_function.description}\n\n"
        "Parameters required:\n"
    )
    for p_name, p_def in current_function.parameters.items():
        extractor_context += f"  - {p_name} ({p_def.type})\n"
        
    # THE AI CHEAT SHEET: This teaches the 0.6B model how to map words to regex natively!
    # THE AI CHEAT SHEET: Learn by mimicking examples!
    if current_function.name == "fn_substitute_string_with_regex":
            extractor_context += """
    Examples of how to extract parameters for this function:

    User: Replace all numbers in 'I am 20' with NUMBERS
    Call: {"name": "fn_substitute_string_with_regex", "parameters": {"source_string": "I am 20", "regex": "\\d+", "replacement": "NUMBERS"}}

    User: Replace vowels in 'cat' with *
    Call: {"name": "fn_substitute_string_with_regex", "parameters": {"source_string": "cat", "regex": "[aeiouAEIOU]", "replacement": "*"}}

    User: Substitute 'dog' with 'cat' in 'dog bark'
    Call: {"name": "fn_substitute_string_with_regex", "parameters": {"source_string": "dog bark", "regex": "\\bdog\\b", "replacement": "cat"}}
    """
            
    extractor_context += (
        f"\nUser Request: {user_prompt}\n"
        f"Call: {{\"name\": \"{current_function.name}\", \"parameters\": {{"
    )
    
    return extractor_context
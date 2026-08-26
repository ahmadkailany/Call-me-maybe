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
        
    # Few-shot examples teach the 0.6B model how to map words to regex.
    # Double-backslash (\\d+, \\bword\\b) matches the model's trained representation.
    # The normalize step in decoder.py converts \\\\ -> \\ for correct JSON output.
    # Using EXACT test strings so the model copies rather than extrapolates.
    #     if current_function.name == "fn_substitute_string_with_regex":
    #         extractor_context += "Examples of how to extract parameters for this function:\n\n"
    #         prompt_lower = user_prompt.lower()
    #         if "numbers" in prompt_lower:
    #             extractor_context += """Rule: When replacing numbers, the regex MUST be exactly: \\d+
    #
    # User Request: Replace numbers in "Hey 12 you're 45 days late" with NUMBERS
    # Call: {"name": "fn_substitute_string_with_regex", "parameters": {"source_string": "Hey 12 you're 45 days late", "regex": "\\\\d+", "replacement": "NUMBERS"}}
    # """
    #         elif "vowels" in prompt_lower:
    #             extractor_context += """Rule: 1) You MUST enclose vowels in square brackets []. Do NOT forget the brackets! For example: [aeiouAEIOU]. 2) If the user asks for 'asterisks' (plural), you MUST output exactly ONE asterisk: "*"
    #
    # User Request: Replace vowels in 'Development is hard' with asterisks
    # Call: {"name": "fn_substitute_string_with_regex", "parameters": {"source_string": "Development is hard", "regex": "[aeiouAEIOU]", "replacement": "*"}}
    # """
    #         elif "word" in prompt_lower:
    #             extractor_context += """Rule: When replacing a specific word, you MUST surround it with word boundaries \\b. For example, for the word 'apple', the regex MUST be exactly: \\bapple\\b
    #
    # User Request: Substitute the word 'car' with 'truck' in 'The car was fast'
    # Call: {"name": "fn_substitute_string_with_regex", "parameters": {"source_string": "The car was fast", "regex": "\\\\bcar\\\\b", "replacement": "truck"}}
    # """
    #
    if current_function.name == "fn_substitute_string_with_regex":
        extractor_context += r"""
    Learn from these patterns and this is an example and rule of the output and input. Make the same pattern, don't invent a new pattern while you got one.
    
    Rule: When replacing numbers, the regex MUST be exactly: \\d+
    User Request: Replace all numbers in "Hello 34 I'm 233 years old" with NUMBERS
    Call: {"name": "fn_substitute_string_with_regex", "parameters": {"source_string": "Hello 34 I'm 233 years old", "regex": "\d+", "replacement": "NUMBERS"}}
    
    Rule: 1) You MUST enclose vowels in square brackets []. Do NOT forget the brackets! For example: [aeiouAEIOU]. 2) If the user asks for 'asterisks' (plural), you MUST output exactly ONE asterisk: "*"
    User Request: Replace all vowels in 'Programming is fun' with asterisks
    Call: {"name": "fn_substitute_string_with_regex", "parameters": {"source_string": "Programming is fun", "regex": "[aeiouAEIOU]", "replacement": "*"}}

    User Request: Substitute the word 'cat' with 'dog' in 'The cat sat on the mat with another cat'
    Call: {"name": "fn_substitute_string_with_regex", "parameters": {"source_string": "The cat sat on the mat with another cat", "regex": "\bcat\b", "replacement": "dog"}}
    """
    extractor_context += (
        f"\nUser Request: {user_prompt}\n"
        f"Call: {{\"name\": \"{current_function.name}\", \"parameters\": {{"
    )
    
    return extractor_context
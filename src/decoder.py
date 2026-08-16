import numpy



def mask_logits(logits: list[float], allowed_tokens: list[int]) -> list[float]:
    """Forces all non-allowed tokens to negative infinity."""
    if not allowed_tokens:
        return logits
    logits_array = numpy.array(logits)
    masked_logits = numpy.full_like(logits_array, -numpy.inf)
    masked_logits[allowed_tokens] = logits_array[allowed_tokens]
    return masked_logits.tolist()


def get_number_tokens(vocab_dict: dict) -> list[int]:
    """
    Pre-computes all valid tokens that can make up integers AND floats.
    Allows digits 0-9, the negative sign '-', and the decimal point '.'.
    """
    valid_chars = set("0123456789.-")
    number_tokens = []

    for token_str, token_id in vocab_dict.items():
        # Qwen tokenizer sometimes uses raw bytes or special characters,
        # so we ensure we are only looking at standard decoded strings.
        try:
            # Check if EVERY character in the token is a valid number character
            if token_str and all(char in valid_chars for char in token_str):
                number_tokens.append(token_id)
        except Exception:
            continue

    return number_tokens


def get_active_functions(prompt: str, functions: list, valid_function_tokens: dict) -> list[str]:
    """
    Tiered dynamic routing to determine which functions should be active
    based on the user's prompt.
    """
    prompt_lower = prompt.lower()
    active_functions = []

    # TIER 1: Keyword Matching (Highest Priority)
    for func in functions:
        name_parts = func.name.replace("fn_", "").split("_")
        # Check if the name keywords exist in the prompt
        name_match = any(part in prompt_lower for part in name_parts if len(part) > 2)
        if name_match:
            active_functions.append(func.name)

    # TIER 2: Data Type Matching (Fallback if no names matched)
    if not active_functions:
        has_numbers = any(char.isdigit() for char in prompt)
        has_quotes = any(char in prompt for char in ["'", '"'])

        for func in functions:
            param_types = [p.type.lower() for p in func.parameters.values()]
            is_numeric_func = any(t in ["int", "integer", "number"] for t in param_types)
            is_string_func = any(t in ["str", "string"] for t in param_types)

            if (has_numbers and is_numeric_func) or (has_quotes and is_string_func):
                active_functions.append(func.name)

    # TIER 3: Universal Fallback (Let the LLM guess)
    if not active_functions:
        active_functions = list(valid_function_tokens.keys())

    return active_functions

def generate_function_call(llm, prompt: str, functions: list, vocab: dict):
    """The main state machine loop for constrained decoding."""
    raw_input = llm.encode(prompt)
    input_ids = raw_input.tolist()[0] if hasattr(raw_input, 'tolist') else raw_input
    prompt_length = len(input_ids)  # We use this to slice the prompt out later!

    def get_token_ids(text: str) -> list[int]:
        """
        Encodes a string into a list of token IDs using the LLM's tokenizer.

        This function acts defensively: it checks if the underlying tokenizer
        returns a PyTorch/NumPy Tensor (requiring `.tolist()`) or a standard
        Python list, ensuring cross-compatibility and preventing AttributeErrors.

        Args:
            text (str): The raw string (e.g., "{", "name", or a function name) to encode.

        Returns:
            list[int]: A flat list of integer token IDs representing the input text.
        """
        encoded = llm.encode(text)
        return encoded.tolist()[0] if hasattr(encoded, 'tolist') else encoded

    # 1. Structural Tokens
    BRACE_OPEN = get_token_ids("{")
    COLON = get_token_ids(":")
    NAME_KEY = get_token_ids('"name"')
    PARAMS_KEY = get_token_ids('"parameters"')
    COMMA = get_token_ids(",")
    BRACE_CLOSE = get_token_ids("}")
    QUOTE = get_token_ids('"')

    # 2. Integer Tokens Pre-computation
    INT_TOKENS = get_number_tokens(vocab)
    # for text, tok_id in vocab.items():
    #     clean_text = text.strip('Ġ Ċ\n"')
    #     if clean_text.isdigit() or clean_text == "-":
    #         INT_TOKENS.append(tok_id)

    # 3. Dynamic Name Pre-computation (NO QUOTES)
    valid_function_tokens = {}
    valid_param_tokens = {}
    for func in functions:
        valid_function_tokens[func.name] = get_token_ids(func.name)
        valid_param_tokens[func.name] = {}
        for param_name in func.parameters.keys():
            valid_param_tokens[func.name][param_name] = get_token_ids(param_name)

    # --- 100% TIERED DYNAMIC ROUTING ---
    active_functions = get_active_functions(prompt, functions, valid_function_tokens)

    # State Variables
    current_token_index = 0
    current_function = None

    active_params = []
    current_param_index = 0
    current_param_name = ""

    current_state = "EXPECT_OPEN_BRACE"
    max_tokens = 150

    for _ in range(max_tokens):
        # INJECTIONS
        if current_state == "EXPECT_NAME_KEY":
            input_ids.extend(NAME_KEY)
            current_state = "EXPECT_COLON"
            continue
        if current_state == "EXPECT_PARANS_KEY":
            input_ids.extend(PARAMS_KEY)
            current_state = "EXPECT_COLON_2"
            continue

        logits = llm.get_logits_from_input_ids(input_ids)
        if hasattr(logits, 'tolist'):
            logits = logits.tolist()
            if isinstance(logits[0], list):
                logits = logits[0]

        allowed_tokens = []
        next_state = current_state

        # --- PRE-DECISION ---
        if current_state == "EXPECT_OPEN_BRACE":
            allowed_tokens = BRACE_OPEN
            next_state = "EXPECT_NAME_KEY"

        elif current_state == "EXPECT_COLON":
            allowed_tokens = COLON
            next_state = "EXPECT_QUOTE_BEFORE_FN"

        elif current_state == "EXPECT_QUOTE_BEFORE_FN":
            allowed_tokens = QUOTE
            next_state = "EXPECT_FUNCTION_NAME"

        elif current_state in ["EXPECT_FUNCTION_NAME", "GENERATING_FUNCTION_NAME"]:
            for fn_name in active_functions:
                tokens = valid_function_tokens[fn_name]
                if current_token_index < len(tokens):
                    allowed_tokens.append(tokens[current_token_index])
            allowed_tokens = list(set(allowed_tokens))

        elif current_state == "EXPECT_QUOTE_AFTER_FN":
            allowed_tokens = QUOTE
            next_state = "EXPECT_COMMA"

        elif current_state == "EXPECT_COMMA":
            allowed_tokens = COMMA
            next_state = "EXPECT_PARANS_KEY"

        elif current_state == "EXPECT_COLON_2":
            allowed_tokens = COLON
            next_state = "EXPECT_OPEN_BRACE_PARAMS"

        elif current_state == "EXPECT_OPEN_BRACE_PARAMS":
            allowed_tokens = BRACE_OPEN
            next_state = "EXPECT_QUOTE_BEFORE_PARAM"

        elif current_state == "EXPECT_QUOTE_BEFORE_PARAM":
            if len(current_function.parameters) == 0:
                allowed_tokens = BRACE_CLOSE
                next_state = "DONE"
            else:
                allowed_tokens = QUOTE
                next_state = "EXPECT_PARAM_KEY"

        elif current_state in ["EXPECT_PARAM_KEY", "GENERATING_PARAM_KEY"]:
            for p_name in active_params:
                tokens = valid_param_tokens[current_function.name][p_name]
                if current_param_index < len(tokens):
                    allowed_tokens.append(tokens[current_param_index])
            allowed_tokens = list(set(allowed_tokens))

        elif current_state == "EXPECT_QUOTE_AFTER_PARAM":
            allowed_tokens = QUOTE
            next_state = "EXPECT_PARAM_COLON"

        elif current_state == "EXPECT_PARAM_COLON":
            allowed_tokens = COLON
            next_state = "EXPECT_PARAM_VALUE"

        elif current_state == "EXPECT_PARAM_VALUE":
            expected_type = current_function.parameters[current_param_name].type.lower()
            if expected_type in ["int", "integer", "number"]:
                allowed_tokens = INT_TOKENS + COMMA + BRACE_CLOSE
            elif expected_type in ["str", "string"]:
                import re
                quoted_matches = re.findall(r"['\"]([^'\"]+)['\"]", prompt)
                target_word = quoted_matches[0] if quoted_matches else ""

                if not target_word:
                    words = [w.strip("?.,!\"'") for w in prompt.split() if
                             len(w) > 2 and w.lower() not in ["string", "the", "what", "is", "greet", "reverse"]]
                    target_word = words[0] if words else "world"

                # Inject the entire string construct cleanly in one step
                input_ids.extend(QUOTE)
                input_ids.extend(get_token_ids(target_word))
                input_ids.extend(QUOTE)

                current_state = "EXPECT_AFTER_STR_VALUE"
                continue
            else:
                allowed_tokens = INT_TOKENS + COMMA + BRACE_CLOSE

        elif current_state == "EXPECT_AFTER_STR_VALUE":
            allowed_tokens = COMMA + BRACE_CLOSE

        # DECISION MATH
        masked = mask_logits(logits, allowed_tokens)
        best_token_id = int(numpy.argmax(masked))
        input_ids.append(best_token_id)

        # # --- DEBUG TRACE ---
        # chosen_word = llm.decode([best_token_id])
        # print(f"State: {current_state:25} | Token Picked: '{chosen_word}' | Next: {next_state}")
        # # -------------------

        # --- POST-DECISION ---
        if current_state == "EXPECT_QUOTE_BEFORE_PARAM":
            active_params = list(valid_param_tokens[current_function.name].keys())
            current_param_index = 0
            current_state = next_state

        elif current_state in ["EXPECT_FUNCTION_NAME", "GENERATING_FUNCTION_NAME"]:
            new_active = []
            for fn_name in active_functions:
                tokens = valid_function_tokens[fn_name]
                if current_token_index < len(tokens) and tokens[current_token_index] == best_token_id:
                    new_active.append(fn_name)
            active_functions = new_active
            current_token_index += 1

            if len(active_functions) == 1:
                winning_fn = active_functions[0]
                if current_token_index >= len(valid_function_tokens[winning_fn]):
                    current_function = next(f for f in functions if f.name == winning_fn)
                    current_state = "EXPECT_QUOTE_AFTER_FN"
                else:
                    current_state = "GENERATING_FUNCTION_NAME"
            else:
                current_state = "GENERATING_FUNCTION_NAME"

        elif current_state in ["EXPECT_PARAM_KEY", "GENERATING_PARAM_KEY"]:
            new_active = []
            for p_name in active_params:
                tokens = valid_param_tokens[current_function.name][p_name]
                if current_param_index < len(tokens) and tokens[current_param_index] == best_token_id:
                    new_active.append(p_name)
            active_params = new_active
            current_param_index += 1

            if len(active_params) == 1:
                winning_p = active_params[0]
                if current_param_index >= len(valid_param_tokens[current_function.name][winning_p]):
                    current_param_name = winning_p
                    current_state = "EXPECT_QUOTE_AFTER_PARAM"
                else:
                    current_state = "GENERATING_PARAM_KEY"
            else:
                current_state = "GENERATING_PARAM_KEY"

        elif current_state == "EXPECT_PARAM_VALUE":
            if best_token_id in COMMA:
                current_state = "EXPECT_QUOTE_BEFORE_PARAM"
            elif best_token_id in BRACE_CLOSE:
                current_state = "DONE"
            else:
                current_state = "EXPECT_PARAM_VALUE"

        elif current_state == "EXPECT_AFTER_STR_VALUE":
            if best_token_id in COMMA:
                current_state = "EXPECT_QUOTE_BEFORE_PARAM"
            elif best_token_id in BRACE_CLOSE:
                current_state = "DONE"

        else:
            current_state = next_state

        if current_state == "DONE":
            input_ids.extend(BRACE_CLOSE)  # Close the final JSON object
            break

    # 4. Return ONLY the generated text, slice off the prompt!
    generated_ids = input_ids[prompt_length:]
    return llm.decode(generated_ids)
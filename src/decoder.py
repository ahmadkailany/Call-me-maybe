"""Constrained decoding engine and state machine for LLM function calling."""
from typing import Any
import numpy as np
import re
from .context_gen import build_extractor_prompt, build_router_prompt
from .visualizer import DecodingVisualizer


def mask_logits(logits: list[float], allowed_tokens: list[int]) -> list[float]:
    """Applies negative infinity mask to all non-allowed token logits."""
    if not allowed_tokens:
        return [float(val) for val in logits]
    logits_arr = np.array(logits, dtype=np.float32)
    masked_logits = np.full_like(logits_arr, -np.inf)
    masked_logits[allowed_tokens] = logits_arr[allowed_tokens]
    return [float(val) for val in masked_logits.tolist()]


def clean_token_text(raw_text: str) -> str:
    """Strips BPE tokenizer whitespace and newline markers."""
    return (
        raw_text.replace("Ġ", "")
        .replace(" ", "")
        .replace("Ċ", "")
        .replace("\n", "")
    )


def get_number_tokens(vocab_dict: dict[str, int]) -> list[int]:
    """Extracts token IDs that represent valid number characters."""
    valid_chars = set("0123456789.-")
    number_tokens = []
    for token_str, token_id in vocab_dict.items():
        clean_str = clean_token_text(token_str).strip()
        if clean_str and all(char in valid_chars for char in clean_str):
            number_tokens.append(token_id)
    return number_tokens


def get_regex_tokens(vocab_dict: dict[str, int]) -> list[int]:
    """Filters vocabulary to tokens that form valid regex building blocks."""
    valid_chars = set(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    ) | {".", "+", "*", "[", "]", "\\", "-", "^", "(", ")", "?", "$"}

    regex_tokens = []
    for token_str, token_id in vocab_dict.items():
        clean_str = clean_token_text(token_str)
        if clean_str in ["[", "]"]:
            regex_tokens.append(token_id)
            continue
        if (
            clean_str
            and len(clean_str) <= 12
            and all(char in valid_chars for char in clean_str)
        ):
            regex_tokens.append(token_id)

    return list(set(regex_tokens))


def get_valid_prefix_tokens(
    target_strings: list[str],
    current_prefix: str,
    clean_vocab_items: list[tuple[str, int]],
    cache: dict[tuple[str, str], list[int]],
    quote_tokens: list[int],
) -> list[int]:
    """Finds valid next tokens that can continue prefix toward a target."""
    cache_key = (current_prefix, ",".join(sorted(target_strings)))
    if cache_key in cache:
        return cache[cache_key]
    allowed = []
    for token_str, token_id in clean_vocab_items:
        new_prefix = current_prefix + token_str
        if any(target.startswith(new_prefix) for target in target_strings):
            allowed.append(token_id)
    if current_prefix in target_strings:
        allowed.extend(quote_tokens)
    cache[cache_key] = allowed
    return allowed


def get_clean_logits(llm: Any, input_ids: list[int]) -> list[float | int]:
    """Retrieves normalized flat logits list from LLM SDK."""
    logits: list[float | int] = llm.get_logits_from_input_ids(input_ids)
    if hasattr(logits, "tolist"):
        logits = logits.tolist()
        if isinstance(logits[0], list):
            return logits[0]
    return logits


def generate_function_call(
    llm: Any, prompt: str, functions: list[Any],
    vocab: dict[str, int], visualize: bool = False
) -> str:
    """Executes 2-phase constrained decoding to generate JSON tool calls."""

    def encode_text(text: str) -> list[int]:
        """Encodes text into token IDs using the LLM's tokenizer."""
        encoded = llm.encode(text)
        if hasattr(encoded, "tolist"):
            res = encoded.tolist()
            return [
                int(t) for t in (res[0] if isinstance(res[0], list) else res)
            ]
        return [int(t) for t in encoded]

    brace_close = encode_text("}")
    colon = encode_text(": ")
    comma = encode_text(", ")
    quote = encode_text('"')
    clean_vocab_items = []
    id_to_str = {}
    for raw_str, t_id in vocab.items():
        cleaned = clean_token_text(raw_str)
        if cleaned:
            clean_vocab_items.append((cleaned, t_id))
            id_to_str[t_id] = cleaned

    num_tokens = get_number_tokens(vocab)
    regex_tokens = get_regex_tokens(vocab)
    function_names = [f.name for f in functions]
    prefix_cache: dict[tuple[str, str], list[int]] = {}
    general_string_tokens = [
        tid
        for raw_str, tid in vocab.items()
        if '"' not in raw_str and "{" not in raw_str and "}" not in raw_str
    ]
    bracket_open_tokens = [
        tid
        for raw_str, tid in vocab.items()
        if clean_token_text(raw_str) == "["
    ]
    viz = DecodingVisualizer() if visualize else None
    # === PHASE 1: ROUTER ===
    router_text = build_router_prompt(prompt, functions)
    router_ids = encode_text(router_text)
    current_prefix = ""

    if viz:
        viz.print_router_header(prompt)

    for _ in range(50):
        logits = get_clean_logits(llm, router_ids)
        allowed_tokens = get_valid_prefix_tokens(
            function_names,
            current_prefix,
            clean_vocab_items,
            prefix_cache,
            quote,
        )
        best_token = int(np.argmax(mask_logits(logits, allowed_tokens)))
        router_ids.append(best_token)
        if best_token in quote:
            break
        current_prefix += id_to_str.get(best_token, "")
        if viz:
            viz.log_step(
                state="PHASE 1: ROUTER",
                allowed_count=len(allowed_tokens),
                token_str=id_to_str.get(best_token, ""),
                accumulated=current_prefix
            )

    current_function = next(
        (f for f in functions if f.name == current_prefix), None
    )
    if not current_function:
        if not functions:
            raise ValueError("No functions available")
        raise ValueError(f"Model generated invalid function name: "
                         f"'{current_prefix}'")

    # === PHASE 2: EXTRACTOR ===
    extractor_text = build_extractor_prompt(prompt, current_function)
    input_ids = encode_text(extractor_text)
    prompt_len = len(input_ids)

    current_state = (
        "PREP_NEXT_PARAM"
        if current_function.parameters
        else "INJECT_CLOSE_ALL"
    )
    used_params = set()
    param_val_digits_count = 0
    param_str_token_count = 0
    current_param_name = ""
    current_prefix = ""

    extended_quote_tokens = [
        tid
        for raw, tid in vocab.items()
        if clean_token_text(raw).startswith('"')
    ]
    pure_quote_token = quote[0]

    if viz:
        viz.print_generation_header(prompt)

    accumulated_preview = (
        f'{{"name": "{current_function.name}", "parameters": {{'
    )
    for _ in range(150):
        if current_state == "PREP_NEXT_PARAM":
            remaining = [
                p
                for p in current_function.parameters.keys()
                if p not in used_params
            ]
            if not remaining:
                current_state = "INJECT_CLOSE_ALL"
                continue
            input_ids.extend(quote)
            current_prefix = ""
            current_state = "GEN_PARAM_KEY"
            continue

        if current_state == "INJECT_POST_PARAM_KEY":
            input_ids.extend(colon)
            param_val_digits_count = 0
            param_str_token_count = 0
            p_type = current_function.parameters[
                current_param_name
            ].type.lower()
            if p_type in ["str", "string"]:
                input_ids.extend(quote)
                current_state = "GEN_PARAM_STR_VALUE"
            else:
                current_state = "GEN_PARAM_NUM_VALUE"
            continue

        if current_state == "INJECT_CLOSE_ALL":
            input_ids.extend(brace_close + brace_close)
            break

        logits = get_clean_logits(llm, input_ids)
        allowed_tokens = []
        is_regex_start = (
            current_state == "GEN_PARAM_STR_VALUE"
            and current_param_name == "regex"
            and param_str_token_count == 0
        )
        if current_state == "GEN_PARAM_KEY":
            remaining_params = [
                p
                for p in current_function.parameters.keys()
                if p not in used_params
            ]
            allowed_tokens = get_valid_prefix_tokens(
                remaining_params,
                current_prefix,
                clean_vocab_items,
                prefix_cache,
                extended_quote_tokens,
            )

        elif current_state == "GEN_PARAM_NUM_VALUE":
            remaining = [
                p
                for p in current_function.parameters.keys()
                if p not in used_params and p != current_param_name
            ]
            terminators = comma if remaining else brace_close
            if param_val_digits_count == 0:
                allowed_tokens = num_tokens
            elif param_val_digits_count > 10:
                allowed_tokens = terminators
            else:
                allowed_tokens = num_tokens + terminators

        elif current_state == "GEN_PARAM_STR_VALUE":
            if current_param_name == "regex":
                token_limit = 15
            elif current_param_name == "replacement":
                token_limit = 20
            else:
                token_limit = 60

            if param_str_token_count >= token_limit:
                allowed_tokens = extended_quote_tokens
            elif current_param_name == "regex":
                allowed_tokens = regex_tokens + extended_quote_tokens
            else:
                allowed_tokens = general_string_tokens + extended_quote_tokens

        masked = mask_logits(logits, allowed_tokens)
        if is_regex_start:
            for tid in bracket_open_tokens:
                masked[tid] += 5.5
        if (
            current_state == "GEN_PARAM_NUM_VALUE"
            and param_val_digits_count == 0
        ):
            for tid in allowed_tokens:
                token_text = id_to_str.get(tid, "")
                if token_text.startswith("-") and token_text in prompt:
                    masked[tid] += 4.5
        best_token = int(np.argmax(masked))

        # if debug_flag:
        #     print(f"Current state: {current_state}, "
        #           f"best token: {best_token}, "
        #           f"token text: '{id_to_str.get(best_token, '')}'")

        if best_token in extended_quote_tokens:
            best_token = pure_quote_token

        input_ids.append(best_token)
        token_str = id_to_str.get(best_token, "")
        if viz and allowed_tokens:
            accumulated_preview += token_str
            viz.log_step(
                state=current_state,
                allowed_count=len(allowed_tokens),
                token_str=token_str,

                accumulated=accumulated_preview,
            )
        if current_state == "GEN_PARAM_KEY":
            if best_token == pure_quote_token:
                current_param_name = current_prefix
                used_params.add(current_param_name)
                current_state = "INJECT_POST_PARAM_KEY"
            else:
                current_prefix += token_str

        elif current_state == "GEN_PARAM_NUM_VALUE":
            if best_token in comma:
                current_state = "PREP_NEXT_PARAM"
            elif best_token in brace_close:
                input_ids.extend(brace_close)
                break
            else:
                param_val_digits_count += 1

        elif current_state == "GEN_PARAM_STR_VALUE":
            if best_token == pure_quote_token:
                remaining = [
                    p
                    for p in current_function.parameters.keys()
                    if p not in used_params
                ]
                if remaining:
                    input_ids.extend(comma)
                    current_state = "PREP_NEXT_PARAM"
                else:
                    current_state = "INJECT_CLOSE_ALL"
            else:
                param_str_token_count += 1

    generated_ids = input_ids[prompt_len:]
    generated_params_text = llm.decode(generated_ids)

    if isinstance(generated_params_text, list):
        generated_params_text = generated_params_text[0]

    generated_params_text = str(generated_params_text)
    generated_params_text = generated_params_text.replace("\\\\", "\\")
    generated_params_text = generated_params_text.replace("\\", "\\\\")
    generated_params_text = generated_params_text.replace(
        "\n", "\\n"
    ).replace("\t", "\\t")
    generated_params_text = generated_params_text.replace('" ', '"')

    if not generated_params_text.strip().endswith("}"):
        if (
            not generated_params_text.strip().endswith('"')
            and current_state == "GEN_PARAM_STR_VALUE"
        ):
            generated_params_text += '"'
        generated_params_text += "}}"

    full_json = (
        f'{{"name": "{current_function.name}", "parameters": {{'
        + generated_params_text
    )
    prompt_numbers = set(re.findall(r"-?\d+\.?\d*", prompt))
    generated_numbers = set(re.findall(r"-?\d+\.?\d*", full_json))
    invalid_numbers = (generated_numbers - prompt_numbers -
                       {"0", "0.0", "1", "1.0"})

    if invalid_numbers:
        raise ValueError(
            f"Generated parameter values {invalid_numbers} do not appear in "
            f"prompt: '{prompt}'"
        )
    if viz:
        viz.print_footer(full_json)

    return full_json

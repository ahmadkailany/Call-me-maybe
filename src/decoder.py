"""
Constrained decoding engine and state machine for LLM function calling.
"""

from typing import Any
import numpy as np
from .context_gen import build_router_prompt, build_extractor_prompt

def mask_logits(logits: list[float], allowed_tokens: list[int]) -> list[float]:
    if not allowed_tokens:
        return [float(val) for val in logits]
    logits_arr = np.array(logits, dtype=np.float32)
    masked_logits = np.full_like(logits_arr, -np.inf)
    masked_logits[allowed_tokens] = logits_arr[allowed_tokens]
    return [float(val) for val in masked_logits.tolist()]

def clean_token_text(raw_text: str) -> str:
    return raw_text.replace("?", "").replace(" ", "").replace("?", "").replace("\n", "")

def get_number_tokens(vocab_dict: dict[str, int]) -> list[int]:
    valid_chars = set("0123456789.-")
    number_tokens = []
    for token_str, token_id in vocab_dict.items():
        clean_str = clean_token_text(token_str).strip()
        if clean_str and all(char in valid_chars for char in clean_str):
            number_tokens.append(token_id)
    return number_tokens

def get_valid_prefix_tokens(target_strings: list[str], current_prefix: str, clean_vocab_items: list[tuple[str, int]], cache: dict, quote_tokens: list[int]) -> list[int]:
    cache_key = (current_prefix, ",".join(sorted(target_strings)))
    if cache_key in cache: return cache[cache_key]
    allowed = []
    for token_str, token_id in clean_vocab_items:
        new_prefix = current_prefix + token_str
        if any(target.startswith(new_prefix) for target in target_strings):
            allowed.append(token_id)
    if current_prefix in target_strings: allowed.extend(quote_tokens)
    cache[cache_key] = allowed
    return allowed

def get_clean_logits(llm: Any, input_ids: list[int]) -> list[float]:
    logits = llm.get_logits_from_input_ids(input_ids)
    if hasattr(logits, "tolist"):
        logits = logits.tolist()
        if isinstance(logits[0], list): return logits[0]
    return logits

def generate_function_call(llm: Any, prompt: str, functions: list[Any], vocab: dict[str, int]) -> str:
    def encode_text(text: str) -> list[int]:
        encoded = llm.encode(text)
        if hasattr(encoded, "tolist"):
            res = encoded.tolist()
            return [int(t) for t in (res[0] if isinstance(res[0], list) else res)]
        return [int(t) for t in encoded]

    BRACE_CLOSE = encode_text("}")
    COLON = encode_text(":")
    COMMA = encode_text(",")
    QUOTE = encode_text('"')

    clean_vocab_items = []
    id_to_str = {}
    for raw_str, t_id in vocab.items():
        cleaned = clean_token_text(raw_str)
        if cleaned:
            clean_vocab_items.append((cleaned, t_id))
            id_to_str[t_id] = cleaned

    num_tokens = get_number_tokens(vocab)
    function_names = [f.name for f in functions]
    prefix_cache = {}

    # === PHASE 1: ROUTER ===
    router_text = build_router_prompt(prompt, functions)
    router_ids = encode_text(router_text)
    current_prefix = ""
    for _ in range(50):
        logits = get_clean_logits(llm, router_ids)
        allowed_tokens = get_valid_prefix_tokens(function_names, current_prefix, clean_vocab_items, prefix_cache, QUOTE)
        best_token = int(np.argmax(mask_logits(logits, allowed_tokens)))
        router_ids.append(best_token)
        if best_token in QUOTE: break
        current_prefix += id_to_str.get(best_token, "")

    current_function = next((f for f in functions if f.name == current_prefix), None)
    if not current_function: current_function = functions[0]

    # === PHASE 2: EXTRACTOR ===
    extractor_text = build_extractor_prompt(prompt, current_function)
    input_ids = encode_text(extractor_text)
    prompt_len = len(input_ids)

    current_state = "PREP_NEXT_PARAM" if current_function.parameters else "INJECT_CLOSE_ALL"
    used_params = set()
    param_val_digits_count = 0
    param_str_token_count = 0
    current_param_name = ""
    current_prefix = ""

    for _ in range(150):
        if current_state == "PREP_NEXT_PARAM":
            remaining = [p for p in current_function.parameters.keys() if p not in used_params]
            if not remaining:
                current_state = "INJECT_CLOSE_ALL"
                continue
            input_ids.extend(QUOTE)
            current_prefix = ""
            current_state = "GEN_PARAM_KEY"
            continue

        if current_state == "INJECT_POST_PARAM_KEY":
            input_ids.extend(COLON)
            param_val_digits_count = 0
            param_str_token_count = 0
            param_type = current_function.parameters[current_param_name].type.lower()
            if param_type in ["str", "string"]:
                input_ids.extend(QUOTE)
                current_state = "GEN_PARAM_STR_VALUE"
            else:
                current_state = "GEN_PARAM_NUM_VALUE"
            continue

        if current_state == "INJECT_CLOSE_ALL":
            input_ids.extend(BRACE_CLOSE + BRACE_CLOSE)
            break

        logits = get_clean_logits(llm, input_ids)
        allowed_tokens = []

        if current_state == "GEN_PARAM_KEY":
            remaining_params = [p for p in current_function.parameters.keys() if p not in used_params]
            allowed_tokens = get_valid_prefix_tokens(remaining_params, current_prefix, clean_vocab_items, prefix_cache, QUOTE)

        elif current_state == "GEN_PARAM_NUM_VALUE":
            remaining = [p for p in current_function.parameters.keys() if p not in used_params and p != current_param_name]
            terminators = COMMA if remaining else BRACE_CLOSE
            if param_val_digits_count == 0: allowed_tokens = num_tokens
            elif param_val_digits_count > 10: allowed_tokens = terminators
            else: allowed_tokens = num_tokens + terminators

        elif current_state == "GEN_PARAM_STR_VALUE":
            # Dynamic token limits! Give normal strings 60 tokens, but restrict regex to 10.
            token_limit = 15 if current_param_name == "regex" else 60
            
            if param_str_token_count >= token_limit:
                allowed_tokens = QUOTE
            else:
                # Let the LLM speak freely! We only block JSON-breaking brackets and internal quotes.
                allowed_tokens = [
                    tid for raw_str, tid in vocab.items() 
                    if '"' not in raw_str and '{' not in raw_str and '}' not in raw_str
                ] + QUOTE
        masked = mask_logits(logits, allowed_tokens)
        best_token = int(np.argmax(masked))
        input_ids.append(best_token)
        token_str = id_to_str.get(best_token, "")

        if current_state == "GEN_PARAM_KEY":
            if best_token in QUOTE:
                current_param_name = current_prefix
                used_params.add(current_param_name)
                current_state = "INJECT_POST_PARAM_KEY"
            else: current_prefix += token_str

        elif current_state == "GEN_PARAM_NUM_VALUE":
            if best_token in COMMA: current_state = "PREP_NEXT_PARAM"
            elif best_token in BRACE_CLOSE:
                input_ids.extend(BRACE_CLOSE)
                break
            else: param_val_digits_count += 1

        elif current_state == "GEN_PARAM_STR_VALUE":
            if best_token in QUOTE:
                remaining = [p for p in current_function.parameters.keys() if p not in used_params]
                if remaining:
                    input_ids.extend(COMMA)
                    current_state = "PREP_NEXT_PARAM"
                else: current_state = "INJECT_CLOSE_ALL"
            else: param_str_token_count += 1

    generated_ids = input_ids[prompt_len:]
    generated_params_text = llm.decode(generated_ids)
    if isinstance(generated_params_text, list): generated_params_text = generated_params_text[0]
    
    # CRITICAL FIX: Escape regex backslashes so json.loads() doesn't crash
    generated_params_text = str(generated_params_text).replace('\\', '\\\\').replace('\n', '\\n').replace('\t', '\\t')

    if not generated_params_text.strip().endswith("}"):
        if not generated_params_text.strip().endswith('"') and current_state == "GEN_PARAM_STR_VALUE":
            generated_params_text += '"'
        generated_params_text += "}}"
    
    return f'{{"name": "{current_function.name}", "parameters": {{' + generated_params_text
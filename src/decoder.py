import numpy

def mask_logits(logits: list[float], allowed_tokens: list[int]) -> list[float]:
    """Forces all non-allowed tokens to negative infinity."""
    logits_array = numpy.array(logits)
    masked_logits = numpy.full_like(logits_array, -numpy.inf)
    masked_logits[allowed_tokens] = logits_array[allowed_tokens]
    return masked_logits.tolist()

def generate_function_call(llm, prompt: str, functions: list, vocab: dict):
    """The main state machine loop for constrained decoding."""
    input_ids = llm.tokenize(prompt)
    current_state = "EXPECT_OPEN_BRACE"
    max_tokens = 100

    for _ in range(max_tokens):
        logits = llm.get_logits(input_ids)
        allowed_tokens = []
        if current_state == "EXPECT_OPEN_BRACE":
            allowed_tokens = [vocab["{"]]
        elif current_state == "EXPECT_NAME_KEY":
            pass
        masked_logits = mask_logits(logits, allowed_tokens)
        best_token_id = int(numpy.argmax(masked_logits))
        input_ids.append(best_token_id)

        if current_state == "EXPECT_OPEN_BRACE":
            current_state = "EXPECT_NAME_KEY"
        if current_state == "DONE":
            break
    return  llm.decode(input_ids)

*This project has been created as part of the 42 curriculum by akailany.*

## Description
This project is about controlling a small AI model (Qwen 0.6B). The goal is to make it translate user requests into perfectly structured JSON function calls. Normally, small AI models like to chat and make mistakes when writing JSON. I built a tool that forces the AI to output the exact function name and parameters without extra chatting.

## Instructions
This project uses `uv` for package management and a `Makefile` to run tasks.

To set up and run the project:
1. **Install dependencies:** Run `make install` (this uses uv to set up the environment and download the CPU version of the required libraries).
2. **Run the program:** Run `make run` (this processes the default input files).
3. **Code style check:** Run `make lint` to check for clean code.
4. **Clean up:** Run `make clean` to remove temporary files and the output folder.
5. **Full Clean** Run `make fclean` to remove the temmporary files and virtual enviroment.
6. **Debugging:** Run `make debug` to start the program in debug mode.
7. **Processing Mode:** Run `make processing` to run the program in processing mode, which provides detailed logs and insights into the execution.
8. **Code style strictness:** Run `make lint-strict` to check for strict code style and type hints.

## Resources Used
* [FSM (Finite State Machine) for JSON Generation](https://www.youtube.com/watch?v=2OiWs-h_M3A)
* [Qwenn Control Tokens/ Tokens & Tokenization / Byte-level Byte Pair Encoding](https://qwen.readthedocs.io/en/latest/getting_started/concepts.html)
* [How LLMs Are Forced to Output Valid JSON](https://www.youtube.com/watch?v=F8wawX4YOTg)
* [Argument Parsing with argparse in Python](https://www.youtube.com/watch?v=88pl8TuuKz0)
* [Rich Library - Python terminal formatting and dashboards](https://rich.readthedocs.io/en/latest/)
* [Debug REGEX](https://regex101.com/)

## Algorithm Explanation
I used a method called "Constrained Decoding" with a State Machine. Here is how it works:
* The AI thinks in "Tokens" (parts of words) and gives each token a score (logits).
* If I know the next character MUST be a `{`, my code takes the scores of all the other 150,000 words and sets them to negative infinity (`-inf`).
* The AI is forced to pick `{` because it is the only one left.
* My State Machine tracks exactly where we are in the JSON (like expecting a key, a colon, or a value) and masks the tokens step by step.

## Design Decisions
* **2-Step Pipeline:** I split the job into two parts. Phase 1 (Router) just picks the function name. Phase 2 (Extractor) gets the parameters. This stops the small AI from getting confused.
* **Few-Shot Examples:** Instead of using Python hacks to force regex patterns, I gave the AI simple examples in the prompt. It learns the pattern and writes it naturally.
* **Pydantic Validation:** I used Pydantic at the very start to check the input JSON files. If a file is broken, the program stops safely instead of crashing later.
* **Execution Dashboard & Visualization:** I used the Rich library to make a dashboard that shows how many test cases passed, how long each one took, and any errors. This makes it easy to see how the program is doing.

## Performance Analysis
* **Accuracy:** Very high. The math (logit masking) makes it impossible for the AI to break the JSON structure.
* **Speed:** It takes some time and uses 100% CPU. This is because the program has to do heavy math for every single word the AI generates.
* **Reliability:** Strong. By normalizing backslashes (`\\`) and setting strict token budgets, the AI cannot get stuck in infinite loops.

## Challenges Faced
* **Infinite Loops:** The AI kept writing commas forever when it ran out of parameters. I fixed this by adding a `used_params` memory list. Once all parameters are used, it forces a closing `}`.

* **Regex Hallucinations:** The AI kept making up wrong regex patterns. I solved this by limiting how many tokens it could use (e.g., max 10 tokens for regex). If it hits the limit, I force it to close the string.

* **Backslash Normalization:** The AI sometimes added extra backslashes (`\\`) in the JSON. I fixed this by normalizing the output before parsing it.

* **The Math (Logit Masking & Biasing):** The 0.6B model's raw probabilities naturally favored standard conversational text and positive numbers over strict JSON syntax. I solved this by hijacking the neural network's math at the lowest level. I applied `Logit Masking` (setting illegal character scores to `-inf`) to mathematically enforce valid JSON grammar character-by-character, and injected `Logit Biases`(adding `+4.0` or `+5.5` to specific token scores) to mathematically guarantee the model prioritized critical prompt details like negative signs and regex brackets.

## Testing Strategy
* I tested the code against the public 11 test cases.
* I made sure negative numbers and decimals work by adding them to the allowed number tokens.
* I tested edge cases like zero-parameter functions. 
* I made sure my dynamic routing works without hardcoding words like "sum" or "greet".

## Example of Usage
* Basic run:

    ```bash
    make run
    ```
* Advanced usage:
    ```bash
    uv run python -m src [--functions_definition <function_definition_file>] [--input <input_file>] [--
    output <output_file>]

    ``` 
## Examples of expected input and output
**Input prompt:** 
```json
 [
{
    "prompt": "What is the square root of 16?"
  },
  {
    "prompt": "Calculate the square root of 144"
  }
  ]
```

**Function Definitions:**
```json
[
   {
    "name": "fn_get_square_root",
    "description": "Calculate the square root of a number.",
    "parameters": {
      "a": {
        "type": "number"
      }
    },
    "returns": {
      "type": "number"
    }
  }
]
```
**Output JSON:**
```json
{
        "prompt": "What is the square root of 16?",
        "name": "fn_get_square_root",
        "parameters": {
            "a": 16.0
        }
    }
```

##  Bonus Features Implemented

### 1. Visualization of the Generation Process
* **Where it is implemented:** `src/visualizer.py` and `src/main.py`
* **How it works:** Activated via the `--debug` CLI flag, this feature uses the `rich` library to render a live, step-by-step terminal dashboard. It visually proves the state machine's logic to the evaluator by displaying the shrinking allowed token count, the chosen token, and the accumulating JSON string in real-time. (Note: The visualizer is strictly built as a Pydantic `BaseModel` using `arbitrary_types_allowed=True` to adhere to project constraints).

### 2. Advanced Error Recovery Mechanisms
* **Where it is implemented:** `src/main.py` (The Batch Processing Loop)
* **How it works:** The architecture guarantees the pipeline will not crash mid-evaluation. A robust `try...except` block wraps the batch generation execution. If the state machine raises a custom `ValueError` (due to the anti-hallucination logit guardrail), or if the output triggers a `JSONDecodeError` or Pydantic `ValidationError`, the engine gracefully catches it. It logs the specific failure in the final execution summary table and seamlessly continues processing the remaining prompts.

### 3. Recoding the Tokenizer & Demonstrating Integration
* **Where it is implemented:** `src/main.py` (Initialization) and `src/decoder.py` (The State Machine)
* **How it works:** The pipeline explicitly avoids relying on high-level, black-box string decoding functions. Instead, the vocabulary is manually loaded via `get_path_to_vocab_file()`. Inside the state machine, the logic operates entirely at the lowest mathematical level?applying logit masks directly to raw probability arrays token-by-token, extracting the winning integer ID, and manually mapping it back to a string character. This demonstrates a ground-up understanding of how LLM token generation mechanics integrate directly with constrained decoding.
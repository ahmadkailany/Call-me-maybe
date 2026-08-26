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

## Resources Used
* [Qwenn Control Tokens/ Tokens & Tokenization / Byte-level Byte Pair Encoding](https://qwen.readthedocs.io/en/latest/getting_started/concepts.html)
* [How LLMs Are Forced to Output Valid JSON](https://www.youtube.com/watch?v=F8wawX4YOTg)
* [Argument Parsing with argparse in Python](https://www.youtube.com/watch?v=88pl8TuuKz0)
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

## Performance Analysis
* **Accuracy:** Very high. The math (logit masking) makes it impossible for the AI to break the JSON structure.
* **Speed:** It takes some time and uses 100% CPU. This is because the program has to do heavy math for every single word the AI generates.
* **Reliability:** Strong. By normalizing backslashes (`\\`) and setting strict token budgets, the AI cannot get stuck in infinite loops.

## Challenges Faced
* **Infinite Loops:** The AI kept writing commas forever when it ran out of parameters. I fixed this by adding a `used_params` memory list. Once all parameters are used, it forces a closing `}`.
* **Regex Hallucinations:** The AI kept making up wrong regex patterns. I solved this by limiting how many tokens it could use (e.g., max 10 tokens for regex). If it hits the limit, I force it to close the string.

## Testing Strategy
* I tested the code against the public 11 test cases.
* I made sure negative numbers and decimals work by adding them to the allowed number tokens.
* I tested edge cases like zero-parameter functions. 
* I made sure my dynamic routing works without hardcoding words like "sum" or "greet".

## Example Usage
**Input prompt:** "What is the square root of 16?"

**Output JSON:**
```json
{
    "name": "fn_get_square_root",
    "parameters": {
        "a": 16.0
    }
}
import argparse
import json
import sys
from pydantic import ValidationError
from .schemas import FunctionDefinition, PromptCheck
from .decoder import generate_function_call
from llm_sdk import Small_LLM_Model

def load_json_file(filepath: str):
    """Loads and pareses JSON file, Handling errors gracefully"""
    try:
        with open(filepath, 'r', encoding = 'utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: the file {filepath} was not found.")
        sys.exit(1)
    except json.JSONDecodeError:
        print(f"Error: The file {filepath} contains invalid JSON")
        sys.exit(1)


def main()-> None:
    parser = argparse.ArgumentParser(description="Function Calling LLM Processor")
    parser.add_argument(
        "--functions_definition",
        type = str,
        default = "data/input/functions_definition.json"
    )
    parser.add_argument(
        "--input",
        type = str,
        default = "data/input/function_calling_tests.json"
    )
    parser.add_argument(
        "--output",
        type = str,
        default = "data/output/function_calling_results.json"
    )

    args = parser.parse_args()
    raw_functions = load_json_file(args.functions_definition)
    raw_prompts = load_json_file(args.input)
    try:
        functions = [FunctionDefinition(**f) for f in raw_functions]
        prompts = [PromptCheck(**p) for p in raw_prompts]
        print(f"Successfully loaded {len(functions)} functions and {len(prompts)} prompts.")
    except ValidationError as e:
        print(f"Data validation error : \n{e}")
        sys.exit(1)

    # print(f"Loading definitions from: {args.functions_definition}")
    # print(f"Loading inputs from: {args.input}")
    # print(f"Saving outputs to: {args.output}")
    print("Loading the Qwen3-0.6B model...")
    llm = Small_LLM_Model("Qwen/Qwen3-0.6B")
    vocab_path = llm.get_path_to_vocab_file()
    vocab_dict = load_json_file(vocab_path)

    # ###
    # # ... (inside your main function, after vocab_dict is loaded) ...
    #
    # # 1. Define the structural strings we need for JSON
    # targets = ["{", "\"name\"", ":", ",", "\"parameters\"", "}"]
    #
    # print("\n--- VOCABULARY SEARCH ---")
    # # 2. Loop through our targets
    # for target in targets:
    #     print(f"Searching for: '{target}'")
    #
    #     # 3. Search the entire 150,000+ item dictionary for matches
    #     matches = {k: v for k, v in vocab_dict.items() if target in k}
    #
    #     # 4. Print the top 5 matches so we can inspect them
    #     for k, v in list(matches.items())[:5]:
    #         print(f"  Token ID: {v} -> String: '{k}'")
    #
    # print("-------------------------\n")
    # sys.exit(0)  # Stop the program here so we don't run the rest yet
    # ###
    print("Starting generation process...")
    for test_case in prompts:
        print(f"\nProcessing prompt: {test_case.prompt}")
        result = generate_function_call(
            llm = llm,
            prompt = test_case.prompt,
            vocab = vocab_dict
        )
        print(f"Generate JSON: {result}")
    # id_to_token = {v: k for k, v in vocab_dict.items()}
    # print(f"Total tokens in vocabulary: {len(id_to_token)}")
    # brace_tokens = [tok_id for tok_id, text in id_to_token.items() if text == "{"]
    # print(f"Token IDs for '{{': {brace_tokens}")

if __name__ == "__main__":
    main()
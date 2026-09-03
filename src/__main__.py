import argparse
import json
import os
import sys
from typing import Any
from pydantic import ValidationError
from llm_sdk.llm_sdk import Small_LLM_Model
from .decoder import generate_function_call
from .schemas import FunctionDefinition, PromptCheck


def load_json_file(filepath: str) -> Any:
    """
    Loads and parses a JSON file with graceful error handling.

    This function tries to open and parse JSON from the provided
    path. If the file is missing or malformed, it prints a clear
    message and exits safely with sys.exit(1) instead of raising
    an unhandled traceback.

    Args:
        filepath (str): Relative or absolute path to the target JSON file.

    Returns:
        Any: Parsed JSON data, usually a dict or list.
    """
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: the file {filepath} was not found.")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: The file {filepath} contains invalid JSON")
        print(f"Error details: {e}")
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Function Calling LLM Processor")
    parser.add_argument(
        "--functions_definition",
        type=str,
        default="data/input/functions_definition.json",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/input/function_calling_tests.json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/output/function_calling_results.json",
    )

    args = parser.parse_args()
    raw_functions = load_json_file(args.functions_definition)
    raw_prompts = load_json_file(args.input)
    try:
        functions = [FunctionDefinition(**f) for f in raw_functions]
        prompts = [PromptCheck(**p) for p in raw_prompts]
        print(f"Successfully loaded {len(functions)} functions"
              f" and {len(prompts)} prompts.")
    except ValidationError as e:
        print(f"Data validation error : \n{e}")
        sys.exit(1)

    print("Loading the Qwen3-0.6B model...")
    llm = Small_LLM_Model("Qwen/Qwen3-0.6B")
    vocab_path = llm.get_path_to_vocab_file()
    vocab_dict = load_json_file(vocab_path)

    print("Starting generation process...")
    final_results = []
    for test_case in prompts:
        print(f"\nProcessing prompt: {test_case.prompt}")
        raw_result_string = generate_function_call(
            llm=llm,
            prompt=test_case.prompt,
            functions=functions,
            vocab=vocab_dict,
        )
        print(f"Generate JSON: {raw_result_string}")
        try:
            parsed_json = json.loads(raw_result_string)
            func_name = parsed_json.get("name")
            raw_params = parsed_json.get("parameters", {})

            # Convert all numeric values to float
            formatted_params = {}
            for k, v in raw_params.items():
                if isinstance(v, (int, float)):
                    formatted_params[k] = float(v)
                else:
                    formatted_params[k] = v


            output_data = {
                "prompt": test_case.prompt,
                "name": func_name,
                "parameters": formatted_params,
            }
            final_results.append(output_data)
        except json.JSONDecodeError:
            print(f"Warning: Model output invalid JSON for prompt:"
                  f" {test_case.prompt}")
            print(f"Raw output was: {raw_result_string}")

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    try:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(final_results, f, indent=4)
        print("Process Complete! Check your output folder.")
    except Exception as error:
        print(f"Error saving to output file: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()

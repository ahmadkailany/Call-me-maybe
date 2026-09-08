import argparse
import json
import os
import sys
import time
from typing import Any
from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]
from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .decoder import generate_function_call
from .schemas import FunctionDefinition, OutputResult, PromptCheck

console = Console()


def load_json_file(filepath: str) -> Any:
    """Loads and parses a JSON file with graceful error termination."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        console.print(
            f"[bold red]Error:[/bold red] The file '{filepath}' was not found."
        )
        sys.exit(1)
    except json.JSONDecodeError as exc:
        console.print(
            f"[bold red]Error:[/bold red] '{filepath}' has invalid JSON.\n"
            f"Details: {exc}"
        )
        sys.exit(1)


def parse_arguments() -> argparse.Namespace:
    """Configures command-line options and parses user arguments."""
    parser = argparse.ArgumentParser(
        description="Constrained Decoding LLM Function Calling Engine"
    )
    parser.add_argument(
        "--functions_definition",
        type=str,
        default="data/input/functions_definition.json",
        help="Path to function definitions JSON.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/input/function_calling_tests.json",
        help="Path to input test queries JSON.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/output/function_calling_results.json",
        help="Target output path for results.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Enable step-by-step decoding visualizer.",
    )
    return parser.parse_args()


def save_results(
    output_path: str, results: list[dict[str, Any]], total_seconds: float
) -> None:
    """Writes formatted results and prints total execution duration."""
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)
        console.print(
            f"\n[bold green]✔ Process Complete![/bold green] "
            f"Total time: [bold yellow]{total_seconds/60:.2f} minutes "
            f"| {total_seconds:.2f}s[/bold yellow] | "
            f"Saved to: [cyan]{output_path}[/cyan]"
        )
    except OSError as exc:
        console.print(
            f"[bold red]Error writing '{output_path}':[/bold red] {exc}"
        )
        sys.exit(1)


def main() -> None:
    """Main execution pipeline with real-time performance timers."""
    args = parse_arguments()

    raw_functions = load_json_file(args.functions_definition)
    raw_prompts = load_json_file(args.input)

    try:
        functions = [FunctionDefinition(**fn) for fn in raw_functions]
        prompts = [PromptCheck(**p) for p in raw_prompts]
        console.print(
            f"[dim]Loaded {len(functions)} schemas and "
            f"{len(prompts)} test prompts.[/dim]"
        )
    except ValidationError as exc:
        console.print(
            f"[bold red]Schema validation error:[/bold red]\n{exc}"
        )
        sys.exit(1)

    with console.status(
        "[bold yellow]Loading Qwen 0.6B LLM...", spinner="dots"
    ):
        llm = Small_LLM_Model("Qwen/Qwen3-0.6B")
        vocab: dict[str, int] = load_json_file(llm.get_path_to_vocab_file())

    console.print("[bold blue]Starting generation pipeline...[/bold blue]\n")
    final_results: list[dict[str, Any]] = []

    summary_table = Table(title="Execution Summary", border_style="blue")
    summary_table.add_column("Prompt", style="cyan")
    summary_table.add_column("Routed Tool", style="magenta")
    summary_table.add_column("Duration", justify="right", style="yellow")
    summary_table.add_column("Status", justify="center")

    total_start_time = time.perf_counter()

    for test_case in prompts:
        console.print(
            Panel(
                f"[bold white]{test_case.prompt}[/bold white]",
                title="Processing Prompt",
                border_style="cyan",
            )
        )

        prompt_start_time = time.perf_counter()

        try:
            raw_result_str = generate_function_call(
                llm=llm,
                prompt=test_case.prompt,
                functions=functions,
                vocab=vocab,
                visualize=args.debug,
            )

            elapsed_seconds = time.perf_counter() - prompt_start_time

            parsed_json = json.loads(raw_result_str)
            func_name = parsed_json.get("name", "UNKNOWN")
            raw_params: dict[str, Any] = parsed_json.get("parameters", {})
            current_function = next(
                (f for f in functions if f.name == func_name), None)
            formatted_params: dict[str, Any] = {}
            for key, val in raw_params.items():
                if current_function and key in current_function.parameters:
                    exp_t = current_function.parameters[key].type.lower()
                    if exp_t == "number" and isinstance(val, (int, float)):
                        formatted_params[key] = float(val)
                    elif exp_t == "boolean" and isinstance(val, (int, bool)):
                        formatted_params[key] = bool(val)
                    else:
                        formatted_params[key] = val
                else:
                    formatted_params[key] = val

            output_obj = OutputResult(
                prompt=test_case.prompt,
                name=func_name,
                parameters=formatted_params,
            )
            final_results.append(output_obj.model_dump())

            console.print(
                f"[bold green]Extracted JSON[/bold green] "
                f"[dim]({elapsed_seconds:.2f}s)[/dim]:"
            )
            console.print_json(raw_result_str)

            summary_table.add_row(
                test_case.prompt,
                func_name,
                f"{elapsed_seconds:.2f}s",
                "[green]✔ Pass[/green]",
            )

        except ValueError as exc:
            elapsed_seconds = time.perf_counter() - prompt_start_time
            console.print(f"[bold red]Hallucination Guard:[/bold red]"
                          f" {exc}")
            summary_table.add_row(
                test_case.prompt,
                "N/A",
                f"{elapsed_seconds:.2f}s",
                "[red]✖ Value Error[/red]",
            )
        except json.JSONDecodeError:
            elapsed_seconds = time.perf_counter() - prompt_start_time
            console.print(
                f"[bold red]Malformed JSON for '{test_case.prompt}'[/bold red]"
            )
            summary_table.add_row(
                test_case.prompt,
                "N/A",
                f"{elapsed_seconds:.2f}s",
                "[red]✖ Decode Error[/red]",
            )
        except ValidationError as exc:
            elapsed_seconds = time.perf_counter() - prompt_start_time
            console.print(
                f"[bold red]Pydantic schema failure:[/bold red]\n{exc}"
            )
            summary_table.add_row(
                test_case.prompt,
                func_name if 'func_name' in locals() else "UNKNOWN",
                f"{elapsed_seconds:.2f}s",
                "[red]✖ Schema Error[/red]",
            )

    total_duration = time.perf_counter() - total_start_time

    console.print("\n")
    console.print(summary_table)
    save_results(args.output, final_results, total_duration)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        console.print(f"[bold red]Fatal unhandled error:[/bold red] {err}")
        sys.exit(1)

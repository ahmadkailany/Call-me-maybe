"""Terminal visualizer using rich for constrained decoding inspection."""

from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax


class DecodingVisualizer(BaseModel):
    """Manages formatted terminal visualization for LLM decoding steps."""

    # Tell Pydantic to accept the non-standard rich Console object
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Initialize the rich console as a Pydantic Field
    console: Console = Field(default_factory=Console)

    def print_header(self, prompt: str, function_name: str) -> None:
        """Displays header panel with prompt context and routed tool."""
        content = (
            f"[bold cyan]Input Prompt:[/bold cyan] {prompt}\n"
            f"[bold magenta]Routed Tool :[/bold magenta] {function_name}"
        )
        self.console.print(
            Panel(
                content,
                title="[bold green]Constrained Decoding[/bold green]",
                border_style="bright_blue",
                expand=False,
            )
        )
        header_text = (
            f"[bold yellow]{'STATE':<24}[/bold yellow] | "
            f"[bold cyan]{'ALLOWED':<8}[/bold cyan] | "
            f"[bold green]{'TOKEN':<10}[/bold green] | "
            f"[bold white]ACCUMULATED JSON[/bold white]"
        )
        self.console.print(header_text)
        self.console.print("[dim]" + "-" * 76 + "[/dim]")

    def log_step(
        self,
        state: str,
        allowed_count: int,
        token_str: str,
        accumulated: str,
    ) -> None:
        """Logs a single state transition and token choice to console."""
        trunc_acc = (
            accumulated
            if len(accumulated) <= 32
            else "..." + accumulated[-29:]
        )
        self.console.print(
            f"[yellow]{state[:24]:<24}[/yellow] | "
            f"[cyan]{allowed_count:<8}[/cyan] | "
            f"[bold green]{repr(token_str)[:10]:<10}[/bold green] | "
            f"[dim white]{trunc_acc}[/dim white]"
        )

    def print_footer(self, final_json: str) -> None:
        """Displays syntax-highlighted JSON completion panel."""
        self.console.print("[dim]" + "-" * 76 + "[/dim]")
        syntax = Syntax(
            final_json,
            "json",
            theme="monokai",
            word_wrap=True,
        )
        self.console.print(
            Panel(
                syntax,
                title="[bold green]Final Validated JSON Output[/bold green]",
                border_style="green",
            )
        )

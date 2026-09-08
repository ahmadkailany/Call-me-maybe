from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax


class DecodingVisualizer(BaseModel):
    """Manages formatted terminal visualization for LLM decoding steps."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    console: Console = Field(default_factory=Console)

    def print_router_header(self, prompt: str) -> None:
        """Displays header panel for Phase 1: Routing."""
        content = (
            f"\n[bold cyan]Input Prompt:[/bold cyan] {prompt}\n"
            f"[bold magenta]Status :[/bold magenta] "
            f"? Routing... (Finding best tool)\n"
        )
        self.console.print(
            Panel(
                content,
                title="[bold blue]PHASE 1: Tool Routing[/bold blue]",
                border_style="bright_blue",
                expand=False,
            )
        )
        header_text = (
            f"[bold yellow]{'STATE':<24}[/bold yellow] | "
            f"[bold cyan]{'ALLOWED':<8}[/bold cyan] | "
            f"[bold green]{'TOKEN':<15}[/bold green] | "
            f"[bold white]ACCUMULATED TOOL NAME[/bold white]"
        )
        self.console.print(header_text)
        self.console.print("[dim]" + "-" * 96 + "[/dim]")

    def print_generation_header(self, function_name: str) -> None:
        """Displays header panel for Phase 2: JSON Generation."""

        self.console.print("\n")
        content = "\n[bold magenta]Selected Tool: [/bold magenta]"
        content += f"[bold]{function_name}[/bold]\n"
        title = "PHASE 2: JSON Constrained Decoding"
        self.console.print(
            Panel(
                content,
                title=f"[bold green]{title}[/bold green]",
                border_style="green",
                expand=False,
            )
        )
        header_text = (
            f"[bold yellow]{'STATE':<24}[/bold yellow] | "
            f"[bold cyan]{'ALLOWED':<8}[/bold cyan] | "
            f"[bold green]{'TOKEN':<15}[/bold green] | "
            f"[bold white]ACCUMULATED JSON[/bold white]"
        )
        self.console.print(header_text)
        self.console.print("[dim]" + "-" * 96 + "[/dim]")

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
            f"[bold green]{repr(token_str)[:15]:<15}[/bold green] | "
            f"[dim white]{trunc_acc}[/dim white]"
        )

    def print_footer(self, final_json: str) -> None:
        """Displays syntax-highlighted JSON completion panel."""
        self.console.print("[dim]" + "-" * 96 + "[/dim]")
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

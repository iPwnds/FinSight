#!/usr/bin/env python3
"""FinSight — Bloomberg-style financial terminal."""

import sys
import click
from cli.commands import cli


@cli.command()
def tui():
    """Launch the Bloomberg-style Terminal UI (Textual)."""
    from ui.tui import StockAnalystApp
    StockAnalystApp().run()


@cli.command()
def interactive():
    """Launch interactive REPL mode."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import WordCompleter
    from prompt_toolkit.history import InMemoryHistory

    from ui.terminal import print_header, console

    commands = {
        "models": "Custom AI model cards + live inference demo",
        "ask": "Ask anything in plain English (usage: ask Is NVDA overbought?)",
        "overview": "Market overview — indices, sectors, top movers",
        "analyze": "Full stock analysis (usage: analyze TICKER)",
        "sentiment": "News sentiment breakdown (usage: sentiment TICKER)",
        "scan": "Scan watchlist for signals",
        "compare": "Compare two stocks (usage: compare TICKER1 TICKER2)",
        "watchlist": "Show watchlist",
        "watchlist add": "Add to watchlist (usage: watchlist add TICKER)",
        "watchlist remove": "Remove from watchlist (usage: watchlist remove TICKER)",
        "digest": "Morning briefing for all watchlist stocks",
        "evaluate": "Benchmark sentiment classifier against Financial PhraseBank",
        "cache clear": "Clear all cached market data",
        "cache stats": "Show cache size and age",
        "help": "Show available commands",
        "clear": "Clear the screen",
        "exit": "Exit the terminal",
    }

    completer = WordCompleter(list(commands.keys()), ignore_case=True)
    session = PromptSession(history=InMemoryHistory(), completer=completer)

    print_header()
    console.print("[bold cyan]Interactive Mode[/bold cyan] — Type 'help' for commands, 'exit' to quit.\n")

    while True:
        try:
            text = session.prompt("bloomberg> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not text:
            continue

        parts = text.split()
        cmd = parts[0].lower()

        if cmd in ("exit", "quit"):
            console.print("[dim]Goodbye.[/dim]")
            break
        elif cmd == "models":
            _invoke_command("models", [])
        elif cmd == "ask" and len(parts) >= 2:
            # Pass the full question as a list of tokens
            _invoke_command("ask", parts[1:])
        elif cmd == "help":
            console.print("[bold cyan]Available commands:[/bold cyan]")
            for c, desc in commands.items():
                console.print(f"  [bold white]{c:<30}[/bold white] {desc}")
        elif cmd == "clear":
            console.clear()
            print_header()
        elif cmd == "overview":
            _invoke_command("overview", [])
        elif cmd == "analyze" and len(parts) >= 2:
            _invoke_command("analyze", [parts[1]])
        elif cmd == "sentiment" and len(parts) >= 2:
            _invoke_command("sentiment", [parts[1]])
        elif cmd == "scan":
            _invoke_command("scan", [])
        elif cmd == "compare" and len(parts) >= 3:
            _invoke_command("compare", [parts[1], parts[2]])
        elif cmd == "watchlist":
            if len(parts) >= 3 and parts[1].lower() == "add":
                _invoke_command("watchlist", ["add", parts[2]])
            elif len(parts) >= 3 and parts[1].lower() == "remove":
                _invoke_command("watchlist", ["remove", parts[2]])
            else:
                _invoke_command("watchlist", ["show"])
        elif cmd == "digest":
            _invoke_command("digest", [])
        elif cmd == "evaluate":
            _invoke_command("evaluate", [])
        elif cmd == "cache" and len(parts) >= 2:
            _invoke_command("cache", [parts[1].lower()])
        else:
            console.print(f"[red]Unknown command:[/red] {text}. Type 'help' for available commands.")


def _invoke_command(name: str, args: list[str]):
    """Invoke a CLI command programmatically from the REPL.

    Handles both regular commands and Click group sub-commands (e.g. watchlist, cache).
    """
    try:
        cmd_obj = cli.commands.get(name)
        if cmd_obj and hasattr(cmd_obj, "commands") and args:
            # It's a group — dispatch to the sub-command
            sub_name = args[0]
            sub_args = args[1:]
            sub_cmd = cmd_obj.commands.get(sub_name)
            if sub_cmd:
                ctx = click.Context(sub_cmd, parent=click.Context(cli))
                ctx.params = _build_params(sub_cmd, sub_args)
                sub_cmd.invoke(ctx)
                return
        if cmd_obj:
            ctx = click.Context(cmd_obj, parent=click.Context(cli))
            ctx.params = _build_params(cmd_obj, args)
            cmd_obj.invoke(ctx)
    except SystemExit:
        pass
    except Exception as e:
        from ui.terminal import console
        console.print(f"[red]Error: {e}[/red]")


def _build_params(cmd, args: list[str]) -> dict:
    """Map positional args to their Click Argument parameter names.

    Handles both regular arguments and nargs=-1 variadic arguments (tuple).
    """
    params = {}
    click_args = [p for p in cmd.params if isinstance(p, click.Argument)]
    for i, param in enumerate(click_args):
        if param.nargs == -1:
            # Variadic: pass all remaining args as a tuple
            params[param.name] = tuple(args[i:])
            break
        elif i < len(args):
            params[param.name] = args[i]
    return params


if __name__ == "__main__":
    cli()

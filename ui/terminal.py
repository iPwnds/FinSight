"""Bloomberg Terminal-style Rich UI components.

All visual output (panels, tables, sparklines, sentiment bars) is rendered
here so that CLI commands stay clean and only deal with data assembly.
Color conventions: green = positive, red = negative, yellow = neutral,
cyan = headers/accents, dim white = secondary information.
"""

from datetime import datetime
import zoneinfo
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from rich.layout import Layout
from rich.live import Live
from rich.spinner import Spinner
from rich.markdown import Markdown
from rich import box

from ui.charts import sparkline, price_chart, format_large_number, format_pct

console = Console()

# Bloomberg-style colors
POSITIVE = "bold green"
NEGATIVE = "bold red"
NEUTRAL = "bold yellow"
HEADER_STYLE = "bold white on dark_blue"
ACCENT = "bold cyan"
MUTED = "dim white"


def color_change(value: float) -> str:
    """Return the Rich style string for a positive, negative, or zero value."""
    if value > 0:
        return POSITIVE
    elif value < 0:
        return NEGATIVE
    return NEUTRAL


def format_change(value: float, prefix: str = "") -> Text:
    """Return a colour-coded Rich Text showing a percentage change with sign."""
    style = color_change(value)
    sign = "+" if value > 0 else ""
    return Text(f"{prefix}{sign}{value:.2f}%", style=style)


def _is_market_open() -> bool:
    """Check if NYSE/NASDAQ is currently open (9:30–16:00 ET, Mon–Fri)."""
    et = zoneinfo.ZoneInfo("America/New_York")
    now_et = datetime.now(et)
    if now_et.weekday() >= 5:  # Saturday or Sunday
        return False
    market_open = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close = now_et.replace(hour=16, minute=0, second=0, microsecond=0)
    return market_open <= now_et < market_close


def print_header():
    """Print the Bloomberg-style banner with app name, market status, and timestamp."""
    now = datetime.now()
    status = Text("MARKET OPEN", style="bold green") if _is_market_open() else Text("MARKET CLOSED", style="bold red")

    header = Table(show_header=False, box=None, expand=True, padding=0)
    header.add_column(ratio=1)
    header.add_column(ratio=1, justify="center")
    header.add_column(ratio=1, justify="right")
    header.add_row(
        Text("FINSIGHT", style="bold white"),
        status,
        Text(now.strftime("%Y-%m-%d %H:%M"), style=MUTED),
    )
    header.add_row(
        Text("", style=""),
        Text("iPwnds/finsentiment-distilbert  ·  iPwnds/finanalyst-qwen1.5b", style="dim cyan"),
        Text("", style=""),
    )

    console.print(Panel(header, style="on dark_blue", box=box.HEAVY))


def print_index_bar(index_data: dict):
    """Print a row of index panels (S&P 500, Dow, NASDAQ, etc.) with colour-coded changes."""
    parts = []
    for idx, d in index_data.items():
        style = color_change(d["change_pct"])
        sign = "+" if d["change_pct"] > 0 else ""
        text = Text()
        text.append(f"{d['name']} ", style="bold white")
        text.append(f"{d['price']:,.2f} ", style="white")
        text.append(f"{sign}{d['change_pct']:.2f}%", style=style)
        parts.append(Panel(text, box=box.ROUNDED, expand=True))

    console.print(Columns(parts, expand=True))


def print_sector_table(sector_data: dict):
    """Print a sector performance table sorted best-to-worst with a bar chart column."""
    table = Table(title="Sector Performance", box=box.SIMPLE_HEAVY, title_style=ACCENT)
    table.add_column("Sector", style="bold white", min_width=18)
    table.add_column("Change", justify="right", min_width=8)
    table.add_column("Bar", min_width=20)

    sorted_sectors = sorted(sector_data.items(), key=lambda x: x[1]["change_pct"], reverse=True)
    max_abs = max(abs(d["change_pct"]) for _, d in sorted_sectors) if sorted_sectors else 1

    for name, d in sorted_sectors:
        pct = d["change_pct"]
        style = color_change(pct)
        bar_len = int(abs(pct) / max_abs * 15) if max_abs > 0 else 0
        bar = "█" * bar_len
        sign = "+" if pct > 0 else ""
        table.add_row(name, Text(f"{sign}{pct:.2f}%", style=style), Text(bar, style=style))

    console.print(table)


def print_movers_table(movers: dict):
    """Print top gainers and losers tables side-by-side."""
    for title, key, default_style in [("Top Gainers", "gainers", POSITIVE), ("Top Losers", "losers", NEGATIVE)]:
        table = Table(title=title, box=box.SIMPLE_HEAVY, title_style=ACCENT)
        table.add_column("Ticker", style="bold white", min_width=8)
        table.add_column("Price", justify="right", min_width=10)
        table.add_column("Change", justify="right", min_width=10)

        for m in movers.get(key, []):
            style = color_change(m["change_pct"])
            sign = "+" if m["change_pct"] > 0 else ""
            table.add_row(m["ticker"], f"${m['price']:.2f}", Text(f"{sign}{m['change_pct']:.2f}%", style=style))

        console.print(table)


def print_fundamentals_table(ticker: str, fund: dict):
    """Print a two-column table of key fundamental metrics for a stock."""
    table = Table(
        title=f"{fund.get('name', ticker)} ({ticker}) — Fundamentals",
        box=box.DOUBLE_EDGE,
        title_style=ACCENT,
    )
    table.add_column("Metric", style="bold white", min_width=18)
    table.add_column("Value", justify="right", min_width=15)

    short_pct = fund.get("short_pct_float")
    short_ratio = fund.get("short_ratio")
    short_str = (
        f"{short_pct * 100:.1f}% of float"
        + (f" ({short_ratio:.1f}d to cover)" if short_ratio else "")
        if short_pct else "N/A"
    )

    def _fv(val, prefix="", suffix="") -> str:
        return "N/A" if val is None else f"{prefix}{val}{suffix}"

    rows = [
        ("Sector", fund.get("sector") or "N/A"),
        ("Industry", fund.get("industry") or "N/A"),
        ("Market Cap", format_large_number(fund.get("market_cap"))),
        ("P/E Ratio", _fv(fund.get("pe_ratio"))),
        ("Forward P/E", _fv(fund.get("forward_pe"))),
        ("EPS", _fv(fund.get("eps"), prefix="$")),
        ("Revenue", format_large_number(fund.get("revenue"))),
        ("Profit Margin", format_pct(fund.get("profit_margin"))),
        ("Dividend Yield", f"{fund.get('dividend_yield')}%" if fund.get("dividend_yield") is not None else "N/A"),
        ("Beta", _fv(fund.get("beta"))),
        ("52W High", _fv(fund.get("52w_high"), prefix="$")),
        ("52W Low", _fv(fund.get("52w_low"), prefix="$")),
        ("50D Avg", _fv(fund.get("50d_avg"), prefix="$")),
        ("200D Avg", _fv(fund.get("200d_avg"), prefix="$")),
        ("Short Interest", short_str),
        ("Analyst Target", _fv(fund.get("target_price"), prefix="$")),
        ("Recommendation", (fund.get("recommendation") or "N/A").upper()),
        ("Next Earnings", str(fund.get("earnings_date") or "N/A")),
    ]

    for metric, value in rows:
        table.add_row(metric, str(value))

    console.print(table)


def print_price_summary(ticker: str, df):
    """Print a price panel with current price, daily change, H/L/Vol, and sparkline chart."""
    if df.empty:
        console.print("[red]No price data available[/red]")
        return

    current = df["Close"].iloc[-1]
    prev = df["Close"].iloc[-2] if len(df) >= 2 else current
    change = current - prev
    change_pct = (change / prev) * 100 if prev != 0 else 0
    high = df["High"].iloc[-1]
    low = df["Low"].iloc[-1]
    volume = df["Volume"].iloc[-1]

    chart = price_chart(df, width=50)

    style = color_change(change_pct)
    sign = "+" if change_pct > 0 else ""

    text = Text()
    text.append(f"${current:.2f} ", style="bold white")
    text.append(f"{sign}{change:.2f} ({sign}{change_pct:.2f}%)", style=style)
    text.append(f"\nH: ${high:.2f}  L: ${low:.2f}  Vol: {volume:,.0f}", style=MUTED)
    text.append(f"\n{chart}", style=style)

    console.print(Panel(text, title=f"[{ACCENT}]{ticker} Price[/{ACCENT}]", box=box.DOUBLE_EDGE))


def print_sentiment_summary(sentiments: list[dict], aggregate: dict, headlines: list[dict]):
    """Print an aggregated sentiment panel followed by a per-headline sentiment table."""
    overall = aggregate.get("overall", "neutral")
    style_map = {"positive": POSITIVE, "negative": NEGATIVE, "neutral": NEUTRAL}
    overall_style = style_map.get(overall, NEUTRAL)

    # Summary bar
    total = aggregate.get("total", 0)
    pos = aggregate.get("positive", 0)
    neg = aggregate.get("negative", 0)
    neu = aggregate.get("neutral", 0)

    bar = Text()
    if total > 0:
        bar.append("+" * pos, style=POSITIVE)
        bar.append("~" * neu, style=NEUTRAL)
        bar.append("-" * neg, style=NEGATIVE)

    summary = Text()
    summary.append(f"Overall: {overall.upper()}", style=overall_style)
    summary.append(f" (Score: {aggregate.get('score', 0):.2f})\n", style=MUTED)
    summary.append(f"Positive: {pos}  Neutral: {neu}  Negative: {neg}\n", style=MUTED)
    summary.append(bar)

    console.print(Panel(
        summary,
        title=f"[{ACCENT}]Sentiment Analysis[/{ACCENT}]",
        subtitle="[dim]iPwnds/finsentiment-distilbert · F1 0.9737[/dim]",
        box=box.DOUBLE_EDGE,
    ))

    # Individual headlines
    table = Table(box=box.SIMPLE, show_header=True)
    table.add_column("Sentiment", min_width=10)
    table.add_column("Conf.", justify="right", min_width=6)
    table.add_column("Headline", min_width=40)
    table.add_column("Source", min_width=12)

    for i, s in enumerate(sentiments):
        if i >= len(headlines):
            break
        h = headlines[i]
        sent = s.get("sentiment", "neutral")
        conf = s.get("confidence", 0)
        style = style_map.get(sent, NEUTRAL)
        table.add_row(
            Text(sent.upper(), style=style),
            f"{conf:.0%}",
            h.get("title", "")[:60],
            h.get("source", ""),
        )

    console.print(table)


def print_analysis(title: str, text: str, model: str = "iPwnds/finanalyst-qwen1.5b"):
    """Render an AI-generated Markdown report inside a titled panel."""
    styled_title = f"[{ACCENT}]{title}[/{ACCENT}]"
    console.print(Panel(
        Markdown(text),
        title=styled_title,
        subtitle=f"[dim]{model}[/dim]",
        box=box.DOUBLE_EDGE,
        padding=(1, 2),
    ))


def print_signals(signals: list[dict]):
    """Print detected technical/sentiment signals in a severity-coded table."""
    if not signals:
        console.print("[dim]No significant signals detected.[/dim]")
        return

    table = Table(title="Detected Signals", box=box.SIMPLE_HEAVY, title_style=ACCENT)
    table.add_column("Ticker", style="bold white", min_width=8)
    table.add_column("Type", min_width=18)
    table.add_column("Description", min_width=40)
    table.add_column("Severity", justify="center", min_width=8)

    severity_style = {"high": "bold red", "medium": "bold yellow", "low": "dim white"}

    for s in signals:
        table.add_row(
            s["ticker"],
            s["type"].replace("_", " ").title(),
            s["description"],
            Text(s.get("severity", "medium").upper(), style=severity_style.get(s.get("severity"), NEUTRAL)),
        )

    console.print(table)


def print_comparison_table(t1: str, f1: dict, t2: str, f2: dict):
    """Print a side-by-side fundamental comparison table for two stocks."""
    table = Table(title=f"{t1} vs {t2}", box=box.DOUBLE_EDGE, title_style=ACCENT)
    table.add_column("Metric", style="bold white", min_width=16)
    table.add_column(t1, justify="right", min_width=14)
    table.add_column(t2, justify="right", min_width=14)

    def _fv(val, prefix="") -> str:
        return "N/A" if val is None else f"{prefix}{val}"

    metrics = [
        ("Market Cap",    format_large_number(f1.get("market_cap")),  format_large_number(f2.get("market_cap"))),
        ("P/E Ratio",     _fv(f1.get("pe_ratio")),                    _fv(f2.get("pe_ratio"))),
        ("Forward P/E",   _fv(f1.get("forward_pe")),                  _fv(f2.get("forward_pe"))),
        ("EPS",           _fv(f1.get("eps"), prefix="$"),              _fv(f2.get("eps"), prefix="$")),
        ("Revenue",       format_large_number(f1.get("revenue")),      format_large_number(f2.get("revenue"))),
        ("Profit Margin", format_pct(f1.get("profit_margin")),         format_pct(f2.get("profit_margin"))),
        ("Dividend Yield",format_pct(f1.get("dividend_yield")),        format_pct(f2.get("dividend_yield"))),
        ("Beta",          _fv(f1.get("beta")),                         _fv(f2.get("beta"))),
    ]

    for metric, v1, v2 in metrics:
        table.add_row(metric, v1, v2)

    console.print(table)


def print_watchlist(tickers: list[str], data: list[dict]):
    """Print the watchlist as a table with price, daily change, sparkline, and earnings date."""
    table = Table(title="Watchlist", box=box.DOUBLE_EDGE, title_style=ACCENT)
    table.add_column("Ticker", style="bold white", min_width=8)
    table.add_column("Name", min_width=20)
    table.add_column("Price", justify="right", min_width=10)
    table.add_column("Change", justify="right", min_width=10)
    table.add_column("Chart (3mo)", min_width=20)
    table.add_column("Earnings", min_width=12)

    for d in data:
        style = color_change(d.get("change_pct", 0))
        sign = "+" if d.get("change_pct", 0) > 0 else ""
        table.add_row(
            d["ticker"],
            d.get("name", "")[:20],
            f"${d.get('price', 0):.2f}",
            Text(f"{sign}{d.get('change_pct', 0):.2f}%", style=style),
            Text(d.get("chart", ""), style=style),
            d.get("earnings", "N/A"),
        )

    console.print(table)


def print_digest_header(date_str: str, count: int):
    """Print the morning digest banner with today's date and watchlist size."""
    console.print(Panel(
        Text(f"Morning Digest — {date_str}\n{count} stocks on your watchlist", style="bold white"),
        style="on dark_blue",
        box=box.HEAVY,
    ))


def print_model_cards():
    """Print detailed cards for both custom-trained models."""
    console.print(Panel(
        Text("Both models are trained from scratch on financial data and run fully locally — no API keys required.", style="white"),
        title    = f"[bold white]Custom AI Models[/bold white]",
        subtitle = "[dim]huggingface.co/iPwnds[/dim]",
        style    = "on dark_blue",
        box      = box.HEAVY,
    ))
    console.print()

    # ── Model 1: Sentiment Classifier ────────────────────────────────────────
    t1 = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    t1.add_column(style="dim cyan", min_width=22)
    t1.add_column(style="white")
    t1.add_row("Model ID",           "iPwnds/finsentiment-distilbert")
    t1.add_row("Architecture",       "DistilBERT (66M params) — sequence classification head")
    t1.add_row("Task",               "3-class: positive / neutral / negative")
    t1.add_row("Training data",      "Financial PhraseBank AllAgree — 2,264 expert-labeled sentences")
    t1.add_row("Training config",    "5 epochs  |  batch 32  |  lr 2e-5  |  warmup 100 steps")
    t1.add_row("Test F1 (weighted)", Text("0.9737", style="bold green"))
    t1.add_row("vs. zero-shot LLM",  Text("~0.75  (+30%)", style="green"))
    t1.add_row("vs. FinBERT",        Text("~0.88  (+11%)", style="green"))
    t1.add_row("Inference",          "Local · Apple MPS / CUDA / CPU · ~1 ms/headline")
    console.print(Panel(t1, title=f"[{ACCENT}]Model 1 — Financial Sentiment Classifier[/{ACCENT}]", box=box.DOUBLE_EDGE))

    console.print()

    # ── Model 2: Generative Analyst LLM ──────────────────────────────────────
    t2 = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    t2.add_column(style="dim cyan", min_width=22)
    t2.add_column(style="white")
    t2.add_row("Model ID",        "iPwnds/finanalyst-qwen1.5b")
    t2.add_row("Architecture",    "Qwen2.5-1.5B-Instruct + QLoRA (r=16, α=32, target: q_proj/v_proj)")
    t2.add_row("Quantisation",    "4-bit NF4 + double quantisation  |  compute dtype: fp16")
    t2.add_row("Task",            "Stock analysis · market overview · analyst Q&A")
    t2.add_row("Training data",   "156 instruction pairs generated from live market data (53 tickers)")
    t2.add_row("Trainable params",Text("2.18M / 1.54B  (0.14%)", style="dim white"))
    t2.add_row("Training config", "3 epochs  |  effective batch 8  |  lr 2e-4  |  grad checkpointing")
    t2.add_row("Eval loss",       "1.4721")
    t2.add_row("Inference",       "Local · LoRA adapter loaded via PEFT (no merge) · Apple MPS / CUDA / CPU")
    console.print(Panel(t2, title=f"[{ACCENT}]Model 2 — Financial Analyst LLM[/{ACCENT}]", box=box.DOUBLE_EDGE))


def status_spinner(message: str):
    """Return a Rich console status context manager with a dots spinner."""
    return console.status(f"[bold cyan]{message}[/bold cyan]", spinner="dots")

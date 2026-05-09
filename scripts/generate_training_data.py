#!/usr/bin/env python3
"""Generate instruction-tuning training data for the fine-tuned generative model.

Fetches real market data for major tickers, calls the current LLM to produce
high-quality analyst responses, and saves (instruction, input, output) triples
as JSONL for SFTTrainer.

Output: training_data.jsonl  (project root)
Usage:  python scripts/generate_training_data.py
        python scripts/generate_training_data.py --tickers AAPL,MSFT,NVDA
        python scripts/generate_training_data.py --limit 50
"""

import json
import random
import sys
import time
from pathlib import Path

# Make project root importable when run as a script
sys.path.insert(0, str(Path(__file__).parent.parent))

import click
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn

console = Console()

TICKERS = [
    # ── already generated (v1) ────────────────────────────────────────────────
    "AAPL", "MSFT", "NVDA", "GOOGL", "META",
    "AMZN", "TSLA", "JPM", "BAC", "GS",
    "V",    "JNJ",  "UNH", "PFE",  "XOM",
    "CVX",  "MCD",  "KO",  "WMT",  "CAT",
    "BA",   "SPY",  "QQQ",

    # ── Final additions — broader sector coverage ─────────────────────────────
    # Technology / Semiconductors
    "AMD", "INTC", "QCOM", "ADBE", "CRM", "ORCL",
    # Communication / Streaming
    "NFLX", "DIS", "CMCSA",
    # Financials (expansion)
    "MS", "WFC", "C", "AXP", "BLK",
    # Healthcare (expansion)
    "TMO", "ABT", "ABBV", "MRK",
    # Consumer (expansion)
    "COST", "HD", "TGT", "SBUX", "NKE",
    # Energy (expansion)
    "COP", "SLB", "EOG",
    # Industrials (expansion)
    "GE", "HON", "RTX", "UPS",
]

ASK_QUESTIONS = [
    "Is {ticker} overbought or oversold right now?",
    "What is the current valuation of {ticker} compared to its historical average?",
    "Should I be worried about {ticker} earnings?",
    "What are the key risks for {ticker} in the near term?",
    "Is {ticker} a good buy at current levels?",
    "What technical signals does {ticker} show right now?",
    "How does {ticker} compare to its sector peers on valuation?",
    "What does the RSI tell us about {ticker}?",
    "Is {ticker} showing unusual volume activity?",
    "What is the analyst consensus on {ticker}?",
]


def _is_error(text: str) -> bool:
    return not text or any(text.startswith(p) for p in ("[Error", "[LLM Error"))


def _v(val, default="N/A") -> str:
    """Return val as string, substituting default for None."""
    return str(val) if val is not None else default


def fetch_stock_context(ticker: str) -> dict | None:
    """Fetch fundamentals, price history, and news for a ticker."""
    from data.market import calculate_rsi, calculate_volume_zscore, get_fundamentals, get_stock_data
    from data.news import fetch_stock_news
    from ui.charts import price_chart

    try:
        fund = get_fundamentals(ticker)
        df = get_stock_data(ticker, period="3mo")
        if df.empty or len(df) < 5:
            return None

        news = fetch_stock_news(ticker, company_name=fund.get("name", ""), days=7)

        current = df["Close"].iloc[-1]
        mo1_ret = ((current / df["Close"].iloc[-22] - 1) * 100) if len(df) > 22 else 0.0
        mo3_ret = (current / df["Close"].iloc[0] - 1) * 100
        rsi_series = calculate_rsi(df)
        rsi_val = f"{rsi_series.iloc[-1]:.1f}" if not rsi_series.empty else "N/A"
        vol_z = calculate_volume_zscore(df)
        vol_z_val = f"{vol_z.iloc[-1]:.2f}" if not vol_z.empty else "N/A"

        price_summary = (
            f"Current: ${current:.2f}\n"
            f"1mo return: {mo1_ret:.1f}%\n"
            f"3mo return: {mo3_ret:.1f}%\n"
            f"RSI(14): {rsi_val}\n"
            f"Volume Z-score: {vol_z_val}\n"
            f"Chart: {price_chart(df, 30)}"
        )

        return {
            "ticker": ticker,
            "fund": fund,
            "df": df,
            "news": news,
            "price_summary": price_summary,
            "rsi_val": rsi_val,
            "current": current,
            "mo3_ret": mo3_ret,
        }
    except Exception as e:
        console.print(f"[red]  Error fetching {ticker}: {e}[/red]")
        return None


def make_stock_analysis_example(ctx: dict) -> dict | None:
    """Generate a full stock analysis instruction-response pair."""
    from analysis.reports import ANALYST_SYSTEM, _market_context, generate_stock_analysis
    from analysis.sentiment import aggregate_sentiment, analyze_sentiment
    from ui.charts import format_large_number

    ticker = ctx["ticker"]
    fund = ctx["fund"]
    news = ctx["news"]
    price_summary = ctx["price_summary"]

    sentiments = analyze_sentiment(news[:5])
    agg = aggregate_sentiment(sentiments)

    instruction = (
        "You are a senior equity research analyst at a top-tier investment bank. "
        "Given the following stock data, provide a comprehensive analyst-style assessment "
        "covering: recent performance, valuation, news sentiment, key risks, bull/bear case, "
        "and near-term outlook. Write concisely with specific numbers."
    )

    # ETFs have no P/E / EPS — skip their analysis example
    if not fund.get("sector") and not fund.get("pe_ratio"):
        return None

    eps = fund.get("eps")
    eps_str = f"${eps:.2f}" if isinstance(eps, (int, float)) else "N/A"
    hi = fund.get("52w_high")
    lo = fund.get("52w_low")
    tgt = fund.get("target_price")

    fund_str = (
        f"Company: {_v(fund.get('name'), ticker)} ({ticker})\n"
        f"Sector: {_v(fund.get('sector'))} | Industry: {_v(fund.get('industry'))}\n"
        f"Market Cap: {format_large_number(fund.get('market_cap'))}\n"
        f"P/E: {_v(fund.get('pe_ratio'))} | Fwd P/E: {_v(fund.get('forward_pe'))}\n"
        f"EPS: {eps_str} | Revenue: {format_large_number(fund.get('revenue'))}\n"
        f"Profit Margin: {_v(fund.get('profit_margin'))} | Beta: {_v(fund.get('beta'))}\n"
        f"52W High: {f'${hi:.2f}' if isinstance(hi, float) else 'N/A'} | "
        f"52W Low: {f'${lo:.2f}' if isinstance(lo, float) else 'N/A'}\n"
        f"Analyst Target: {f'${tgt:.2f}' if isinstance(tgt, float) else 'N/A'} | "
        f"Rec: {_v(fund.get('recommendation'))}"
    )
    news_lines = "\n".join(f"- [{h.get('source', '')}] {h.get('title', '')}" for h in news[:5])
    sentiment_str = (
        f"Overall: {agg.get('overall', 'N/A')} (score={agg.get('score', 0):.2f}) | "
        f"Positive: {agg.get('positive', 0)} Negative: {agg.get('negative', 0)} Neutral: {agg.get('neutral', 0)}"
    )

    input_text = (
        f"{_market_context()}\n\n"
        f"Fundamentals:\n{fund_str}\n\n"
        f"Price Action:\n{price_summary}\n\n"
        f"Recent News:\n{news_lines}\n\n"
        f"Sentiment: {sentiment_str}"
    )

    output = generate_stock_analysis(ticker, fund, price_summary, news, agg)
    if _is_error(output):
        return None

    return {
        "instruction": instruction,
        "input": input_text,
        "output": output,
        "task_type": "stock_analysis",
        "ticker": ticker,
    }


def make_ask_example(ctx: dict, question_template: str) -> dict | None:
    """Generate a Q&A instruction-response pair for a single question."""
    from analysis.llm import ask_llm
    from analysis.reports import ANALYST_SYSTEM, _market_context
    from ui.charts import format_large_number

    ticker = ctx["ticker"]
    fund = ctx["fund"]
    current = ctx["current"]
    mo3_ret = ctx["mo3_ret"]
    rsi_val = ctx["rsi_val"]

    question = question_template.format(ticker=ticker)

    short_pct = fund.get("short_pct_float")
    short_str = f", short float: {short_pct * 100:.1f}%" if short_pct else ""

    hi = fund.get("52w_high")
    lo = fund.get("52w_low")
    tgt = fund.get("target_price")

    live_data = (
        f"{ticker} ({_v(fund.get('name'), ticker)}):\n"
        f"  Price: ${current:.2f}  |  3mo return: {mo3_ret:+.1f}%  |  RSI(14): {rsi_val}\n"
        f"  Sector: {_v(fund.get('sector'))}  |  Market cap: {format_large_number(fund.get('market_cap'))}\n"
        f"  P/E: {_v(fund.get('pe_ratio'))}  |  Fwd P/E: {_v(fund.get('forward_pe'))}  |  Beta: {_v(fund.get('beta'))}\n"
        f"  52w high: {f'${hi:.2f}' if isinstance(hi, float) else 'N/A'}  |  "
        f"52w low: {f'${lo:.2f}' if isinstance(lo, float) else 'N/A'}\n"
        f"  Analyst target: {f'${tgt:.2f}' if isinstance(tgt, float) else 'N/A'}  |  "
        f"Rec: {_v(fund.get('recommendation'))}{short_str}"
    )

    instruction = (
        "You are a senior market analyst. Answer the user's question concisely and directly, "
        "referencing the live market data provided. Be specific with numbers and avoid generic advice."
    )
    input_text = (
        f"{_market_context()}\n\n"
        f"User question: {question}\n\n"
        f"Live market data:\n{live_data}"
    )

    prompt = (
        f"{_market_context()}\n\n"
        f"User question: {question}\n\n"
        f"Live market data:\n{live_data}\n\n"
        "Answer directly and concisely as a senior market analyst. Reference the data above where relevant."
    )
    output = ask_llm(prompt, system=ANALYST_SYSTEM)
    if _is_error(output):
        return None

    return {
        "instruction": instruction,
        "input": input_text,
        "output": output,
        "task_type": "ask",
        "ticker": ticker,
    }


def make_market_overview_example() -> dict | None:
    """Generate a market overview instruction-response pair."""
    from data.market import get_index_data, get_sector_performance, get_top_movers
    from analysis.reports import _market_context, generate_market_overview

    try:
        index_data = get_index_data()
        sector_data = get_sector_performance()
        movers = get_top_movers()
    except Exception as e:
        console.print(f"[red]  Error fetching market data: {e}[/red]")
        return None

    instruction = (
        "You are a senior market strategist. Given today's market data, write a concise "
        "market overview (3-4 paragraphs) covering: key index movements and what they signal, "
        "sector rotation, notable movers, and overall market sentiment and near-term outlook."
    )

    lines = ["## Market Indices"]
    for d in index_data.values():
        lines.append(f"- {d['name']}: {d['price']:.2f} ({d['change_pct']:+.2f}%)")
    lines.append("\n## Sector Performance")
    for name, d in sorted(sector_data.items(), key=lambda x: x[1]["change_pct"], reverse=True):
        lines.append(f"- {name}: {d['change_pct']:+.2f}%")
    lines.append("\n## Top Gainers")
    for m in movers.get("gainers", [])[:5]:
        lines.append(f"- {m['ticker']}: ${m['price']:.2f} ({m['change_pct']:+.2f}%)")
    lines.append("\n## Top Losers")
    for m in movers.get("losers", [])[:5]:
        lines.append(f"- {m['ticker']}: ${m['price']:.2f} ({m['change_pct']:+.2f}%)")

    input_text = f"{_market_context()}\n\n" + "\n".join(lines)

    output = generate_market_overview(index_data, sector_data, movers)
    if _is_error(output):
        return None

    return {
        "instruction": instruction,
        "input": input_text,
        "output": output,
        "task_type": "market_overview",
        "ticker": "market_overview",
    }


@click.command()
@click.option("--tickers", default=",".join(TICKERS), show_default=False,
              help="Comma-separated tickers to process (default: 23 major stocks).")
@click.option("--limit", default=0, show_default=True,
              help="Stop after N examples total (0 = no limit).")
@click.option("--delay", default=1.5, show_default=True,
              help="Seconds to wait between LLM calls (avoid rate limits).")
@click.option("--output", default="training_data.jsonl", show_default=True,
              help="Output JSONL file path.")
@click.option("--ask-per-ticker", default=2, show_default=True,
              help="Number of Q&A examples to generate per ticker.")
def main(tickers, limit, delay, output, ask_per_ticker):
    """Generate instruction-tuning training data from live market data + LLM responses.

    Each ticker produces: 1 stock analysis example + N ask Q&A examples.
    A single market overview example is also generated.
    All examples are appended to the output JSONL — safe to re-run (skips done tickers).
    """
    ticker_list = [t.strip().upper() for t in tickers.split(",") if t.strip()]
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load already-completed tickers so we can resume interrupted runs
    done_tickers: set[str] = set()
    existing_count = 0
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                try:
                    ex = json.loads(line)
                    t = ex.get("ticker")
                    if t:
                        done_tickers.add(t)
                    existing_count += 1
                except Exception:
                    pass
        if existing_count:
            console.print(f"[dim]Resuming: {existing_count} existing examples, "
                          f"{len(done_tickers)} tickers done.[/dim]")

    total_written = existing_count

    with open(output_path, "a") as out_f:

        def write(ex: dict | None) -> bool:
            nonlocal total_written
            if ex is None:
                return False
            out_f.write(json.dumps(ex) + "\n")
            out_f.flush()
            total_written += 1
            return True

        # Market overview (generated once)
        if "market_overview" not in done_tickers:
            console.print("[bold cyan]Generating market overview example...[/bold cyan]")
            if write(make_market_overview_example()):
                console.print("[green]  ✓ market overview[/green]")
            time.sleep(delay)

        # Per-ticker examples
        todo = [t for t in ticker_list if t not in done_tickers]
        console.print(f"\n[bold cyan]Processing {len(todo)} tickers "
                      f"({len(ticker_list) - len(todo)} already done)...[/bold cyan]")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            bar = progress.add_task("", total=len(todo))

            for ticker in todo:
                progress.update(bar, description=f"[cyan]{ticker}[/cyan]")

                ctx = fetch_stock_context(ticker)
                if ctx is None:
                    progress.advance(bar)
                    continue

                # Stock analysis
                try:
                    write(make_stock_analysis_example(ctx))
                    time.sleep(delay)
                except Exception as e:
                    console.print(f"[red]  {ticker} analysis error: {e}[/red]")

                if limit and total_written >= limit:
                    break

                # Ask Q&A examples
                questions = random.sample(ASK_QUESTIONS, min(ask_per_ticker, len(ASK_QUESTIONS)))
                for q_template in questions:
                    try:
                        write(make_ask_example(ctx, q_template))
                        time.sleep(delay)
                    except Exception as e:
                        console.print(f"[red]  {ticker} ask error: {e}[/red]")

                    if limit and total_written >= limit:
                        break

                progress.advance(bar)

                if limit and total_written >= limit:
                    console.print(f"[yellow]Limit of {limit} examples reached.[/yellow]")
                    break

    console.print(
        f"\n[bold green]Done! {total_written} examples saved to {output_path}[/bold green]"
    )
    console.print(
        "[dim]Next step: upload training_data.jsonl to Google Colab and run "
        "notebooks/FinAnalyst_Generative_Full.ipynb to train iPwnds/finanalyst-qwen1.5b-final.[/dim]"
    )


if __name__ == "__main__":
    main()

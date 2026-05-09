import click
from rich.console import Console

from data.cache import enable_bypass
from ui.terminal import (
    console, print_header, print_index_bar, print_sector_table,
    print_movers_table, print_fundamentals_table, print_price_summary,
    print_sentiment_summary, print_analysis, print_signals,
    print_comparison_table, print_watchlist, print_digest_header,
    print_model_cards, status_spinner,
)
from ui.charts import price_chart
from data.market import (
    get_stock_data, get_fundamentals, get_index_data,
    get_sector_performance, get_top_movers, calculate_rsi,
    calculate_volume_zscore,
)
from data.news import fetch_stock_news
from data.watchlist import load_watchlist, add_to_watchlist, remove_from_watchlist
from analysis.sentiment import analyze_sentiment, aggregate_sentiment
from analysis.reports import (
    generate_market_overview, generate_stock_analysis,
    generate_comparison, generate_signal_analysis,
)
from analysis.signals import scan_ticker


@click.group()
@click.option("--no-cache", is_flag=True, default=False, help="Bypass cache and fetch fresh data.")
@click.pass_context
def cli(ctx, no_cache):
    """FinSight — Bloomberg-style financial terminal."""
    ctx.ensure_object(dict)
    if no_cache:
        enable_bypass()
        console.print("[dim]Cache bypassed — fetching fresh data.[/dim]")


@cli.command()
def overview():
    """Market overview — indices, sectors, top movers, and AI analysis."""
    print_header()

    with status_spinner("Fetching market data..."):
        index_data = get_index_data()
        sector_data = get_sector_performance()
        movers = get_top_movers()

    print_index_bar(index_data)
    console.print()
    print_sector_table(sector_data)
    console.print()
    print_movers_table(movers)

    sentiment_summary = ""
    with status_spinner("Analyzing market sentiment..."):
        market_news = fetch_stock_news("SPY", days=1)
        if market_news:
            sentiments = analyze_sentiment(market_news[:10])
            agg = aggregate_sentiment(sentiments)
            sentiment_summary = (
                f"Market news: {agg['overall'].upper()} "
                f"(score {agg['score']:+.2f}, "
                f"{agg['positive']}↑ {agg['neutral']}~ {agg['negative']}↓ "
                f"out of {agg['total']} headlines)"
            )
            console.print()
            print_sentiment_summary(sentiments, agg, market_news[:10])

    with status_spinner("Generating AI market analysis..."):
        analysis = generate_market_overview(index_data, sector_data, movers, sentiment_summary)

    console.print()
    print_analysis("AI Market Overview", analysis)


@cli.command()
@click.argument("ticker")
def analyze(ticker):
    """Full stock deep-dive with AI analysis."""
    ticker = ticker.upper()
    print_header()

    with status_spinner(f"Fetching data for {ticker}..."):
        df = get_stock_data(ticker, period="3mo")
        fund = get_fundamentals(ticker)
        news = fetch_stock_news(ticker, company_name=fund.get("name", ""))

    if df.empty:
        console.print(f"[red]Could not fetch data for {ticker}. Check the ticker symbol.[/red]")
        return

    print_price_summary(ticker, df)
    console.print()
    print_fundamentals_table(ticker, fund)

    with status_spinner("Analyzing news sentiment..."):
        sentiments = analyze_sentiment(news)
        agg = aggregate_sentiment(sentiments)

    console.print()
    print_sentiment_summary(sentiments, agg, news)

    current = df["Close"].iloc[-1]
    rsi = calculate_rsi(df)
    rsi_val = rsi.iloc[-1] if not rsi.empty else "N/A"
    price_summary = f"""Current: ${current:.2f}
1mo return: {((df['Close'].iloc[-1] / df['Close'].iloc[-22] - 1) * 100) if len(df) > 22 else 0:.1f}%
3mo return: {((df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100):.1f}%
RSI(14): {f'{rsi_val:.1f}' if isinstance(rsi_val, float) else rsi_val}
Chart: {price_chart(df, 30)}"""

    with status_spinner("Generating AI analysis..."):
        analysis = generate_stock_analysis(ticker, fund, price_summary, news, agg)

    console.print()
    print_analysis(f"{ticker} — AI Analysis", analysis)


@cli.command()
@click.argument("ticker")
def sentiment(ticker):
    """Sentiment breakdown from recent news."""
    ticker = ticker.upper()
    print_header()

    with status_spinner(f"Fetching news for {ticker}..."):
        fund = get_fundamentals(ticker)
        news = fetch_stock_news(ticker, company_name=fund.get("name", ""))

    if not news:
        console.print(f"[red]No news found for {ticker}.[/red]")
        return

    with status_spinner("Analyzing sentiment..."):
        sentiments = analyze_sentiment(news)
        agg = aggregate_sentiment(sentiments)

    print_sentiment_summary(sentiments, agg, news)


@cli.command()
def scan():
    """Scan watchlist for signals (unusual volume, breakouts, RSI extremes)."""
    print_header()
    tickers = load_watchlist()

    if not tickers:
        console.print("[yellow]Watchlist is empty. Add tickers with: watchlist add <TICKER>[/yellow]")
        return

    all_signals = []
    for t in tickers:
        with status_spinner(f"Scanning {t}..."):
            try:
                news = fetch_stock_news(t, days=3)
                sentiments = analyze_sentiment(news[:5])
                agg = aggregate_sentiment(sentiments)
                score = agg.get("score", 0.0)
            except Exception:
                score = 0.0
            signals = scan_ticker(t, sentiment_score=score)
            all_signals.extend(signals)

    print_signals(all_signals)

    if all_signals:
        with status_spinner("Generating AI signal analysis..."):
            analysis = generate_signal_analysis(all_signals)
        console.print()
        print_analysis("AI Signal Analysis", analysis)


@cli.command()
@click.argument("ticker1")
@click.argument("ticker2")
def compare(ticker1, ticker2):
    """Peer comparison between two stocks."""
    ticker1, ticker2 = ticker1.upper(), ticker2.upper()
    print_header()

    with status_spinner(f"Fetching data for {ticker1} and {ticker2}..."):
        fund1 = get_fundamentals(ticker1)
        fund2 = get_fundamentals(ticker2)
        news1 = fetch_stock_news(ticker1, company_name=fund1.get("name", ""))
        news2 = fetch_stock_news(ticker2, company_name=fund2.get("name", ""))

    print_comparison_table(ticker1, fund1, ticker2, fund2)

    with status_spinner("Analyzing news sentiment..."):
        sent1 = analyze_sentiment(news1[:5]) if news1 else []
        agg1  = aggregate_sentiment(sent1)
        sent2 = analyze_sentiment(news2[:5]) if news2 else []
        agg2  = aggregate_sentiment(sent2)

    if sent1:
        console.print(f"\n[bold cyan]{ticker1} News Sentiment[/bold cyan]")
        print_sentiment_summary(sent1, agg1, news1[:5])
    if sent2:
        console.print(f"\n[bold cyan]{ticker2} News Sentiment[/bold cyan]")
        print_sentiment_summary(sent2, agg2, news2[:5])

    with status_spinner("Generating AI comparison..."):
        analysis = generate_comparison(ticker1, fund1, ticker2, fund2)

    console.print()
    print_analysis(f"{ticker1} vs {ticker2}", analysis)


@cli.group()
def watchlist():
    """Manage your personal watchlist."""
    pass


@watchlist.command("add")
@click.argument("ticker")
def watchlist_add(ticker):
    """Add a ticker to your watchlist."""
    if add_to_watchlist(ticker):
        console.print(f"[green]Added {ticker.upper()} to watchlist.[/green]")
    else:
        console.print(f"[yellow]{ticker.upper()} is already on your watchlist.[/yellow]")


@watchlist.command("remove")
@click.argument("ticker")
def watchlist_remove(ticker):
    """Remove a ticker from your watchlist."""
    if remove_from_watchlist(ticker):
        console.print(f"[green]Removed {ticker.upper()} from watchlist.[/green]")
    else:
        console.print(f"[yellow]{ticker.upper()} is not on your watchlist.[/yellow]")


@watchlist.command("show")
def watchlist_show():
    """Show your watchlist with current data."""
    print_header()
    tickers = load_watchlist()

    if not tickers:
        console.print("[yellow]Watchlist is empty. Add tickers with: watchlist add <TICKER>[/yellow]")
        return

    data = []
    with status_spinner(f"Fetching data for {len(tickers)} stocks..."):
        for t in tickers:
            try:
                df = get_stock_data(t, period="3mo")
                fund = get_fundamentals(t)
                if not df.empty and len(df) >= 2:
                    current = df["Close"].iloc[-1]
                    prev = df["Close"].iloc[-2]
                    change_pct = ((current - prev) / prev) * 100
                    chart = price_chart(df, 15)
                else:
                    current = 0
                    change_pct = 0
                    chart = ""
                data.append({
                    "ticker": t,
                    "name": fund.get("name", t),
                    "price": current,
                    "change_pct": change_pct,
                    "chart": chart,
                    "earnings": fund.get("earnings_date", "N/A") or "N/A",
                })
            except Exception:
                data.append({"ticker": t, "name": t, "price": 0, "change_pct": 0, "chart": "", "earnings": "N/A"})

    print_watchlist(tickers, data)


@cli.command()
def digest():
    """Morning briefing — full watchlist summary with AI analysis."""
    from datetime import datetime

    print_header()
    tickers = load_watchlist()

    if not tickers:
        console.print("[yellow]Watchlist is empty. Add tickers with: watchlist add <TICKER>[/yellow]")
        return

    print_digest_header(datetime.now().strftime("%A, %B %d, %Y"), len(tickers))

    all_signals = []
    digest_parts = []

    for t in tickers:
        console.print(f"\n[bold cyan]━━━ {t} ━━━[/bold cyan]")

        with status_spinner(f"Processing {t}..."):
            df = get_stock_data(t, period="3mo")
            fund = get_fundamentals(t)
            news = fetch_stock_news(t, company_name=fund.get("name", ""), days=3)
            sentiments = analyze_sentiment(news[:5])
            agg = aggregate_sentiment(sentiments)
            signals = scan_ticker(t, sentiment_score=agg.get("score", 0))

        if not df.empty:
            print_price_summary(t, df)

        if sentiments:
            console.print()
            print_sentiment_summary(sentiments, agg, news[:5])

        if signals:
            all_signals.extend(signals)
            print_signals(signals)

        digest_parts.append(
            f"- {t} ({fund.get('name', '')}): sentiment={agg.get('overall', 'N/A')} "
            f"(score={agg.get('score', 0):.2f}), signals={len(signals)}"
        )

    if digest_parts:
        console.print(f"\n[bold cyan]━━━ AI DIGEST ━━━[/bold cyan]")
        with status_spinner("Generating morning digest..."):
            from analysis.llm import ask_llm
            prompt = f"""Write a concise morning briefing (3-4 paragraphs) for this watchlist:

{chr(10).join(digest_parts)}

Signals detected: {len(all_signals)}

Cover: key themes, what to watch today, and any actionable items."""

            analysis = ask_llm(
                prompt,
                system="You are a senior market strategist writing a morning briefing for a portfolio manager. Be concise and actionable.",
            )

        print_analysis("Morning Digest", analysis)


@cli.command()
@click.argument("question", nargs=-1, required=True)
def ask(question):
    """Ask a free-form market question in plain English.

    The AI detects any ticker symbols in your question, fetches relevant live
    data, and answers like a senior analyst. No need to know the exact commands.

    Examples:

      python main.py ask Is NVDA overbought right now?

      python main.py ask Compare AAPL and MSFT valuation

      python main.py ask What sectors are leading today?

      python main.py ask Should I be worried about TSLA earnings?
    """
    import re
    from analysis.llm import ask_llm
    from analysis.reports import _market_context, ANALYST_SYSTEM
    from ui.charts import format_large_number

    q = " ".join(question)
    print_header()

    # Extract potential ticker symbols: uppercase sequences of 1–5 letters
    # that aren't common English words or financial abbreviations
    _stop = {
        "A", "I", "AN", "THE", "IS", "IT", "IN", "AT", "OR", "AND", "FOR",
        "ARE", "WAS", "BE", "TO", "OF", "DO", "SO", "IF", "MY", "BY", "UP",
        "US", "AI", "ON", "ME", "WE", "HE", "SHE", "AS", "NO", "GO", "DO",
        "CPI", "GDP", "PE", "EPS", "ETF", "IPO", "RSI", "MA", "EMA",
    }
    raw_tickers = re.findall(r"\b[A-Z]{1,5}\b", q)
    tickers = [t for t in raw_tickers if t not in _stop][:3]

    context_parts: list[str] = []

    if tickers:
        with status_spinner(f"Fetching data for {', '.join(tickers)}..."):
            for ticker in tickers:
                try:
                    fund = get_fundamentals(ticker)
                    df = get_stock_data(ticker, period="3mo")
                    if df.empty:
                        continue
                    current = df["Close"].iloc[-1]
                    mo3_ret = (current / df["Close"].iloc[0] - 1) * 100
                    rsi_series = calculate_rsi(df)
                    rsi_val = f"{rsi_series.iloc[-1]:.1f}" if not rsi_series.empty else "N/A"
                    short_pct = fund.get("short_pct_float")
                    short_str = f", short float: {short_pct*100:.1f}%" if short_pct else ""
                    context_parts.append(
                        f"{ticker} ({fund.get('name', ticker)}):\n"
                        f"  Price: ${current:.2f}  |  3mo return: {mo3_ret:+.1f}%  |  RSI(14): {rsi_val}\n"
                        f"  Sector: {fund.get('sector', 'N/A')}  |  Market cap: {format_large_number(fund.get('market_cap'))}\n"
                        f"  P/E: {fund.get('pe_ratio', 'N/A')}  |  Fwd P/E: {fund.get('forward_pe', 'N/A')}  |  Beta: {fund.get('beta', 'N/A')}\n"
                        f"  52w high: ${fund.get('52w_high', 'N/A')}  |  52w low: ${fund.get('52w_low', 'N/A')}\n"
                        f"  Analyst target: ${fund.get('target_price', 'N/A')}  |  Rec: {fund.get('recommendation', 'N/A')}{short_str}\n"
                        f"  Earnings date: {fund.get('earnings_date', 'N/A')}"
                    )
                except Exception:
                    continue
    else:
        # General market question — provide index context
        with status_spinner("Fetching market context..."):
            try:
                index_data = get_index_data()
                for d in index_data.values():
                    context_parts.append(f"{d['name']}: {d['price']:.2f} ({d['change_pct']:+.2f}%)")
            except Exception:
                pass

    context = "\n".join(context_parts) if context_parts else "No specific market data retrieved — answer from general knowledge."

    prompt = f"""{_market_context()}

User question: {q}

Live market data:
{context}

Answer directly and concisely as a senior market analyst. Reference the data above where relevant.
If the question requires data not provided (e.g. options flow, insider transactions), acknowledge the gap and answer from general market knowledge and reasoning."""

    with status_spinner("Thinking..."):
        answer = ask_llm(prompt, system=ANALYST_SYSTEM)

    console.print()
    print_analysis("AI Analyst", answer)


@cli.command()
def models():
    """Show info about the custom-trained AI models and run a live demo."""
    from analysis.llm import ask_llm
    from analysis.sentiment import analyze_sentiment

    print_header()
    print_model_cards()

    # ── Live sentiment demo ───────────────────────────────────────────────────
    console.print("\n[bold cyan]━━━ Live Demo: Sentiment Classifier ━━━[/bold cyan]")
    headline_texts = [
        "Apple reports record quarterly earnings, beats Wall Street estimates",
        "Federal Reserve signals further rate hikes amid persistent inflation",
        "Tesla misses delivery targets as EV demand slows globally",
    ]
    with status_spinner("Running sentiment classification..."):
        sentiments = analyze_sentiment([{"title": t} for t in headline_texts])
    for h, s in zip(headline_texts, sentiments):
        label = s.get("sentiment", "N/A")
        score = s.get("confidence", 0)
        color = "green" if label == "positive" else "red" if label == "negative" else "yellow"
        console.print(f"  [{color}]{label:8s}[/{color}]  ({score:.2%})  {h}")

    # ── Live LLM demo ─────────────────────────────────────────────────────────
    console.print("\n[bold cyan]━━━ Live Demo: Generative Analyst LLM ━━━[/bold cyan]")
    demo_q = "What macro indicators should a long-term equity investor watch most closely right now, and why?"
    console.print(f"[dim]Q: {demo_q}[/dim]\n")
    with status_spinner("Generating analyst response..."):
        from analysis.reports import ANALYST_SYSTEM
        answer = ask_llm(demo_q, system=ANALYST_SYSTEM)
    print_analysis("iPwnds/finanalyst-qwen1.5b", answer)


@cli.group()
def cache():
    """Manage the local data cache."""
    pass


@cache.command("clear")
def cache_clear_cmd():
    """Clear all cached market data."""
    from data.cache import cache_clear
    cache_clear()
    console.print("[green]Cache cleared.[/green]")


@cache.command("stats")
def cache_stats():
    """Show cache size and age."""
    import sqlite3
    from datetime import datetime
    from config import CACHE_DB

    if not CACHE_DB.exists():
        console.print("[yellow]No cache found.[/yellow]")
        return

    conn = sqlite3.connect(str(CACHE_DB))
    row = conn.execute("SELECT COUNT(*), MIN(timestamp), MAX(timestamp) FROM cache").fetchone()
    conn.close()

    count, oldest, newest = row
    console.print(f"[cyan]Entries:[/cyan]  {count}")
    if oldest:
        console.print(f"[cyan]Oldest:[/cyan]   {datetime.fromtimestamp(oldest).strftime('%Y-%m-%d %H:%M')}")
    if newest:
        console.print(f"[cyan]Newest:[/cyan]   {datetime.fromtimestamp(newest).strftime('%Y-%m-%d %H:%M')}")


@cli.command()
@click.option("--samples", default=50, show_default=True, help="Number of Financial PhraseBank samples to evaluate.")
@click.option(
    "--strategy",
    default="classifier",
    show_default=True,
    type=click.Choice(["zero-shot", "few-shot", "classifier", "all"]),
    help="'classifier' benchmarks iPwnds/finsentiment-distilbert. 'all' compares all three.",
)
def evaluate(samples, strategy):
    """Benchmark sentiment accuracy against Financial PhraseBank.

    classifier  — iPwnds/finsentiment-distilbert (fine-tuned DistilBERT, F1 0.9737)
    zero-shot   — iPwnds/finanalyst-qwen1.5b with no examples
    few-shot    — iPwnds/finanalyst-qwen1.5b with 5 labeled examples
    all         — run all three and print a side-by-side comparison
    """
    import random
    from evaluation.sentiment_eval import (
        load_phrasebank, evaluate_sample_llm, evaluate_batch_classifier,
        compute_metrics, print_metrics, print_confusion_matrix, print_comparison,
    )

    data = load_phrasebank()
    console.print(f"[bold]Loaded {len(data)} entries from Financial PhraseBank[/bold]")

    if len(data) > samples:
        data = random.sample(data, samples)
    console.print(f"Evaluating [cyan]{len(data)}[/cyan] samples · strategy=[cyan]{strategy}[/cyan]\n")

    strategies = ["zero-shot", "few-shot", "classifier"] if strategy == "all" else [strategy]
    all_metrics: dict = {}

    for strat in strategies:
        true_labels = [e["label"] for e in data]

        if strat == "classifier":
            with status_spinner("Running finsentiment-distilbert classifier..."):
                pred_labels = evaluate_batch_classifier(data)
        else:
            pred_labels = []
            with status_spinner(f"Running {strat} evaluation..."):
                for i, entry in enumerate(data):
                    pred_labels.append(evaluate_sample_llm(entry["text"], strategy=strat))
                    if (i + 1) % 10 == 0:
                        acc = sum(1 for t, p in zip(true_labels[:i+1], pred_labels) if t == p) / (i + 1)
                        console.log(f"  [{i+1}/{len(data)}] running accuracy: {acc:.1%}")

        metrics = compute_metrics(true_labels, pred_labels)
        all_metrics[strat] = metrics
        print_metrics(metrics, strat)
        print_confusion_matrix(true_labels, pred_labels)
        console.print()

    if len(all_metrics) > 1:
        print_comparison(all_metrics)

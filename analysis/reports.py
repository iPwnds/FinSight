"""AI analyst report generation.

Each function assembles a structured data context from market data, fundamentals,
and sentiment, then calls the LLM with a senior-analyst system prompt to produce
a research-style narrative. Market status (open/pre-market/post-market/weekend)
is injected into every prompt so the model doesn't misstate market timing.
"""

from datetime import datetime
import zoneinfo
from analysis.llm import ask_llm
from ui.charts import format_large_number


ANALYST_SYSTEM = """You are a senior equity research analyst at a top-tier investment bank.
Write concise, data-driven analysis in a professional tone. Reference specific numbers from
the data provided. Structure your analysis clearly with sections. Be balanced — note both
bull and bear cases. Never say the market "closed" if it is currently open — use the
market status context provided in each prompt."""


def _market_context() -> str:
    """Return a precise market status string for injecting into LLM prompts.

    Determines whether the NYSE/NASDAQ is currently open, in pre-market,
    post-market, or weekend session based on Eastern Time.
    """
    et = zoneinfo.ZoneInfo("America/New_York")
    now_et = datetime.now(et)
    time_str = now_et.strftime("%H:%M ET on %A, %B %d, %Y")

    market_open = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
    market_close = now_et.replace(hour=16, minute=0, second=0, microsecond=0)
    is_weekday = now_et.weekday() < 5

    if is_weekday and market_open <= now_et < market_close:
        status = "the market is currently OPEN — this is live intraday data, not end-of-day. Do NOT say the market 'closed'."
    elif is_weekday and now_et < market_open:
        status = "the market has NOT yet opened today — this is PRE-MARKET. The data reflects the previous session's closing prices."
    elif is_weekday and now_et >= market_close:
        status = "the market has closed for today's session — this reflects today's end-of-day closing data."
    else:
        status = "it is the weekend — the market is closed. The data reflects the most recent week's closing prices."

    return f"The current time is {time_str}. Note: {status}"


def generate_market_overview(index_data: dict, sector_data: dict, top_movers: dict, sentiment_summary: str = "") -> str:
    """Generate a 3-4 paragraph AI market overview from current index and sector data.

    Args:
        index_data: Dict of index prices and daily changes (from get_index_data).
        sector_data: Dict of sector ETF performance (from get_sector_performance).
        top_movers: Dict with 'gainers' and 'losers' lists (from get_top_movers).
        sentiment_summary: Optional aggregated news sentiment string.
    """
    data_str = "## Market Indices\n"
    for idx, d in index_data.items():
        data_str += f"- {d['name']}: {d['price']:.2f} ({d['change_pct']:+.2f}%)\n"

    data_str += "\n## Sector Performance\n"
    for name, d in sorted(sector_data.items(), key=lambda x: x[1]["change_pct"], reverse=True):
        data_str += f"- {name}: {d['change_pct']:+.2f}%\n"

    data_str += "\n## Top Gainers\n"
    for m in top_movers.get("gainers", []):
        data_str += f"- {m['ticker']}: ${m['price']:.2f} ({m['change_pct']:+.2f}%)\n"

    data_str += "\n## Top Losers\n"
    for m in top_movers.get("losers", []):
        data_str += f"- {m['ticker']}: ${m['price']:.2f} ({m['change_pct']:+.2f}%)\n"

    if sentiment_summary:
        data_str += f"\n## News Sentiment\n{sentiment_summary}\n"

    prompt = f"""{_market_context()}

Given today's market data, write a concise market overview (3-4 paragraphs) covering:
1. Key index movements and what they signal
2. Sector rotation — which sectors are leading/lagging and why
3. Notable movers — what's driving the biggest gainers and losers
4. Overall market sentiment and outlook for the near term

Market Data:
{data_str}"""

    return ask_llm(prompt, system=ANALYST_SYSTEM)


def generate_stock_analysis(ticker: str, fundamentals: dict, price_data_summary: str,
                            news_headlines: list[dict], sentiment_data: dict) -> str:
    """Generate a comprehensive AI analyst report for a single stock.

    Covers recent performance, valuation, news sentiment, key risks, and a
    bull/bear case structured as a sell-side equity research note.

    Args:
        ticker: Stock ticker symbol.
        fundamentals: Dict from get_fundamentals (P/E, EPS, margins, etc.).
        price_data_summary: Pre-formatted string with price action and technicals.
        news_headlines: List of recent news dicts.
        sentiment_data: Aggregated sentiment dict from aggregate_sentiment.
    """
    def _f(val, default="N/A"):
        return val if val is not None else default

    def _dollar(val):
        return f"${val:,.2f}" if isinstance(val, (int, float)) else "N/A"

    def _large(val):
        return f"${val:,.0f}" if isinstance(val, (int, float)) and val else "N/A"

    fund_str = f"""Company: {_f(fundamentals.get('name'), ticker)} ({ticker})
Sector: {_f(fundamentals.get('sector'))} | Industry: {_f(fundamentals.get('industry'))}
Market Cap: {_large(fundamentals.get('market_cap'))}
P/E Ratio: {_f(fundamentals.get('pe_ratio'))} | Forward P/E: {_f(fundamentals.get('forward_pe'))}
EPS: {_dollar(fundamentals.get('eps'))} | Revenue: {_large(fundamentals.get('revenue'))}
Profit Margin: {_f(fundamentals.get('profit_margin'))}
Dividend Yield: {_f(fundamentals.get('dividend_yield'))}
Beta: {_f(fundamentals.get('beta'))}
52W High: {_dollar(fundamentals.get('52w_high'))} | 52W Low: {_dollar(fundamentals.get('52w_low'))}
50D Avg: {_dollar(fundamentals.get('50d_avg'))} | 200D Avg: {_dollar(fundamentals.get('200d_avg'))}
Analyst Target: {_dollar(fundamentals.get('target_price'))} | Rec: {_f(fundamentals.get('recommendation'))}"""

    news_str = ""
    for h in news_headlines[:5]:
        news_str += f"- [{h.get('source', '')}] {h.get('title', '')}\n"

    sentiment_str = f"Overall: {sentiment_data.get('overall', 'N/A')} (Score: {sentiment_data.get('score', 0):.2f})"
    sentiment_str += f" | Positive: {sentiment_data.get('positive', 0)} | Negative: {sentiment_data.get('negative', 0)} | Neutral: {sentiment_data.get('neutral', 0)}"

    prompt = f"""{_market_context()}

Provide a comprehensive analyst-style assessment of {ticker} covering:

1. **Recent Performance** — price action, trend, and technical levels
2. **Valuation** — is it cheap/expensive relative to earnings, sector, and history?
3. **Sentiment** — what does news sentiment tell us?
4. **Key Risks** — what could go wrong?
5. **Bull Case / Bear Case** — structured arguments for both sides
6. **Outlook** — your near-term view

Fundamentals:
{fund_str}

Price Action:
{price_data_summary}

Recent News:
{news_str}

Sentiment Analysis:
{sentiment_str}"""

    return ask_llm(prompt, system=ANALYST_SYSTEM)


def generate_comparison(ticker1: str, fund1: dict, ticker2: str, fund2: dict) -> str:
    """Generate an AI peer comparison between two stocks.

    Covers valuation, growth profiles, risk, and which looks more attractive.
    """
    def _f(val, default="N/A"):
        return val if val is not None else default

    def _fmt(f: dict) -> str:
        return f"""  Name: {_f(f.get('name'))}
  Sector: {_f(f.get('sector'))} | Industry: {_f(f.get('industry'))}
  Market Cap: {format_large_number(f.get('market_cap'))}
  P/E: {_f(f.get('pe_ratio'))} | Fwd P/E: {_f(f.get('forward_pe'))}
  EPS: {_f(f.get('eps'))} | Revenue: {format_large_number(f.get('revenue'))}
  Margin: {_f(f.get('profit_margin'))} | Beta: {_f(f.get('beta'))}
  Div Yield: {_f(f.get('dividend_yield'))}"""

    prompt = f"""{_market_context()}

Compare these two stocks as a peer analysis:

{ticker1}:
{_fmt(fund1)}

{ticker2}:
{_fmt(fund2)}

Cover: valuation comparison, growth profiles, risk factors, and which looks more attractive and why."""

    return ask_llm(prompt, system=ANALYST_SYSTEM)


def generate_signal_analysis(signals: list[dict]) -> str:
    """Generate an AI assessment of detected technical and sentiment signals.

    For each signal, the model explains whether it is meaningful, what may be
    causing it, and whether investors should pay attention.
    """
    if not signals:
        return "No significant signals detected."

    sig_str = ""
    for s in signals:
        sig_str += f"- {s['ticker']}: {s['type']} — {s['description']}\n"

    prompt = f"""{_market_context()}

These stocks show unusual activity. Assess which signals are meaningful and actionable:

{sig_str}

For each signal, explain: Is this signal meaningful? What might be causing it? Should investors pay attention?"""

    return ask_llm(prompt, system=ANALYST_SYSTEM)

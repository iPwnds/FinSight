"""Market data retrieval via yfinance with SQLite caching.

Provides OHLCV price history, fundamental data, sector/index performance,
and top mover detection. All network calls are wrapped in a TTL cache to
keep the tool responsive during a session.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from data.cache import cache_get, cache_set


def get_stock_data(ticker: str, period: str = "3mo") -> pd.DataFrame:
    """Return OHLCV price history for a ticker, using cache when available.

    Args:
        ticker: Stock ticker symbol (e.g. "AAPL").
        period: yfinance period string (e.g. "1mo", "3mo", "1y").

    Returns:
        DataFrame with columns Open, High, Low, Close, Volume indexed by date.
        Returns an empty DataFrame if the ticker is invalid.
    """
    cache_key = f"ohlcv:{ticker}:{period}"
    cached = cache_get(cache_key)
    if cached is not None:
        df = pd.DataFrame(cached)
        df.index = pd.to_datetime(df.index, utc=True)
        return df

    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    if not df.empty:
        cache_df = df.copy()
        cache_df.index = cache_df.index.astype(str)
        cache_set(cache_key, cache_df.to_dict())
    return df


def get_fundamentals(ticker: str) -> dict:
    """Return key fundamental metrics for a ticker, using cache when available.

    Fetches: name, sector, industry, market cap, P/E ratios, EPS, revenue,
    margins, dividend yield, beta, 52-week range, moving averages, analyst
    target price, recommendation, next earnings date, and short interest.
    """
    cache_key = f"fundamentals:{ticker}"
    cached = cache_get(cache_key)
    if cached is not None:
        return cached

    stock = yf.Ticker(ticker)
    info = stock.info
    fundamentals = {
        "name": info.get("shortName", ticker),
        "sector": info.get("sector", "N/A"),
        "industry": info.get("industry", "N/A"),
        "market_cap": info.get("marketCap", 0),
        "pe_ratio": info.get("trailingPE", None),
        "forward_pe": info.get("forwardPE", None),
        "eps": info.get("trailingEps", None),
        "revenue": info.get("totalRevenue", None),
        "profit_margin": info.get("profitMargins", None),
        "dividend_yield": info.get("dividendYield", None),
        "beta": info.get("beta", None),
        "52w_high": info.get("fiftyTwoWeekHigh", None),
        "52w_low": info.get("fiftyTwoWeekLow", None),
        "50d_avg": info.get("fiftyDayAverage", None),
        "200d_avg": info.get("twoHundredDayAverage", None),
        "avg_volume": info.get("averageVolume", None),
        "currency": info.get("currency", "USD"),
        "exchange": info.get("exchange", "N/A"),
        "description": info.get("longBusinessSummary", ""),
        "target_price": info.get("targetMeanPrice", None),
        "recommendation": info.get("recommendationKey", None),
        # Short interest
        "short_pct_float": info.get("shortPercentOfFloat", None),
        "short_ratio": info.get("shortRatio", None),
        "earnings_date": None,
    }

    try:
        cal = stock.calendar
        if cal is not None and not (isinstance(cal, pd.DataFrame) and cal.empty):
            if isinstance(cal, dict) and "Earnings Date" in cal:
                dates = cal["Earnings Date"]
                if dates:
                    fundamentals["earnings_date"] = str(dates[0]) if isinstance(dates, list) else str(dates)
    except Exception:
        pass

    cache_set(cache_key, fundamentals)
    return fundamentals


def calculate_rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate the Relative Strength Index (RSI) over `period` days.

    Uses Wilder's smoothing (simple rolling mean) on average gains and losses.
    Values ≥ 70 are conventionally considered overbought; ≤ 30 oversold.
    """
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def calculate_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple:
    """Calculate MACD line, signal line, and histogram.

    Args:
        df: Price DataFrame with a 'Close' column.
        fast: Fast EMA period (default 12).
        slow: Slow EMA period (default 26).
        signal: Signal line EMA period (default 9).

    Returns:
        Tuple of (macd_line, signal_line, histogram) as pandas Series.
    """
    ema_fast = df["Close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def calculate_volume_zscore(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Return the z-score of daily volume relative to a rolling 20-day mean.

    A z-score above +2 indicates unusually high volume; below -2 unusually low.
    """
    vol_mean = df["Volume"].rolling(window=window).mean()
    vol_std = df["Volume"].rolling(window=window).std()
    return (df["Volume"] - vol_mean) / vol_std


def get_index_data() -> dict:
    """Fetch current price and daily change for major US market indices.

    Indices: S&P 500, Dow Jones, NASDAQ Composite, Russell 2000, VIX.
    Returns a dict keyed by ticker symbol.
    """
    from config import DEFAULT_INDICES, INDEX_NAMES

    results = {}
    for idx in DEFAULT_INDICES:
        try:
            stock = yf.Ticker(idx)
            hist = stock.history(period="2d")
            if len(hist) >= 2:
                current = hist["Close"].iloc[-1]
                prev = hist["Close"].iloc[-2]
                change = current - prev
                change_pct = (change / prev) * 100
                results[idx] = {
                    "name": INDEX_NAMES.get(idx, idx),
                    "price": current,
                    "change": change,
                    "change_pct": change_pct,
                }
            elif len(hist) == 1:
                results[idx] = {
                    "name": INDEX_NAMES.get(idx, idx),
                    "price": hist["Close"].iloc[-1],
                    "change": 0,
                    "change_pct": 0,
                }
        except Exception:
            continue
    return results


def get_sector_performance() -> dict:
    """Fetch today's performance for each GICS sector via its representative ETF.

    Uses SPDR Select Sector ETFs (XLK, XLF, XLV, etc.).
    Returns a dict keyed by human-readable sector name.
    """
    from config import SECTOR_ETFS

    results = {}
    for etf, name in SECTOR_ETFS.items():
        try:
            stock = yf.Ticker(etf)
            hist = stock.history(period="5d")
            if len(hist) >= 2:
                current = hist["Close"].iloc[-1]
                prev = hist["Close"].iloc[-2]
                change_pct = ((current - prev) / prev) * 100
                results[name] = {"etf": etf, "change_pct": change_pct, "price": current}
        except Exception:
            continue
    return results


def get_top_movers(n: int = 5) -> dict:
    """Return the top-n daily gainers and losers from a representative large-cap set.

    Results are cached for the session to avoid redundant calls. The stock
    universe covers ~35 large-cap names across major sectors.
    """
    cache_key = "top_movers"
    cached = cache_get(cache_key)
    if cached is not None:
        return cached

    tickers = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "BRK-B",
        "JPM", "JNJ", "V", "UNH", "HD", "PG", "MA", "XOM", "BAC", "DIS",
        "NFLX", "CRM", "AMD", "INTC", "PFE", "KO", "PEP", "MRK", "ABBV",
        "CVX", "WMT", "COST", "LLY", "AVGO", "ORCL", "ADBE", "CSCO",
    ]

    movers = []
    for t in tickers:
        try:
            stock = yf.Ticker(t)
            hist = stock.history(period="2d")
            if len(hist) >= 2:
                current = hist["Close"].iloc[-1]
                prev = hist["Close"].iloc[-2]
                change_pct = ((current - prev) / prev) * 100
                movers.append({"ticker": t, "price": current, "change_pct": change_pct})
        except Exception:
            continue

    movers.sort(key=lambda x: x["change_pct"], reverse=True)
    result = {"gainers": movers[:n], "losers": movers[-n:][::-1]}
    cache_set(cache_key, result)
    return result

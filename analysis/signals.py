"""Technical and sentiment signal detection for individual stocks.

Six detectors run on each ticker: volume anomaly (z-score), price breakout
(20-day high/low), RSI extreme, MACD crossover, moving average alignment
(golden/death cross), short interest (squeeze potential), and earnings
proximity. Results feed into the watchlist scanner and the AI signal report.
"""

import numpy as np
import pandas as pd
from datetime import date, datetime
from data.market import (
    get_stock_data, get_fundamentals,
    calculate_rsi, calculate_volume_zscore, calculate_macd,
)


def detect_volume_anomaly(ticker: str, threshold: float = 2.0) -> dict | None:
    """Detect abnormal trading volume using z-score against a 20-day rolling mean.

    Returns a signal dict if the latest day's volume deviates by more than
    `threshold` standard deviations from its 20-day average, else None.
    """
    df = get_stock_data(ticker, period="3mo")
    if df.empty or len(df) < 21:
        return None

    zscore = calculate_volume_zscore(df)
    latest_z = zscore.iloc[-1]

    if abs(latest_z) >= threshold:
        direction = "above" if latest_z > 0 else "below"
        return {
            "ticker": ticker,
            "type": "volume_anomaly",
            "description": f"Volume is {abs(latest_z):.1f}σ {direction} average ({df['Volume'].iloc[-1]:,.0f} vs avg {df['Volume'].mean():,.0f})",
            "severity": "high" if abs(latest_z) >= 3.0 else "medium",
            "zscore": round(float(latest_z), 2),
        }
    return None


def detect_price_breakout(ticker: str) -> dict | None:
    """Detect 20-day high/low breakouts and large single-day price gaps.

    Returns a signal dict if the stock breaks above/below its 20-day range
    or moves more than 3% in a single session, else None.
    """
    df = get_stock_data(ticker, period="3mo")
    if df.empty or len(df) < 21:
        return None

    current = df["Close"].iloc[-1]
    prev = df["Close"].iloc[-2]
    high_20d = df["Close"].iloc[-21:-1].max()
    low_20d = df["Close"].iloc[-21:-1].min()
    daily_change_pct = ((current - prev) / prev) * 100

    if current > high_20d:
        return {
            "ticker": ticker,
            "type": "breakout_high",
            "description": f"Breaking above 20-day high of ${high_20d:.2f} (now ${current:.2f}, +{daily_change_pct:.1f}% today)",
            "severity": "high" if daily_change_pct > 3 else "medium",
        }
    elif current < low_20d:
        return {
            "ticker": ticker,
            "type": "breakout_low",
            "description": f"Breaking below 20-day low of ${low_20d:.2f} (now ${current:.2f}, {daily_change_pct:.1f}% today)",
            "severity": "high" if daily_change_pct < -3 else "medium",
        }

    if abs(daily_change_pct) > 3:
        direction = "up" if daily_change_pct > 0 else "down"
        return {
            "ticker": ticker,
            "type": f"gap_{direction}",
            "description": f"Gap {direction}: {daily_change_pct:+.1f}% (${prev:.2f} → ${current:.2f})",
            "severity": "high" if abs(daily_change_pct) > 5 else "medium",
        }

    return None


def detect_rsi_extreme(ticker: str) -> dict | None:
    """Detect overbought (RSI ≥ 70) or oversold (RSI ≤ 30) conditions.

    Uses a 14-period RSI on daily closing prices. Returns None if insufficient
    data or RSI is within the neutral zone (30–70).
    """
    df = get_stock_data(ticker, period="3mo")
    if df.empty or len(df) < 15:
        return None

    rsi = calculate_rsi(df)
    current_rsi = rsi.iloc[-1]

    if np.isnan(current_rsi):
        return None

    if current_rsi >= 70:
        return {
            "ticker": ticker,
            "type": "rsi_overbought",
            "description": f"RSI at {current_rsi:.1f} — overbought territory (>70)",
            "severity": "medium",
        }
    elif current_rsi <= 30:
        return {
            "ticker": ticker,
            "type": "rsi_oversold",
            "description": f"RSI at {current_rsi:.1f} — oversold territory (<30)",
            "severity": "medium",
        }
    return None


def detect_macd_crossover(ticker: str) -> dict | None:
    """Detect a MACD line crossover of the signal line within the last 3 sessions.

    A bullish crossover (histogram flips from negative to positive) is flagged
    as a momentum buy signal; a bearish crossover as a sell signal. Requires
    at least 35 trading days of data for a reliable EMA calculation.
    """
    df = get_stock_data(ticker, period="3mo")
    if df.empty or len(df) < 35:
        return None

    _, _, histogram = calculate_macd(df)

    # Look for a sign change in the histogram over the last 3 bars
    for i in range(-3, 0):
        prev_h = histogram.iloc[i - 1]
        curr_h = histogram.iloc[i]
        if np.isnan(prev_h) or np.isnan(curr_h):
            continue
        if prev_h < 0 and curr_h > 0:
            macd_val = histogram.iloc[-1]
            return {
                "ticker": ticker,
                "type": "macd_bullish",
                "description": f"MACD bullish crossover — histogram turned positive ({macd_val:+.3f}). Momentum shifting upward.",
                "severity": "medium",
            }
        if prev_h > 0 and curr_h < 0:
            macd_val = histogram.iloc[-1]
            return {
                "ticker": ticker,
                "type": "macd_bearish",
                "description": f"MACD bearish crossover — histogram turned negative ({macd_val:+.3f}). Momentum shifting downward.",
                "severity": "medium",
            }
    return None


def detect_ma_alignment(ticker: str) -> dict | None:
    """Detect moving average alignment (golden cross / death cross territory).

    Uses yfinance's pre-calculated 50-day and 200-day simple moving averages
    from the fundamentals data and compares them to the current price.

    - Golden cross: price > 50d MA > 200d MA (strong bullish alignment)
    - Death cross: price < 50d MA < 200d MA (strong bearish alignment)
    - Near-cross: 50d MA within 1.5% of 200d MA (potential crossover imminent)
    """
    fund = get_fundamentals(ticker)
    df = get_stock_data(ticker, period="3mo")
    if df.empty:
        return None

    ma50 = fund.get("50d_avg")
    ma200 = fund.get("200d_avg")
    if not ma50 or not ma200:
        return None

    current = df["Close"].iloc[-1]
    gap_pct = (ma50 - ma200) / ma200 * 100  # positive = 50d above 200d

    # Imminent crossover — 50d and 200d within 1.5% of each other
    if abs(gap_pct) < 1.5:
        direction = "golden cross" if gap_pct > 0 else "death cross"
        return {
            "ticker": ticker,
            "type": "ma_crossover_imminent",
            "description": f"50d MA (${ma50:.2f}) and 200d MA (${ma200:.2f}) within {abs(gap_pct):.1f}% — {direction} imminent.",
            "severity": "high",
        }

    if current > ma50 > ma200:
        return {
            "ticker": ticker,
            "type": "golden_cross_alignment",
            "description": f"Golden cross alignment: price (${current:.2f}) > 50d MA (${ma50:.2f}) > 200d MA (${ma200:.2f}). Strong uptrend.",
            "severity": "medium",
        }

    if current < ma50 < ma200:
        return {
            "ticker": ticker,
            "type": "death_cross_alignment",
            "description": f"Death cross alignment: price (${current:.2f}) < 50d MA (${ma50:.2f}) < 200d MA (${ma200:.2f}). Strong downtrend.",
            "severity": "medium",
        }

    return None


def detect_high_short_interest(ticker: str) -> dict | None:
    """Detect elevated short interest that may signal squeeze potential or bearish consensus.

    Flags when short float exceeds 10%. If days-to-cover (short ratio) also
    exceeds 5, the squeeze risk is elevated and severity is raised to high.
    """
    fund = get_fundamentals(ticker)
    short_pct = fund.get("short_pct_float")
    short_ratio = fund.get("short_ratio")

    if short_pct is None or short_pct < 0.10:
        return None

    squeeze = short_ratio is not None and short_ratio >= 5
    days_str = f", {short_ratio:.1f} days to cover" if short_ratio else ""
    squeeze_str = " — short squeeze potential" if squeeze else ""

    return {
        "ticker": ticker,
        "type": "high_short_interest",
        "description": f"{short_pct * 100:.1f}% of float shorted{days_str}{squeeze_str}.",
        "severity": "high" if squeeze else "medium",
    }


def detect_earnings_soon(ticker: str, warning_days: int = 14) -> dict | None:
    """Flag when a watchlist stock has earnings within the next `warning_days` days.

    Uses the earnings date from the fundamentals calendar. Returns a high-severity
    signal within 3 days and medium severity up to 14 days out.
    """
    fund = get_fundamentals(ticker)
    earnings_date_str = fund.get("earnings_date")
    if not earnings_date_str:
        return None

    try:
        ed = datetime.strptime(str(earnings_date_str)[:10], "%Y-%m-%d").date()
        days_until = (ed - date.today()).days
        if 0 <= days_until <= warning_days:
            day_label = f"{days_until} day{'s' if days_until != 1 else ''}"
            return {
                "ticker": ticker,
                "type": "earnings_soon",
                "description": f"Earnings in {day_label} on {ed.strftime('%b %d')} — expect elevated volatility.",
                "severity": "high" if days_until <= 3 else "medium",
            }
    except (ValueError, TypeError):
        pass

    return None


def detect_sentiment_divergence(ticker: str, sentiment_score: float) -> dict | None:
    """Detect when price trend and news sentiment point in opposite directions.

    A divergence is flagged when the 5-day return exceeds ±2% while the
    sentiment score contradicts the price direction (score < -0.3 for a rising
    stock, or score > +0.3 for a falling stock).
    """
    df = get_stock_data(ticker, period="1mo")
    if df.empty or len(df) < 5:
        return None

    recent_return = (df["Close"].iloc[-1] / df["Close"].iloc[-5] - 1) * 100

    if recent_return > 2 and sentiment_score < -0.3:
        return {
            "ticker": ticker,
            "type": "sentiment_divergence",
            "description": f"Price up {recent_return:+.1f}% (5d) but news sentiment is negative ({sentiment_score:.2f}). Potential warning.",
            "severity": "high",
        }
    elif recent_return < -2 and sentiment_score > 0.3:
        return {
            "ticker": ticker,
            "type": "sentiment_divergence",
            "description": f"Price down {recent_return:+.1f}% (5d) but news sentiment is positive ({sentiment_score:.2f}). Potential opportunity.",
            "severity": "medium",
        }
    return None


def scan_ticker(ticker: str, sentiment_score: float = 0.0) -> list[dict]:
    """Run all signal detectors on a single ticker and return any triggered signals.

    Detectors: volume anomaly, price breakout, RSI extreme, MACD crossover,
    MA alignment (golden/death cross), short interest, earnings proximity,
    and sentiment divergence.

    Args:
        ticker: Stock ticker symbol.
        sentiment_score: Aggregated sentiment score from aggregate_sentiment
                         (used for divergence detection).

    Returns:
        List of signal dicts; empty if no signals are triggered.
    """
    signals = []
    detectors = [
        detect_volume_anomaly,
        detect_price_breakout,
        detect_rsi_extreme,
        detect_macd_crossover,
        detect_ma_alignment,
        detect_high_short_interest,
        detect_earnings_soon,
    ]
    for detector in detectors:
        try:
            result = detector(ticker)
            if result:
                signals.append(result)
        except Exception:
            continue

    div = detect_sentiment_divergence(ticker, sentiment_score)
    if div:
        signals.append(div)

    return signals

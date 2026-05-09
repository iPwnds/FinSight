"""ASCII sparkline charts and number formatting helpers for the terminal UI."""

import pandas as pd

SPARK_CHARS = "▁▂▃▄▅▆▇█"


def sparkline(values: list[float], width: int = 20) -> str:
    """Convert a list of float values into a unicode block-character sparkline.

    Samples the input to `width` points and maps each value to one of eight
    block characters (▁ through █) based on its position in the value range.
    Returns an empty string if fewer than 2 values are provided.
    """
    if not values or len(values) < 2:
        return ""

    if len(values) > width:
        step = len(values) / width
        values = [values[int(i * step)] for i in range(width)]

    mn, mx = min(values), max(values)
    if mn == mx:
        return SPARK_CHARS[4] * len(values)

    result = ""
    for v in values:
        idx = int((v - mn) / (mx - mn) * (len(SPARK_CHARS) - 1))
        result += SPARK_CHARS[idx]
    return result


def price_chart(df: pd.DataFrame, width: int = 40) -> str:
    """Return a sparkline of closing prices from a price history DataFrame."""
    if df.empty:
        return "No data"
    closes = df["Close"].tolist()
    return sparkline(closes, width)


def format_large_number(n) -> str:
    """Format a large number with T/B/M/K suffix (e.g. 1500000000 → '$1.50B')."""
    if n is None or n == "N/A":
        return "N/A"
    try:
        n = float(n)
    except (ValueError, TypeError):
        return str(n)

    if abs(n) >= 1e12:
        return f"${n/1e12:.2f}T"
    elif abs(n) >= 1e9:
        return f"${n/1e9:.2f}B"
    elif abs(n) >= 1e6:
        return f"${n/1e6:.2f}M"
    elif abs(n) >= 1e3:
        return f"${n/1e3:.1f}K"
    else:
        return f"${n:.2f}"


def format_pct(v) -> str:
    """Format a decimal ratio as a percentage string (e.g. 0.153 → '15.3%')."""
    if v is None or v == "N/A":
        return "N/A"
    try:
        v = float(v)
    except (ValueError, TypeError):
        return str(v)
    return f"{v*100:.1f}%" if abs(v) < 1 else f"{v:.1f}%"

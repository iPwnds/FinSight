"""Persistent watchlist stored as a JSON file.

The watchlist is a simple list of uppercase ticker symbols saved to
watchlist.json at the project root. All mutations are immediately persisted.
"""

import json
from config import WATCHLIST_FILE


def load_watchlist() -> list[str]:
    """Return the current watchlist as a list of ticker symbols."""
    if not WATCHLIST_FILE.exists():
        return []
    with open(WATCHLIST_FILE) as f:
        data = json.load(f)
    return data.get("tickers", [])


def save_watchlist(tickers: list[str]) -> None:
    """Persist `tickers` to the watchlist JSON file."""
    with open(WATCHLIST_FILE, "w") as f:
        json.dump({"tickers": tickers}, f, indent=2)


def add_to_watchlist(ticker: str) -> bool:
    """Add `ticker` to the watchlist. Returns False if it was already present."""
    tickers = load_watchlist()
    ticker = ticker.upper()
    if ticker in tickers:
        return False
    tickers.append(ticker)
    save_watchlist(tickers)
    return True


def remove_from_watchlist(ticker: str) -> bool:
    """Remove `ticker` from the watchlist. Returns False if it was not present."""
    tickers = load_watchlist()
    ticker = ticker.upper()
    if ticker not in tickers:
        return False
    tickers.remove(ticker)
    save_watchlist(tickers)
    return True

"""SQLite-backed TTL cache for market data and news responses.

All external API calls (yfinance, NewsAPI) are routed through this cache.
The default TTL is 1 hour, configurable via CACHE_DURATION_HOURS in .env.
Use enable_bypass() or the --no-cache CLI flag to force fresh fetches.
"""

import sqlite3
import json
import time
from config import CACHE_DB, CACHE_DURATION_HOURS

_bypass = False


def enable_bypass() -> None:
    """Disable the cache for the current process — all reads return None."""
    global _bypass
    _bypass = True


def _get_conn() -> sqlite3.Connection:
    """Open (and if needed create) the cache database and return a connection."""
    conn = sqlite3.connect(str(CACHE_DB))
    conn.execute(
        """CREATE TABLE IF NOT EXISTS cache (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            timestamp REAL NOT NULL
        )"""
    )
    return conn


def cache_get(key: str) -> dict | list | None:
    """Return the cached value for `key`, or None if missing or expired."""
    if _bypass:
        return None
    conn = _get_conn()
    row = conn.execute("SELECT value, timestamp FROM cache WHERE key = ?", (key,)).fetchone()
    conn.close()
    if row is None:
        return None
    value, ts = row
    if time.time() - ts > CACHE_DURATION_HOURS * 3600:
        cache_delete(key)
        return None
    return json.loads(value)


def cache_set(key: str, value: dict | list) -> None:
    """Store `value` under `key` with the current timestamp."""
    conn = _get_conn()
    conn.execute(
        "INSERT OR REPLACE INTO cache (key, value, timestamp) VALUES (?, ?, ?)",
        (key, json.dumps(value, default=str), time.time()),
    )
    conn.commit()
    conn.close()


def cache_delete(key: str) -> None:
    """Remove a single entry from the cache."""
    conn = _get_conn()
    conn.execute("DELETE FROM cache WHERE key = ?", (key,))
    conn.commit()
    conn.close()


def cache_clear() -> None:
    """Remove all entries from the cache."""
    conn = _get_conn()
    conn.execute("DELETE FROM cache")
    conn.commit()
    conn.close()

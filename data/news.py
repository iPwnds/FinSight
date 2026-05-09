"""News fetching with automatic fallback between NewsAPI and yfinance.

NewsAPI is used when NEWSAPI_KEY is configured (broader coverage, up to 100
free requests/day). When the key is absent or the request fails, yfinance's
built-in Yahoo Finance news feed is used as a free, always-available fallback.
"""

import requests
import yfinance as yf
from datetime import datetime, timedelta
from data.cache import cache_get, cache_set
from config import NEWSAPI_KEY


def fetch_yfinance_news(ticker: str, max_articles: int = 10) -> list[dict]:
    """Get news from yfinance — free, no API key required."""
    cache_key = f"yf_news:{ticker}"
    cached = cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        stock = yf.Ticker(ticker)
        raw = stock.news
        if not raw:
            return []

        articles = []
        for item in raw[:max_articles]:
            # yfinance ≥0.2.37 nests data under a "content" key
            content = item.get("content") or item
            title = content.get("title") or ""
            summary = content.get("summary") or content.get("description") or ""
            provider = content.get("provider") or {}
            source = (
                provider.get("displayName")
                or item.get("publisher")
                or "Yahoo Finance"
            )
            canonical = content.get("canonicalUrl") or {}
            url = canonical.get("url") or item.get("link") or ""
            pub = content.get("pubDate") or item.get("providerPublishTime") or ""

            if title:
                articles.append({
                    "title": title,
                    "source": source,
                    "url": url,
                    "published": str(pub),
                    "snippet": summary[:300],
                })

        cache_set(cache_key, articles)
        return articles
    except Exception:
        return []


def fetch_news(query: str, days: int = 7, max_articles: int = 10) -> list[dict]:
    """Fetch news via NewsAPI (requires NEWSAPI_KEY)."""
    cache_key = f"news:{query}:{days}"
    cached = cache_get(cache_key)
    if cached is not None:
        return cached

    if not NEWSAPI_KEY:
        return []

    from_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "from": from_date,
        "sortBy": "relevancy",
        "language": "en",
        "pageSize": max_articles,
        "apiKey": NEWSAPI_KEY,
    }

    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException:
        return []

    if data.get("status") != "ok":
        return []

    articles = []
    for art in data.get("articles", []):
        articles.append({
            "title": art.get("title", ""),
            "source": art.get("source", {}).get("name", "Unknown"),
            "url": art.get("url", ""),
            "published": art.get("publishedAt", ""),
            "snippet": art.get("description", "") or "",
        })

    cache_set(cache_key, articles)
    return articles


def fetch_stock_news(ticker: str, company_name: str = "", days: int = 7) -> list[dict]:
    """Fetch news for a stock ticker. Uses NewsAPI if configured, yfinance otherwise."""
    if NEWSAPI_KEY:
        query = f'"{company_name}" OR {ticker} stock' if company_name else f"{ticker} stock"
        result = fetch_news(query, days=days)
        if result:
            return result

    # Free fallback: yfinance built-in news feed
    return fetch_yfinance_news(ticker)

"""Central configuration — reads from .env via python-dotenv."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent

# News API (optional — falls back to yfinance headlines without it)
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "")

# Your fine-tuned models (both hosted on HuggingFace, run locally)
# v1 (current): trained on original datasets
# Final (improved): run notebooks/FinSentiment_Classifier_Full.ipynb and
#                   notebooks/FinAnalyst_Generative_Full.ipynb on Colab, then
#                   uncomment the Final upgrade lines below.
LLM_MODEL       = os.getenv("HF_LLM_MODEL",      "iPwnds/finanalyst-qwen1.5b")
SENTIMENT_MODEL = os.getenv("HF_SENTIMENT_MODEL", "iPwnds/finsentiment-distilbert")
# Final upgrade (uncomment after running Full notebooks and publishing):
# LLM_MODEL       = os.getenv("HF_LLM_MODEL",      "iPwnds/finanalyst-qwen1.5b-final")
# SENTIMENT_MODEL = os.getenv("HF_SENTIMENT_MODEL", "iPwnds/finsentiment-distilbert-final")

# Local cache directory for HuggingFace model weights
HF_CACHE_DIR = os.getenv("HF_CACHE_DIR", str(Path.home() / ".cache" / "huggingface"))

# Cache
CACHE_DB             = BASE_DIR / "cache.db"
CACHE_DURATION_HOURS = int(os.getenv("CACHE_DURATION_HOURS", "1"))

# Watchlist
WATCHLIST_FILE = BASE_DIR / "watchlist.json"

# Default tickers for market overview
DEFAULT_INDICES = ["^GSPC", "^DJI", "^IXIC", "^RUT", "^VIX"]
INDEX_NAMES = {
    "^GSPC": "S&P 500",
    "^DJI":  "Dow Jones",
    "^IXIC": "NASDAQ",
    "^RUT":  "Russell 2000",
    "^VIX":  "VIX",
}

SECTOR_ETFS = {
    "XLK":  "Technology",
    "XLF":  "Financials",
    "XLV":  "Healthcare",
    "XLE":  "Energy",
    "XLY":  "Consumer Disc.",
    "XLP":  "Consumer Staples",
    "XLI":  "Industrials",
    "XLU":  "Utilities",
    "XLB":  "Materials",
    "XLRE": "Real Estate",
    "XLC":  "Communication",
}

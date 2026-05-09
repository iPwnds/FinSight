# FinSight

A Bloomberg Terminal-inspired CLI tool built around two **custom-trained AI models**. Give it a ticker and get institutional-quality equity research in your terminal: live market data, technical signals, AI-classified news sentiment, and AI-generated analyst reports — all running locally with no API keys.

Built as an Advanced AI course project at UCLL.

---

## Custom AI Models

The core of this project is two financial AI models trained from scratch and published on HuggingFace:

| Model | Architecture | Task | Key Metric |
|-------|-------------|------|------------|
| [`iPwnds/finsentiment-distilbert`](https://huggingface.co/iPwnds/finsentiment-distilbert) | DistilBERT 66M + classification head | 3-class financial sentiment | **F1 0.9737** |
| [`iPwnds/finanalyst-qwen1.5b`](https://huggingface.co/iPwnds/finanalyst-qwen1.5b) | Qwen2.5-1.5B + QLoRA (r=16, 0.14% trainable) | Stock analysis · market overview · Q&A | Eval loss 1.4721 |

Both models run **fully locally** — no API keys, no external calls. On Apple Silicon they use MPS acceleration; on CUDA machines they use the GPU automatically.

Training notebooks: [`notebooks/FinSentiment_Classifier.ipynb`](notebooks/FinSentiment_Classifier.ipynb) · [`notebooks/FinAnalyst_Generative.ipynb`](notebooks/FinAnalyst_Generative.ipynb)

---

## Features

| Command | What it does |
|---------|-------------|
| `models` | Model cards for both AI models + live inference demo |
| `ask "question"` | Ask anything in plain English — AI fetches live data and answers like an analyst |
| `overview` | Live indices, sector heatmap, top movers, AI market commentary |
| `analyze TICKER` | Full deep-dive: price chart, fundamentals, RSI, AI-classified news sentiment, AI analyst report |
| `sentiment TICKER` | Per-headline sentiment breakdown using the fine-tuned classifier |
| `scan` | Automated signal scan across your watchlist (8 detectors) |
| `compare TICKER1 TICKER2` | Side-by-side peer comparison with AI narrative |
| `digest` | Morning briefing for your entire watchlist |
| `evaluate` | Benchmark the sentiment classifier against Financial PhraseBank |
| `tui` | Full-screen Textual TUI — keyboard-navigable Bloomberg-style interface |
| `interactive` | Bloomberg-style REPL with autocomplete and session history |

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/iPwnds/bloomberg-terminal.git
cd bloomberg-terminal
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
```

The only required setting is `HF_CACHE_DIR` — where the model weights (~3 GB total) are stored. Everything else has sensible defaults.

### 3. Run

```bash
# See the custom AI models in action
python main.py models

# Full-screen TUI (recommended for regular use)
python main.py tui

# Interactive REPL with autocomplete
python main.py interactive

# Or run individual commands directly
python main.py overview
python main.py analyze AAPL
python main.py ask Is NVDA overbought right now?
```

> **First run:** the generative model (~3 GB) downloads on first use and is cached locally. The sentiment classifier (~268 MB) downloads separately on first sentiment command. Subsequent runs load from cache in seconds.

---

## Configuration

```env
# Local cache directory for model weights (~3 GB total)
HF_CACHE_DIR=/path/to/cache    # default: ~/.cache/huggingface

# Optional: NewsAPI key for broader news coverage (falls back to yfinance without it)
NEWSAPI_KEY=                   # https://newsapi.org — free tier (100 req/day) is enough

# Cache TTL for market data
CACHE_DURATION_HOURS=1
```

No LLM API keys needed. Both models run locally via the `transformers` and `peft` libraries.

---

## Usage Examples

```bash
# Show model cards + live inference demo
python main.py models

# Ask anything in plain English
python main.py ask Is NVDA overbought right now?
python main.py ask Compare AAPL and MSFT valuation
python main.py ask What sectors are leading today?

# Market overview with AI commentary
python main.py overview

# Deep-dive on a stock
python main.py analyze NVDA

# News sentiment breakdown
python main.py sentiment TSLA

# Compare two stocks
python main.py compare AAPL MSFT

# Manage your watchlist
python main.py watchlist add TSLA
python main.py watchlist add AMD
python main.py watchlist show

# Scan watchlist for signals (8 detectors)
python main.py scan

# Morning briefing for all watchlist stocks
python main.py digest

# Benchmark the sentiment classifier vs. Financial PhraseBank
python main.py evaluate --samples 100 --strategy classifier
python main.py evaluate --samples 100 --strategy all   # compare vs. zero-shot and few-shot LLM

# Cache management
python main.py --no-cache analyze AAPL   # bypass 1-hour cache
python main.py cache clear
python main.py cache stats
```

---

## Architecture

```
bloomberg-terminal/
├── main.py                   # Entry point + interactive REPL
├── config.py                 # Configuration (model IDs, cache paths)
├── training_data.jsonl       # 156 instruction pairs used to train finanalyst-qwen1.5b
├── notebooks/
│   ├── FinSentiment_Classifier.ipynb        # v1: DistilBERT fine-tuning on Financial PhraseBank
│   ├── FinAnalyst_Generative.ipynb          # v1: Qwen2.5-1.5B QLoRA fine-tuning
│   ├── FinSentiment_Classifier_Full.ipynb   # Final: FinBERT + multi-source + calibration
│   └── FinAnalyst_Generative_Full.ipynb     # Final: Qwen2.5-3B + expanded LoRA + ORPO
├── scripts/
│   └── generate_training_data.py       # Generates training_data.jsonl from live market data
├── cli/
│   └── commands.py           # Click CLI command definitions
├── data/
│   ├── market.py             # yfinance: OHLCV, fundamentals, indices, sectors
│   ├── news.py               # News fetching (NewsAPI + yfinance fallback)
│   ├── cache.py              # SQLite TTL cache layer
│   └── watchlist.py          # Watchlist persistence (JSON)
├── analysis/
│   ├── llm.py                # Loads iPwnds/finanalyst-qwen1.5b via AutoPeftModelForCausalLM
│   ├── sentiment.py          # Loads iPwnds/finsentiment-distilbert for headline classification
│   ├── signals.py            # Technical signal detection
│   └── reports.py            # Prompt assembly + LLM calls for analyst reports
├── ui/
│   ├── terminal.py           # Rich terminal UI components (CLI output)
│   ├── tui.py                # Textual full-screen TUI (`python main.py tui`)
│   └── charts.py             # ASCII sparkline price charts
└── evaluation/
    └── sentiment_eval.py     # Financial PhraseBank benchmark (classifier + LLM strategies)
```

### Data flow

```
yfinance ──┐
           ├─► data layer ─► analysis layer ─► finanalyst-qwen1.5b ─► Rich UI
NewsAPI ───┘       │               │
                   └─► cache    finsentiment-distilbert (per-headline sentiment)
```

---

## How It Works

### Custom Model 1 — Financial Sentiment Classifier

[`iPwnds/finsentiment-distilbert`](https://huggingface.co/iPwnds/finsentiment-distilbert) is a DistilBERT model fine-tuned on the **Financial PhraseBank AllAgree** subset (2,264 expert-labeled sentences). It classifies each news headline as positive, neutral, or negative in ~1 ms. Scores are confidence-weighted and aggregated into a per-ticker sentiment signal that feeds into the analyst reports.

**F1 0.9737** on the held-out test set — outperforming zero-shot LLM prompting by ~30% and FinBERT by ~11%.

### Custom Model 2 — Financial Analyst LLM

[`iPwnds/finanalyst-qwen1.5b`](https://huggingface.co/iPwnds/finanalyst-qwen1.5b) is `Qwen2.5-1.5B-Instruct` fine-tuned with **QLoRA** (4-bit NF4, LoRA r=16 on q_proj/v_proj) on 156 instruction pairs generated from live market data. Only 0.14% of parameters were trained. The LoRA adapter is loaded via `AutoPeftModelForCausalLM` without merging, keeping peak RAM low on Apple Silicon.

Training data was generated by `scripts/generate_training_data.py`, which fetches live fundamentals and news for 53 large-cap tickers across all major sectors, constructs structured prompts, and uses the base model to generate reference analyst responses.

### Signal Detection

The scanner runs eight independent detectors on each watchlist stock:

| Signal | Method |
|--------|--------|
| Volume anomaly | Z-score vs. 20-day rolling average (threshold: ±2σ) |
| Price breakout | 20-day high/low breach or >3% single-day move |
| RSI extreme | RSI(14) ≥ 70 (overbought) or ≤ 30 (oversold) |
| MACD crossover | Histogram sign change within 3 sessions (12/26/9 EMA) |
| MA alignment | Golden cross / death cross, or imminent crossover (<1.5% gap) |
| Short interest | Float shorted > 10%; squeeze flag when days-to-cover > 5 |
| Earnings proximity | Earnings within 14 days (high severity within 3 days) |
| Sentiment divergence | Price trend contradicts news sentiment direction |

### Caching

All market data and news responses are cached in a local SQLite database with a configurable TTL (default: 1 hour). Use `--no-cache` to force a refresh.

---

## Evaluation

```bash
python main.py evaluate --samples 100 --strategy all
```

Benchmarks sentiment classification against **Financial PhraseBank** (AllAgree subset) across three strategies:

| Strategy | Model | Weighted F1 |
|----------|-------|-------------|
| `classifier` | iPwnds/finsentiment-distilbert | **0.9737** |
| `few-shot` | iPwnds/finanalyst-qwen1.5b | ~0.78 |
| `zero-shot` | iPwnds/finanalyst-qwen1.5b | ~0.75 |

The fine-tuned classifier substantially outperforms prompting the generative model — demonstrating concretely why task-specific fine-tuning matters.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Sentiment classification | `iPwnds/finsentiment-distilbert` (DistilBERT, fine-tuned) |
| Analyst text generation | `iPwnds/finanalyst-qwen1.5b` (Qwen2.5-1.5B + QLoRA) |
| Model loading | `transformers` + `peft` (`AutoPeftModelForCausalLM`) |
| Market data | `yfinance` (free, no key required) |
| News | NewsAPI + yfinance fallback |
| Terminal UI | `rich` |
| CLI framework | `click` |
| Interactive REPL | `prompt_toolkit` |
| Caching | SQLite (standard library) |
| Evaluation dataset | Financial PhraseBank (Malo et al., 2014) |

---

## Data Sources

- **yfinance** — OHLCV prices, fundamentals (P/E, EPS, margins, beta), analyst targets, sector/index data. Free, no API key.
- **NewsAPI** — Broad financial news search. Free tier: 100 requests/day. Optional — yfinance is used as fallback.
- **Financial PhraseBank** — 2,264 expert-labeled financial sentences (AllAgree subset). Used to train the sentiment classifier and benchmark it.

---

## Limitations

- **Model size:** The generative model requires ~3 GB of disk space and benefits from a GPU for fast inference. CPU inference works but is slower.
- **Training data scale:** The generative model was fine-tuned on 156 examples across 53 tickers — sufficient to learn response style, but broader coverage would improve robustness across unusual tickers and market conditions.
- **Free data latency:** yfinance data can lag by 15–20 minutes during market hours.
- **Not financial advice:** AI-generated reports are for educational and research purposes only. Always cross-reference with primary sources.

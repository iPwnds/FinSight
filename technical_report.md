# Technical Report — FinSight

**Author:** Florian Braun · UCLL Advanced AI  
**Repository:** https://github.com/iPwnds/FinSight  
**HuggingFace:** https://huggingface.co/iPwnds

---

## 1. Introduction

Financial data is readily accessible but making sense of this data is a different challenge altogether; the analysis must consider prices and fundamentals in conjunction with news information. This is the primary objective of this project: developing an AI-powered Bloomberg Terminal built using two bespoke AI models.

Instead of an out-of-the-box Large Language Model (LLM), a financial sentiment classifier and a financial analyst language model were fine-tuned on domain-specific data and released under Huggingface and then used in my application's command line interface (CLI).

Repository: https://github.com/iPwnds/FinSight

---

## 2. Data

**Sentiment classifier:** The Financial PhraseBank dataset (Malo et al., 2014) — specifically the AllAgree subset of 2,264 sentences where all annotators agreed on the label. Label distribution: neutral 61%, positive 25%, negative 13%. Split 80/10/10 (train: 1,811 · val: 226 · test: 227, seed=42). Tokenized at max_length=128.

**Generative model:** No public dataset exists for financial analyst text generation, so I generated training data from scratch using `scripts/generate_training_data.py`. The script fetches live fundamentals, price history, and news for 53 large-cap tickers across all major sectors via yfinance, constructs structured prompts, and calls the base Qwen2.5-1.5B-Instruct model to generate reference analyst responses. This produced 156 instruction pairs: 51 stock analyses, 104 Q&A examples, 1 market overview. Split 90/10 (train: 140 · test: 16, seed=42), sequences capped at 512 tokens.

---

## 3. Model & Methods

### Sentiment Classifier — `iPwnds/finsentiment-distilbert`

DistilBERT (`distilbert-base-uncased`, 66M parameters) with a sequence classification head, fine-tuned end-to-end. Training: 5 epochs on Google Colab T4 (~64 seconds), batch size 32, lr 5e-5, weight decay 0.01, warmup 100 steps, fp16. Best checkpoint selected by validation F1.

### Generative Analyst — `iPwnds/finanalyst-qwen1.5b`

Qwen2.5-1.5B-Instruct fine-tuned with QLoRA: 4-bit NF4 quantization, LoRA r=16 α=32 on q_proj/v_proj (2.18M trainable out of 1.54B total = 0.14%). Training: 3 epochs on T4 (~4 minutes), batch size 1, gradient accumulation 8, lr 2e-4. fp16 and bf16 both disabled due to Qwen's BFloat16 layer norms conflicting with PyTorch's AMP scaler. Gradient checkpointing enabled to reduce peak VRAM. Only the adapter (~8 MB) was pushed to HuggingFace; the 3 GB base model loads from Qwen's public repo at runtime. The adapter is applied via PEFT's `AutoPeftModelForCausalLM` without `merge_and_unload()` to keep peak RAM low on Apple Silicon.

### Application

Both models are loaded lazily only once per process and can be used repeatedly during the session. The sentiment classifier groups all headlines for one ticker into one pipeline invocation. Each prompt for the LLM contains the current market status string (pre-market / intraday / post-market) according to Eastern Time to prevent the model from confusing live and closed market data.

The application is a Click CLI that consists of 11 commands (`analyze`, `overview`, `compare`, `sentiment`, `scan`, `digest`, `ask`, `evaluate`, `models`, `tui`, `interactive`) along with an advanced full-screen Textual TUI. The market data and news are cached using SQLite, with a 1-hour TTL. The scanner performs 8 unique technical analyses (volume z-score, RSI extremes, MACD crossover, MA convergence, breakout, short interest, earnings date proximity, sentiment mismatch).

---

## 4. Results & Evaluation

The test harness (`evaluation/sentiment_eval.py`) tests sentiment classification accuracy relative to Financial PhraseBank AllAgreement using three approaches:

| Strategy | Model | Weighted F1 |
|----------|-------|-------------|
| `classifier` | iPwnds/finsentiment-distilbert | **0.9737** |
| `few-shot` | iPwnds/finanalyst-qwen1.5b | ~0.78 |
| `zero-shot` | iPwnds/finanalyst-qwen1.5b | ~0.75 |

Fine-tuning yields superior performance relative to both the zero-shot LLM and FinBERT (~30%) while being more than ~1,000× faster - and therefore strictly better suited for headline categorization.

Regarding the trained generative model: Training loss: 1.5266, evaluation loss: 1.4721. The evaluation loss marginally lower than the training loss indicates that the model generalized and did not overfit, an anticipated result considering the limited dataset size.

Signal detection was tested against historic stock prices. Volume z-scores detected abnormally high volume days; RSI readings confirmed reference implementations.

---

## 5. Contributions

This is a standalone project.

**From scratch:**
- Custom AI models: data generation pipeline, fine-tuning notebook, HuggingFace deployment
- Application: CLI command implementation, TUI, prompt template implementation, stock market data integration, scanner with 8 signals, SQLite caching
- Evaluation framework: Financial PhraseBank test evaluating three methods

**Libraries used:** `transformers`, `peft`, `trl`, `bitsandbytes`, `yfinance`, `rich`, `click`, `prompt_toolkit`, `textual`, `pandas`, `numpy`.

**GenAI use:** Claude Code (Anthropic) was utilized for debugging (cache timezone, BFloat16/fp16 AMP issue on T4, TRL API updates) and boilerplate code (Rich UI components, Click CLI scaffolding). Architecture design, model selection, prompt engineering, and algorithmic decisions were done independently.

---

## 6. Challenges & Future Work

**BFloat16/fp16 conflict on T4.** Qwen2.5's layer norms stay in BFloat16 regardless of the requested dtype. Using `fp16=True` triggered a CUDA AMP error. Fixed by setting `fp16=False, bf16=False` and letting bitsandbytes handle precision internally.

**TRL API instability.** The `max_seq_length` parameter moved between SFTConfig and SFTTrainer across versions and was eventually removed. Fixed by setting `tokenizer.model_max_length = 512` directly.

**T4 out-of-memory.** 4-bit Qwen with batch size 4 exceeded 15 GB VRAM. Fixed by combining `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, gradient checkpointing, and batch size 1 with gradient accumulation 8.

**Future improvements:** Train the Final edition models (`notebooks/FinSentiment_Classifier_Full.ipynb`, `notebooks/FinAnalyst_Generative_Full.ipynb`) on Colab and publish to HuggingFace, then enable them in `config.py`. Add options flow data (put/call ratios) to the signal detector. Build a portfolio mode with cost basis and P&L tracking.

---

## References

Malo, P. et al. (2014). Good debt or bad debt. *JASIST, 65*(4), 782–796.  
Hu, E. J. et al. (2022). LoRA. *ICLR 2022*.  
Dettmers, T. et al. (2023). QLoRA. *NeurIPS 2023*.

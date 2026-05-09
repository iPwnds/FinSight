"""Financial sentiment analysis using the fine-tuned DistilBERT classifier.

Model: iPwnds/finsentiment-distilbert
Trained on Financial PhraseBank (all-agree subset), fine-tuned from distilbert-base-uncased.
Test F1: 0.9737 — outperforms zero-shot LLM (~0.75) and FinBERT baseline (~0.88).

Falls back to LLM-based classification if the local model fails to load.
"""

from __future__ import annotations

import threading

from config import SENTIMENT_MODEL, HF_CACHE_DIR

_pipe = None
_pipe_lock = threading.Lock()


def _get_pipe():
    """Return the singleton sentiment pipeline, loading it once (thread-safe)."""
    global _pipe
    if _pipe is None:
        with _pipe_lock:
            if _pipe is None:  # double-checked locking
                import os
                import torch
                from transformers import pipeline
                from transformers.utils import logging as hf_logging

                hf_logging.disable_progress_bar()  # tqdm locks fail in worker threads
                os.makedirs(HF_CACHE_DIR, exist_ok=True)

                if torch.backends.mps.is_available():
                    device = "mps"
                elif torch.cuda.is_available():
                    device = "cuda"
                else:
                    device = "cpu"

                _pipe = pipeline(
                    "text-classification",
                    model=SENTIMENT_MODEL,
                    device=device,
                    truncation=True,
                    max_length=128,
                    model_kwargs={"cache_dir": HF_CACHE_DIR},
                    tokenizer_kwargs={"cache_dir": HF_CACHE_DIR},
                )
    return _pipe


def analyze_sentiment(headlines: list[dict]) -> list[dict]:
    """Classify the sentiment of each headline using the fine-tuned classifier.

    Returns a list of dicts with keys: sentiment, confidence, reasoning.
    Same length as input.
    """
    if not headlines:
        return []

    texts = [h.get("title", "") for h in headlines]

    try:
        raw = _get_pipe()(texts)
        return [
            {
                "sentiment":  r["label"].lower(),
                "confidence": round(r["score"], 3),
                "reasoning":  f"Classifier confidence: {r['score']:.0%}",
            }
            for r in raw
        ]
    except Exception:
        return _llm_fallback(headlines)


def _llm_fallback(headlines: list[dict]) -> list[dict]:
    """Fall back to LLM-based sentiment if the classifier is unavailable."""
    try:
        from analysis.llm import ask_llm_json

        SENTIMENT_SYSTEM = (
            "You are a financial sentiment analyst. Classify each headline as "
            "positive, negative, or neutral. Return a JSON array with one object "
            "per headline, each with keys: sentiment, confidence (0-1), reasoning."
        )
        prompt_parts = [
            f"{i+1}. {h.get('title', '')}" for i, h in enumerate(headlines)
        ]
        result = ask_llm_json(
            "Analyze sentiment:\n\n" + "\n".join(prompt_parts),
            system=SENTIMENT_SYSTEM,
        )
        if isinstance(result, list):
            while len(result) < len(headlines):
                result.append({"sentiment": "neutral", "confidence": 0.5, "reasoning": ""})
            return result[: len(headlines)]
    except Exception:
        pass
    return [{"sentiment": "neutral", "confidence": 0.0, "reasoning": "unavailable"} for _ in headlines]


def aggregate_sentiment(sentiments: list[dict]) -> dict:
    """Aggregate per-headline sentiments into a weighted score.

    Score = mean(polarity × confidence) where polarity is +1/0/-1.
    Overall label is positive/negative if |score| > 0.2, else neutral.
    """
    if not sentiments:
        return {"overall": "neutral", "score": 0.0, "positive": 0, "negative": 0, "neutral": 0}

    score_map = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}
    total_score = 0.0
    counts: dict[str, int] = {"positive": 0, "negative": 0, "neutral": 0}

    for s in sentiments:
        label = s.get("sentiment", "neutral")
        confidence = s.get("confidence", 0.5)
        counts[label] = counts.get(label, 0) + 1
        total_score += score_map.get(label, 0.0) * confidence

    avg_score = total_score / len(sentiments)
    overall = "positive" if avg_score > 0.2 else ("negative" if avg_score < -0.2 else "neutral")

    return {
        "overall": overall,
        "score": round(avg_score, 3),
        "positive": counts["positive"],
        "negative": counts["negative"],
        "neutral": counts["neutral"],
        "total": len(sentiments),
    }

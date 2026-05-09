#!/usr/bin/env python3
"""
Sentiment evaluation against Financial PhraseBank dataset.

Strategies:
  zero-shot   — general-purpose LLM, no examples
  few-shot    — general-purpose LLM, 5 labeled examples
  classifier  — iPwnds/finsentiment-distilbert (our fine-tuned model)
  all         — run all three and compare

Usage:
    python main.py evaluate --samples 100 --strategy all
"""

import random
import time
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table
from rich import box

console = Console()

DATA_DIR = Path(__file__).parent / "data"


# ── Dataset loading ───────────────────────────────────────────────────────────

def load_phrasebank() -> list[dict]:
    """Load Financial PhraseBank (AllAgree). Downloads via HuggingFace Hub."""
    data_file = DATA_DIR / "Sentences_AllAgree.txt"

    if not data_file.exists():
        console.print("[yellow]Downloading Financial PhraseBank...[/yellow]")
        DATA_DIR.mkdir(exist_ok=True)
        try:
            import zipfile
            from huggingface_hub import snapshot_download

            repo_path = snapshot_download(
                repo_id="takala/financial_phrasebank",
                repo_type="dataset",
                ignore_patterns=["*.py", "*.md"],
            )
            zip_path = Path(repo_path) / "data" / "FinancialPhraseBank-v1.0.zip"
            with zipfile.ZipFile(zip_path) as z:
                member = next(m for m in z.namelist() if "AllAgree" in m)
                with z.open(member) as src:
                    data_file.write_bytes(src.read())
            console.print(f"[green]Downloaded {data_file.name}[/green]")
        except Exception as e:
            console.print(f"[yellow]Download failed ({e}). Using built-in sample.[/yellow]")
            return _builtin_samples()

    entries = []
    try:
        with open(data_file, encoding="latin-1") as f:
            for line in f:
                line = line.strip()
                if "@" not in line:
                    continue
                text, label = line.rsplit("@", 1)
                label = label.strip().lower()
                if label in ("positive", "negative", "neutral"):
                    entries.append({"text": text.strip(), "label": label})
    except Exception as e:
        console.print(f"[red]Error reading dataset: {e}[/red]")
        return _builtin_samples()

    return entries if entries else _builtin_samples()


def _builtin_samples() -> list[dict]:
    return [
        {"text": "The company's revenue grew by 15% year-over-year, beating analyst expectations.", "label": "positive"},
        {"text": "Net profit declined significantly due to increased operational costs.", "label": "negative"},
        {"text": "The board of directors announced a regular quarterly dividend.", "label": "neutral"},
        {"text": "Sales in the third quarter increased to EUR 5.3 million from EUR 4.5 million.", "label": "positive"},
        {"text": "The company reported a loss of EUR 2.1 million for the period.", "label": "negative"},
        {"text": "The company has operations in Finland and Sweden.", "label": "neutral"},
        {"text": "Operating profit rose to EUR 47 million from EUR 6.6 million.", "label": "positive"},
        {"text": "The restructuring will result in the elimination of 500 jobs.", "label": "negative"},
        {"text": "The AGM will be held on March 15th at the company headquarters.", "label": "neutral"},
        {"text": "New product launches are expected to drive growth in the coming quarters.", "label": "positive"},
        {"text": "The company warned that market conditions remain challenging.", "label": "negative"},
        {"text": "The company appointed John Smith as the new CFO.", "label": "neutral"},
        {"text": "Earnings per share increased to EUR 0.85 from EUR 0.62.", "label": "positive"},
        {"text": "The company's market share declined in key markets.", "label": "negative"},
        {"text": "The company's fiscal year ends on December 31.", "label": "neutral"},
        {"text": "Strong demand in Asian markets drove record quarterly revenue.", "label": "positive"},
        {"text": "Inventory write-downs led to a significant one-time charge.", "label": "negative"},
        {"text": "The company held its annual shareholder meeting.", "label": "neutral"},
        {"text": "Customer acquisition rates doubled compared to last year.", "label": "positive"},
        {"text": "Debt levels increased due to the recent acquisition.", "label": "negative"},
    ]


# ── LLM strategies ────────────────────────────────────────────────────────────

ZERO_SHOT_SYSTEM = (
    "You are a financial sentiment classifier. Classify the sentiment of financial "
    "text as exactly one of: positive, negative, or neutral.\n"
    'Return JSON: {"sentiment": "positive"|"negative"|"neutral", "confidence": 0.0-1.0}'
)

FEW_SHOT_SYSTEM = (
    "You are a financial sentiment classifier.\n\n"
    "Examples:\n"
    '- "Revenue increased 20% year-over-year" -> positive\n'
    '- "The company reported a net loss" -> negative\n'
    '- "The annual meeting is scheduled for May" -> neutral\n'
    '- "Operating margins expanded significantly" -> positive\n'
    '- "Sales declined across all segments" -> negative\n\n'
    'Return JSON: {"sentiment": "positive"|"negative"|"neutral", "confidence": 0.0-1.0}'
)


def evaluate_sample_llm(text: str, strategy: str) -> str:
    from analysis.llm import ask_llm_json
    system = ZERO_SHOT_SYSTEM if strategy == "zero-shot" else FEW_SHOT_SYSTEM
    result = ask_llm_json(f'Classify the financial sentiment of: "{text}"', system=system)
    if isinstance(result, dict):
        return result.get("sentiment", "neutral").lower()
    return "neutral"


# ── Classifier strategy ───────────────────────────────────────────────────────

def evaluate_batch_classifier(entries: list[dict]) -> list[str]:
    """Run the fine-tuned DistilBERT classifier on all entries at once."""
    from analysis.sentiment import _get_pipe
    texts = [e["text"] for e in entries]
    console.print(f"[dim]Loading classifier model (first run downloads ~268 MB)...[/dim]")
    results = _get_pipe()(texts, batch_size=32)
    return [r["label"].lower() for r in results]


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(true_labels: list[str], pred_labels: list[str]) -> dict:
    classes = ["positive", "negative", "neutral"]
    total = len(true_labels)
    correct = sum(1 for t, p in zip(true_labels, pred_labels) if t == p)

    metrics = {"accuracy": correct / total if total else 0, "total": total, "correct": correct}
    for cls in classes:
        tp = sum(1 for t, p in zip(true_labels, pred_labels) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(true_labels, pred_labels) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(true_labels, pred_labels) if t == cls and p != cls)
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall    = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        metrics[cls] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    return metrics


def print_metrics(metrics: dict, strategy: str) -> None:
    console.print(f"\n[bold cyan]Evaluation Results — {strategy}[/bold cyan]")
    console.print(f"Accuracy: [bold white]{metrics['accuracy']:.1%}[/bold white] ({metrics['correct']}/{metrics['total']})\n")

    t = Table(title="Per-Class Metrics", box=box.SIMPLE_HEAVY, title_style="bold cyan")
    t.add_column("Class",     style="bold white")
    t.add_column("Precision", justify="right")
    t.add_column("Recall",    justify="right")
    t.add_column("F1",        justify="right")
    t.add_column("Support",   justify="right")
    for cls in ["positive", "negative", "neutral"]:
        m = metrics[cls]
        t.add_row(cls.title(), f"{m['precision']:.3f}", f"{m['recall']:.3f}", f"{m['f1']:.3f}", str(m["support"]))
    console.print(t)


def print_confusion_matrix(true_labels: list[str], pred_labels: list[str]) -> None:
    classes = ["positive", "negative", "neutral"]
    t = Table(title="Confusion Matrix", box=box.DOUBLE_EDGE, title_style="bold cyan")
    t.add_column("True \\ Pred", style="bold white")
    for cls in classes:
        t.add_column(cls.title(), justify="center")
    for true_cls in classes:
        row = [str(sum(1 for tr, pr in zip(true_labels, pred_labels) if tr == true_cls and pr == pred_cls))
               for pred_cls in classes]
        t.add_row(true_cls.title(), *row)
    console.print(t)


def print_comparison(results: dict[str, dict]) -> None:
    """Print a side-by-side accuracy / F1 comparison table."""
    console.print("\n[bold cyan]── Strategy Comparison ──[/bold cyan]")
    t = Table(box=box.SIMPLE_HEAVY)
    t.add_column("Strategy",    style="bold white")
    t.add_column("Accuracy",    justify="right")
    t.add_column("Pos F1",      justify="right")
    t.add_column("Neg F1",      justify="right")
    t.add_column("Neu F1",      justify="right")
    t.add_column("Weighted F1", justify="right")
    for strat, m in results.items():
        classes = ["positive", "negative", "neutral"]
        supports = [m[c]["support"] for c in classes]
        total_sup = sum(supports)
        weighted_f1 = sum(m[c]["f1"] * m[c]["support"] for c in classes) / total_sup if total_sup else 0
        t.add_row(
            strat,
            f"{m['accuracy']:.1%}",
            f"{m['positive']['f1']:.3f}",
            f"{m['negative']['f1']:.3f}",
            f"{m['neutral']['f1']:.3f}",
            f"[bold green]{weighted_f1:.3f}[/bold green]",
        )
    console.print(t)


# ── CLI ───────────────────────────────────────────────────────────────────────

@click.command()
@click.option("--samples",  default=50,  help="Number of samples to evaluate")
@click.option("--strategy", default="classifier",
              type=click.Choice(["zero-shot", "few-shot", "classifier", "all"]),
              help="Evaluation strategy")
def evaluate(samples, strategy):
    """Benchmark sentiment accuracy against Financial PhraseBank."""
    data = load_phrasebank()
    console.print(f"[bold]Loaded {len(data)} entries from Financial PhraseBank[/bold]")

    if len(data) > samples:
        data = random.sample(data, samples)
    console.print(f"Evaluating {len(data)} samples with strategy={strategy}\n")

    strategies = ["zero-shot", "few-shot", "classifier"] if strategy == "all" else [strategy]
    all_metrics: dict[str, dict] = {}

    for strat in strategies:
        true_labels = [e["label"] for e in data]

        if strat == "classifier":
            t0 = time.time()
            pred_labels = evaluate_batch_classifier(data)
            elapsed = time.time() - t0
            console.print(f"[dim]Classifier inference: {elapsed:.1f}s ({len(data)/elapsed:.0f} samples/sec)[/dim]")
        else:
            pred_labels = []
            for i, entry in enumerate(data):
                pred_labels.append(evaluate_sample_llm(entry["text"], strategy=strat))
                if (i + 1) % 10 == 0:
                    acc = sum(1 for t, p in zip(true_labels[:i+1], pred_labels) if t == p) / (i + 1)
                    console.log(f"  [{i+1}/{len(data)}] running accuracy: {acc:.1%}")

        metrics = compute_metrics(true_labels, pred_labels)
        all_metrics[strat] = metrics
        print_metrics(metrics, strat)
        print_confusion_matrix(true_labels, pred_labels)
        console.print()

    if len(all_metrics) > 1:
        print_comparison(all_metrics)


if __name__ == "__main__":
    evaluate()

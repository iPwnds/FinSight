"""Local LLM using iPwnds/finanalyst-qwen1.5b.

Qwen2.5-1.5B-Instruct fine-tuned with QLoRA on 68 financial analyst examples
(stock analysis, market overview, Q&A). Runs locally via the transformers
pipeline — no API key required.

First call loads ~3 GB from HF_CACHE_DIR into memory (~30-60s on MPS).
Subsequent calls within the same session are instant.
"""

from __future__ import annotations

import json
import threading

from config import HF_CACHE_DIR, LLM_MODEL

_pipe = None
_pipe_lock = threading.Lock()


def _get_pipe():
    """Return the singleton pipeline, loading it once (thread-safe)."""
    global _pipe
    if _pipe is None:
        with _pipe_lock:
            if _pipe is None:  # double-checked locking
                _pipe = _load_pipe()
    return _pipe


def _load_pipe():
    """Load the model and return the pipeline. Called only once."""
    import os
    import torch
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer, pipeline
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()  # tqdm locks fail in worker threads on Python 3.13
    os.makedirs(HF_CACHE_DIR, exist_ok=True)

    # Transformers 4.50+ expects extra_special_tokens to be a dict; Qwen saves it as a
    # list.  Patch the method to silently skip list-format inputs — the tokens themselves
    # are already in Qwen's vocabulary so no functionality is lost.
    try:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
        _orig_ssst = PreTrainedTokenizerBase._set_model_specific_special_tokens
        def _patched_ssst(self, special_tokens):
            if isinstance(special_tokens, dict):
                _orig_ssst(self, special_tokens)
        PreTrainedTokenizerBase._set_model_specific_special_tokens = _patched_ssst
    except AttributeError:
        pass  # older transformers without the method — nothing to patch

    if torch.backends.mps.is_available():
        device      = "mps"
        torch_dtype = torch.float16
    elif torch.cuda.is_available():
        device      = "cuda"
        torch_dtype = torch.float16
    else:
        device      = "cpu"
        torch_dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        LLM_MODEL,
        cache_dir = HF_CACHE_DIR,
    )

    # Load base model + LoRA adapter — skip merge_and_unload() to avoid the
    # memory-intensive merge step that doubles peak RAM usage on Apple Silicon.
    # PEFT's from_pretrained uses `dtype` (not `torch_dtype`).
    model = AutoPeftModelForCausalLM.from_pretrained(
        LLM_MODEL,
        dtype            = torch_dtype,
        cache_dir        = HF_CACHE_DIR,
        low_cpu_mem_usage = True,
    )
    model.to(device)
    model.eval()

    # Set pad_token_id on the model's generation config so it doesn't conflict
    # with the pad_token_id we pass in pipeline calls.
    model.generation_config.pad_token_id = tokenizer.eos_token_id

    return pipeline(
        "text-generation",
        model     = model,
        tokenizer = tokenizer,
        device    = device,
    )


def ask_llm_stream(prompt: str, system: str = "", temperature: float = 0.3):
    """Yield response tokens one at a time as the model generates them.

    Usage (in a worker thread):
        for token in ask_llm_stream(prompt, system=SYSTEM):
            accumulated += token
            update_ui(accumulated + "▌")
        update_ui(accumulated)   # final update without cursor
    """
    from threading import Thread
    from transformers import TextIteratorStreamer

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    try:
        pipe = _get_pipe()

        text   = pipe.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = pipe.tokenizer(text, return_tensors="pt").to(
            pipe.model.device if hasattr(pipe.model, "device")
            else next(pipe.model.parameters()).device
        )

        streamer = TextIteratorStreamer(
            pipe.tokenizer,
            skip_prompt        = True,
            skip_special_tokens = True,
        )

        gen_kwargs = {
            **inputs,
            "streamer":        streamer,
            "max_new_tokens":  512,
            "temperature":     max(temperature, 0.01),
            "do_sample":       True,
            "pad_token_id":    pipe.tokenizer.eos_token_id,
        }

        thread = Thread(target=pipe.model.generate, kwargs=gen_kwargs, daemon=True)
        thread.start()

        for token in streamer:
            yield token

        thread.join()

    except Exception as e:
        yield f"[LLM Error: {e}]"


def ask_llm(prompt: str, system: str = "", temperature: float = 0.3, max_retries: int = 2) -> str:
    """Run a prompt through the fine-tuned local model and return the response."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(max_retries + 1):
        try:
            pipe = _get_pipe()
            # Apply chat template explicitly — passing message dicts directly to
            # pipe() breaks with PEFT-wrapped models in transformers 4.43+.
            text = pipe.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            result = pipe(
                text,
                max_new_tokens   = 512,
                temperature      = max(temperature, 0.01),
                do_sample        = True,
                return_full_text = False,   # return only the new tokens, not the prompt
            )
            return result[0]["generated_text"]
        except Exception as e:
            if attempt < max_retries:
                continue
            return f"[LLM Error: {e}]"
    return ""


def ask_llm_json(prompt: str, system: str = "", temperature: float = 0.1, max_retries: int = 2) -> dict | list:
    """Run a prompt and parse the response as JSON."""
    system_json = system + "\n\nIMPORTANT: Respond ONLY with valid JSON. No markdown, no explanation, just JSON."
    raw = ask_llm(prompt, system=system_json, temperature=temperature, max_retries=max_retries)

    raw = raw.strip()
    if raw.startswith("```"):
        lines = [l for l in raw.split("\n") if not l.strip().startswith("```")]
        raw = "\n".join(lines)

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    for start_ch, end_ch in [("{", "}"), ("[", "]")]:
        s = raw.find(start_ch)
        e = raw.rfind(end_ch) + 1
        if s >= 0 and e > s:
            try:
                return json.loads(raw[s:e])
            except json.JSONDecodeError:
                pass

    return {"error": "Failed to parse JSON", "raw": raw[:500]}

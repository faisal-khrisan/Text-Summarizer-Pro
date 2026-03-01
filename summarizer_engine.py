"""
Hugging Face Transformers Summarization Engine
Runs 100% locally — no API keys, no internet needed after first model download.

Uses DistilBART (sshleifer/distilbart-cnn-12-6):
  - Abstractive summarization (generates new sentences, doesn't just extract)
  - ~1.2GB model, runs on CPU (GPU optional)
  - Fine-tuned on CNN/DailyMail dataset
"""

import os
import threading

# Lazy-load to avoid slow startup
_pipeline = None
_lock = threading.Lock()
_model_name = "sshleifer/distilbart-cnn-12-6"

# Where to cache the model locally
_cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def _load_pipeline():
    """Lazy-load the summarization pipeline (thread-safe)."""
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    with _lock:
        # Double-check after acquiring lock
        if _pipeline is not None:
            return _pipeline

        print(f"[HF] Loading model: {_model_name}", flush=True)
        print(f"[HF] Cache directory: {_cache_dir}", flush=True)
        print("[HF] This may take a minute on the first run (downloading model)...", flush=True)

        from transformers import pipeline as hf_pipeline

        _pipeline = hf_pipeline(
            "summarization",
            model=_model_name,
            tokenizer=_model_name,
            cache_dir=_cache_dir,
            device=-1,  # CPU (-1). Use 0 for first GPU if available
        )

        print("[HF] Model loaded successfully!", flush=True)
        return _pipeline


def preload_model():
    """
    Pre-load the model at startup (optional).
    Call this in a background thread to warm up the model.
    """
    try:
        _load_pipeline()
    except Exception as e:
        print(f"[HF] Warning: Could not preload model: {e}", flush=True)


def generate_transformers_summary(text, min_length=30, max_length=150, num_sentences=3):
    """
    Generate an abstractive summary using Hugging Face Transformers.

    Args:
        text: Input text to summarize
        min_length: Minimum summary length in tokens
        max_length: Maximum summary length in tokens
        num_sentences: Used as a hint to scale min/max length

    Returns:
        str: The generated summary
    """
    if not text or len(text.strip()) < 20:
        return text

    try:
        pipe = _load_pipeline()

        # Scale min/max based on num_sentences
        # Rough heuristic: ~20-25 tokens per sentence
        scaled_max = min(max(max_length, num_sentences * 40), 512)
        scaled_min = min(max(min_length, num_sentences * 15), scaled_max - 10)

        # The model has a max input of 1024 tokens
        # Truncate long text to stay within limits (rough: 1 token ≈ 4 chars)
        max_input_chars = 1024 * 4  # ~4096 chars
        if len(text) > max_input_chars:
            text = text[:max_input_chars]
            print(f"[HF] Input truncated to {max_input_chars} chars for model limits", flush=True)

        print(f"[HF] Generating summary (min={scaled_min}, max={scaled_max})...", flush=True)

        result = pipe(
            text,
            max_length=scaled_max,
            min_length=scaled_min,
            do_sample=False,
            truncation=True,
        )

        summary = result[0]["summary_text"]
        print(f"[HF] Summary generated: {len(summary)} chars", flush=True)
        return summary.strip()

    except Exception as e:
        print(f"[HF] Error generating summary: {e}", flush=True)
        raise

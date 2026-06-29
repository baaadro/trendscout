"""Local HuggingFace Darija sentiment engine — a REAL fine-tuned model, no API.

WHY THIS EXISTS
---------------
``darija.py`` is a hand-written rule/lexicon classifier and ``darija_llm.py``
calls a paid hosted LLM. This module runs an actual pre-trained transformer
**locally** (downloaded once from the HuggingFace Hub, then cached on disk), so
the sentiment label comes from a model that learned Moroccan Darija from data —
not from a lexicon and not from a metered API.

DEFAULT MODEL
-------------
``BenhamdaneNawfal/sentiment-analysis-darija`` — a BERT fine-tuned on labelled
Moroccan Darija for sentiment (this is DarijaBERT with a trained classification
head; the SI2M-Lab/DarijaBERT base is masked-LM only and has no sentiment head,
so it cannot be used for classification out of the box).

Swap the model in ``config/settings.yaml`` → ``darija.hf_model``. Other models
that actually carry a sentiment head and cover Darija / dialectal Arabic:
  * ``CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment``  (3-class, Arabic script)
  * ``atlasia/...`` sentiment checkpoints, when you have one fine-tuned for it.

DESIGN
------
* ``transformers`` + a backend (``torch``) are imported lazily and only when the
  engine is actually selected, so the rest of TrendScout still runs with neither
  installed (offline-resilience rule).
* The pipeline is loaded once and cached. A failed load (no package, no network
  for the first download, OOM) disables the engine for the process and every
  call falls back to the rule classifier — the pipeline never breaks.
* The model gives accurate *overall* polarity; we then layer the rule engine's
  Darija-specific nuance on top — sarcasm and contradictory ("likes it but won't
  rebuy") constructions a vanilla 2/3-class model misreads as plain positive —
  and attach offline aspect extraction. The result is the same ``DarijaResult``
  the pipeline already consumes, now ``engine="hf:<model>"`` with aspects filled.

Install on the machine that will run live:
    pip install "transformers>=4.40" "torch>=2.2"     # CPU wheels are fine
"""
from __future__ import annotations

import threading
from typing import Optional

from .darija import DarijaResult
from .darija import classify as _rule_classify
from .darija_aspects import extract_aspects

DEFAULT_HF_MODEL = "BenhamdaneNawfal/sentiment-analysis-darija"

# Process-wide singletons guarded by a lock (pipeline load is not thread-safe).
_PIPELINE = None
_PIPE_MODEL: Optional[str] = None
_HF_DISABLED = False          # set True after a hard failure so we stop retrying
_LOCK = threading.Lock()


def transformers_available() -> bool:
    """True if the transformers package can be imported (model load may still
    fail later if no backend/network); cheap to call."""
    import importlib.util
    import sys
    if "transformers" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("transformers") is not None
    except (ImportError, ValueError):
        return False


def has_hf(model: Optional[str] = None) -> bool:
    """Whether the local HF engine is usable right now (package present, not
    previously disabled by a failed load)."""
    return (not _HF_DISABLED) and transformers_available()


def _get_pipeline(model: str):
    """Load and cache the text-classification pipeline. Returns None on failure
    (and disables the engine for this process so we don't retry every call)."""
    global _PIPELINE, _PIPE_MODEL, _HF_DISABLED
    if _HF_DISABLED:
        return None
    if _PIPELINE is not None and _PIPE_MODEL == model:
        return _PIPELINE
    with _LOCK:
        if _PIPELINE is not None and _PIPE_MODEL == model:
            return _PIPELINE
        try:
            from transformers import pipeline  # lazy: only when hf is selected
            pipe = pipeline(
                "text-classification",
                model=model,
                tokenizer=model,
                top_k=None,            # return scores for every label
                truncation=True,
                max_length=256,
            )
            _PIPELINE, _PIPE_MODEL = pipe, model
            return pipe
        except Exception as e:  # missing torch, no network on first pull, OOM…
            _HF_DISABLED = True
            try:
                from ..utils.logging import get_logger
                get_logger("agent.darija_hf").error(
                    f"HF Darija model '{model}' unavailable ({type(e).__name__}: {e}); "
                    f"falling back to the rule engine. Install with "
                    f"`pip install transformers torch` and ensure first-run network access."
                )
            except Exception:
                pass
            return None


# --------------------------------------------------------------------------- #
# label mapping — turn arbitrary model labels into our schema + a signed score
# --------------------------------------------------------------------------- #
def _canon_label(raw: str, n_labels: int, label_order: Optional[list[str]]) -> str:
    """Map a model's label string to positive/negative/neutral."""
    s = str(raw).strip().lower()
    if "pos" in s or s in {"positive", "1", "label_1", "pos", "+"}:
        if "pos" in s:
            return "positive"
    if "neg" in s:
        return "negative"
    if "neu" in s or "neutral" in s:
        return "neutral"
    if s.startswith("positive"):
        return "positive"
    if s.startswith("negative"):
        return "negative"
    # generic LABEL_0 / LABEL_1 / 0 / 1 → use a configured/default order
    m = s.replace("label_", "").strip()
    if m.isdigit():
        idx = int(m)
        order = label_order or (
            ["negative", "positive"] if n_labels == 2
            else ["negative", "neutral", "positive"] if n_labels == 3
            else None)
        if order and 0 <= idx < len(order):
            return order[idx]
    if s in {"positive", "negative", "neutral"}:
        return s
    return "neutral"


def _scores_to_result(scores: list[dict], model_tag: str,
                      label_order: Optional[list[str]]) -> tuple[str, float, float]:
    """Collapse [{label,score},…] into (label, polarity[-1,1], confidence[0,1])."""
    n = len(scores)
    by = {}
    for item in scores:
        lbl = _canon_label(item.get("label", ""), n, label_order)
        by[lbl] = by.get(lbl, 0.0) + float(item.get("score", 0.0))
    p_pos = by.get("positive", 0.0)
    p_neg = by.get("negative", 0.0)
    p_neu = by.get("neutral", 0.0)
    # top label = highest mass
    top = max(by.items(), key=lambda kv: kv[1])[0] if by else "neutral"
    polarity = max(-1.0, min(1.0, p_pos - p_neg))
    confidence = max(p_pos, p_neg, p_neu) if by else 0.5
    return top, polarity, round(min(0.99, confidence), 3)


# --------------------------------------------------------------------------- #
# public entry point
# --------------------------------------------------------------------------- #
def classify(text: str, model: Optional[str] = None,
             label_order: Optional[list[str]] = None) -> DarijaResult:
    """Classify Darija/Arabic/mixed review text with the local HF model.

    Falls back to the rule classifier transparently if the model is unavailable.
    The returned ``DarijaResult`` carries the model's polarity/label, the rule
    engine's sarcasm/contradiction nuance, and offline aspect extraction.
    """
    model = model or DEFAULT_HF_MODEL
    pipe = _get_pipeline(model)
    if pipe is None:
        return _rule_classify(text)

    try:
        raw = pipe(text[:1000])
        # transformers returns either [{...}] or [[{...}]] depending on version
        scores = raw[0] if (raw and isinstance(raw[0], list)) else raw
        label, polarity, confidence = _scores_to_result(scores, model, label_order)
    except Exception:
        return _rule_classify(text)

    # Layer Darija-specific nuance the flat model can't express. The rule engine
    # is precise on these two constructions; when it is confident about them we
    # prefer its richer label (a sarcastic "style of 1990" or a "zwina but
    # won't rebuy" both look 'positive' to a 2/3-class model).
    rule = _rule_classify(text)
    final_label = label
    if rule.label in ("sarcastic", "contradictory") and rule.confidence >= 0.7:
        final_label = rule.label
        polarity = rule.score
    elif label == "positive" and rule.label == "negative" and rule.confidence >= 0.8:
        # explicit negated-like ("ma3jbnich") the model missed
        final_label, polarity = "negative", min(polarity, rule.score)

    aspects = extract_aspects(text, doc_polarity=polarity)

    return DarijaResult(
        label=final_label,
        score=round(polarity, 3),
        confidence=confidence,
        rules=["hf", f"model:{model.split('/')[-1]}"] + (rule.rules if rule.rules else []),
        rationale=(f"Local HuggingFace model ({model.split('/')[-1]}) sentiment"
                   + (f"; rule nuance: {rule.label}" if final_label == rule.label else "")),
        aspects=aspects,
        sarcasm=(final_label == "sarcastic") or rule.sarcasm,
        engine=f"hf:{model}",
    )


def classify_many(texts: list[str], model: Optional[str] = None) -> list[DarijaResult]:
    return [classify(t, model=model) for t in texts]

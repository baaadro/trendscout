"""LLM-backed Moroccan Darija sentiment + aspect classifier.

WHY THIS EXISTS
---------------
`darija.py` is a rule/lexicon classifier. Lexicon counting is fundamentally
weak on the three things that dominate real Darija reviews: sarcasm, negation,
and Arabic/Arabizi/French code-switching ("had l'produit zwin bzf" /
"هاد المنتوج زوين بزاف" / "génial mais taille petite"). A modern LLM handles all
of that natively, and — crucially for clothing e-commerce — it can return
ASPECT-LEVEL judgements (sizing, fabric, delivery, price, colour accuracy,
seller) that a binary classifier cannot. That is what turns "62% negative"
into "customers love the price but 40% of complaints are sizing runs small".

DESIGN
------
- One provider-agnostic call (`anthropic` | `openai` | `groq`), key from env.
- Strict JSON contract, defensively parsed.
- Graceful fallback to the rule classifier when no key is set or the call
  fails — so the offline demo keeps working (TrendScout's resilience rule).
- `engine="auto"` uses the LLM when a key is present, else the rule classifier.
  `engine="hybrid"` runs the cheap rule pass first and only escalates the
  low-confidence / negative cases to the LLM (cost control at scale).

The unified entry point is `classify(text)`; it returns the same
`DarijaResult` the rest of the pipeline already consumes, now with
`.aspects`, `.sarcasm`, and `.engine` populated.
"""
from __future__ import annotations

import json
import os
import re
from typing import Optional

import httpx

from ..config import settings
from . import darija_hf
from .darija import DarijaResult, classify as _rule_classify

_VALID = {"positive", "negative", "neutral", "mixed", "sarcastic", "contradictory"}
_ASPECTS = {"sizing", "fabric", "delivery", "price", "color", "quality", "seller", "other"}

_SYSTEM = (
    "You are a sentiment analyst for a Moroccan clothing e-commerce platform. "
    "You read customer reviews written in Moroccan Darija in ANY form — Arabic "
    "script (هاد القميجة زوينة), Arabizi/Latin (had l'qamija zwina), French, or a "
    "code-switched mix — including sarcasm, negation, and idioms. You judge the "
    "customer's true opinion of the GARMENT, not the literal words."
)

_INSTRUCTION = (
    "Classify the review below. Respond with a SINGLE JSON object and NOTHING "
    "else (no prose, no markdown fences):\n"
    "{\n"
    '  "label": one of "positive","negative","neutral","mixed","sarcastic","contradictory",\n'
    '  "confidence": number 0..1,\n'
    '  "polarity": number -1..1 (overall sentiment toward the item),\n'
    '  "sarcasm": true or false,\n'
    '  "aspects": [ {"aspect": one of "sizing","fabric","delivery","price","color","quality","seller","other",\n'
    '                "sentiment": "positive"|"negative"|"neutral", "quote": short span from the review} ],\n'
    '  "rationale": at most 18 words explaining the call\n'
    "}\n"
    "Rules: 'mixed' = praise AND criticism (e.g. nice but expensive). "
    "'contradictory' = likes the look but won't buy/keep it. "
    "'sarcastic' = praise that is really mockery (e.g. style of 1990). "
    "A negated like such as 'ma3jbnich' is NEGATIVE. Empty aspects list if none are mentioned.\n\n"
    "REVIEW:\n"
)


# --------------------------------------------------------------------------- #
# provider plumbing
# --------------------------------------------------------------------------- #
def _cfg() -> dict:
    try:
        return settings().get("darija", {}) or {}
    except Exception:
        return {}


def _provider_and_key(cfg: dict):
    provider = (cfg.get("provider") or "anthropic").lower()
    env = cfg.get("api_key_env") or {
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "groq": "GROQ_API_KEY",
    }.get(provider, "ANTHROPIC_API_KEY")
    return provider, os.environ.get(env)


def _default_model(provider: str) -> str:
    return {
        "anthropic": "claude-haiku-4-5-20251001",
        "openai": "gpt-4o-mini",
        "groq": "llama-3.3-70b-versatile",
    }.get(provider, "claude-haiku-4-5-20251001")


def has_llm() -> bool:
    """True when a usable provider key is configured."""
    _, key = _provider_and_key(_cfg())
    return bool(key)


def _call_llm(text: str, cfg: dict, timeout: float = 30.0) -> str:
    provider, key = _provider_and_key(cfg)
    if not key:
        raise RuntimeError("no API key set for Darija LLM engine")
    model = cfg.get("model") or _default_model(provider)
    prompt = _INSTRUCTION + text.strip()

    if provider == "anthropic":
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": model, "max_tokens": 400, "temperature": 0,
                  "system": _SYSTEM,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=timeout,
        )
        r.raise_for_status()
        blocks = r.json().get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

    # OpenAI-compatible (OpenAI + Groq)
    base = ("https://api.openai.com/v1" if provider == "openai"
            else "https://api.groq.com/openai/v1")
    r = httpx.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {key}", "content-type": "application/json"},
        json={"model": model, "temperature": 0, "max_tokens": 400,
              "response_format": {"type": "json_object"},
              "messages": [{"role": "system", "content": _SYSTEM},
                           {"role": "user", "content": prompt}]},
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def _extract_json(raw: str) -> dict:
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in LLM reply")
    return json.loads(raw[start:end + 1])


def _coerce(d: dict, model_tag: str) -> DarijaResult:
    label = str(d.get("label", "")).lower().strip()
    if label not in _VALID:
        label = "neutral"
    try:
        conf = float(d.get("confidence", 0.6))
    except (TypeError, ValueError):
        conf = 0.6
    conf = max(0.0, min(1.0, conf))
    try:
        score = float(d.get("polarity"))
    except (TypeError, ValueError):
        score = {"positive": 0.7, "negative": -0.7, "neutral": 0.0, "mixed": 0.0,
                 "sarcastic": -0.55, "contradictory": 0.0}.get(label, 0.0)
    score = max(-1.0, min(1.0, score))

    aspects = []
    for a in (d.get("aspects") or [])[:8]:
        if not isinstance(a, dict):
            continue
        asp = str(a.get("aspect", "other")).lower().strip()
        if asp not in _ASPECTS:
            asp = "other"
        sent = str(a.get("sentiment", "neutral")).lower().strip()
        if sent not in {"positive", "negative", "neutral"}:
            sent = "neutral"
        aspects.append({"aspect": asp, "sentiment": sent,
                        "quote": str(a.get("quote", ""))[:80]})

    return DarijaResult(
        label=label, score=score, confidence=conf,
        rules=["llm"], rationale=str(d.get("rationale", ""))[:160],
        aspects=aspects, sarcasm=bool(d.get("sarcasm", False)),
        engine=f"llm:{model_tag}",
    )


# --------------------------------------------------------------------------- #
# public entry point
# --------------------------------------------------------------------------- #
def _hf_model(cfg: dict) -> str:
    return cfg.get("hf_model") or darija_hf.DEFAULT_HF_MODEL


def _hf(text: str, cfg: dict) -> DarijaResult:
    return darija_hf.classify(text, model=_hf_model(cfg),
                              label_order=cfg.get("hf_label_order"))


def _llm_only(text: str, cfg: dict) -> DarijaResult:
    """One LLM call, defended; rule fallback on any network/parse failure."""
    provider, _ = _provider_and_key(cfg)
    model = cfg.get("model") or _default_model(provider)
    try:
        return _coerce(_extract_json(_call_llm(text, cfg)), f"{provider}/{model}")
    except Exception:
        # offline-resilience: never let a network/parse error break the pipeline
        return _rule_classify(text)


def active_engine() -> tuple[str, str]:
    """Resolve which engine WILL run, given config + what's installed.

    Returns (kind, detail) where kind is 'hf' | 'llm' | 'rule'. Used by the
    dashboard banner / Sentiment Lab so the UI always names the real engine.
    """
    cfg = _cfg()
    mode = (cfg.get("engine") or "auto").lower()
    hf_ok, llm_ok = darija_hf.has_hf(), has_llm()
    if mode == "rule":
        return ("rule", "rule (offline)")
    if mode == "hf" or (mode in ("auto", "hybrid") and hf_ok):
        return ("hf", f"hf:{_hf_model(cfg)}")
    if mode == "llm" or (mode in ("auto", "hybrid") and llm_ok):
        return ("llm", f"llm:{(cfg.get('provider') or 'anthropic')}")
    return ("rule", "rule (offline)")


def classify(text: str, engine: Optional[str] = None) -> DarijaResult:
    """Unified Darija classifier.

    engine: "rule" | "hf" | "llm" | "auto" | "hybrid"
            (defaults to settings.yaml -> darija.engine, then "auto").
      * hf     — local HuggingFace model (real fine-tuned DarijaBERT), no API key
      * llm    — hosted LLM (Claude/OpenAI/Groq), needs a provider key
      * auto   — prefer the local HF model, else the LLM, else the rule engine
      * hybrid — cheap rule pass first; escalate only hard cases to HF (or LLM)
    Always returns a DarijaResult; never raises (falls back to the rule engine).
    """
    cfg = _cfg()
    mode = (engine or cfg.get("engine") or "auto").lower()
    hf_ok, llm_ok = darija_hf.has_hf(), has_llm()

    if mode == "rule":
        return _rule_classify(text)
    if mode == "hf":
        return _hf(text, cfg) if hf_ok else _rule_classify(text)
    if mode == "llm":
        return _llm_only(text, cfg) if llm_ok else _rule_classify(text)

    if mode == "auto":
        if hf_ok:
            return _hf(text, cfg)            # real local model preferred
        if llm_ok:
            return _llm_only(text, cfg)
        return _rule_classify(text)

    if mode == "hybrid":
        base = _rule_classify(text)
        thresh = float(cfg.get("escalate_below_confidence", 0.6))
        settled = base.confidence >= thresh and base.label not in (
            "negative", "mixed", "contradictory")
        if settled or not (hf_ok or llm_ok):
            return base
        return _hf(text, cfg) if hf_ok else _llm_only(text, cfg)

    return _rule_classify(text)


def classify_many(texts: list[str], engine: Optional[str] = None) -> list[DarijaResult]:
    return [classify(t, engine=engine) for t in texts]

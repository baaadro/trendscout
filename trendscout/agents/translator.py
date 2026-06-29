"""Translation Agent.

Normalizes every document to an English pivot while preserving the original.

Detection: langdetect for en/fr/ar + a Darija ('ary') heuristic layer, because
off-the-shelf detectors label Darija as generic Arabic (script) or random
European languages (Arabizi). Code-switched captions are tagged 'mixed'.

Translation strategy (cheapest sufficient method wins):
  1. English            -> passthrough (confidence 1.0)
  2. Darija / Arabic    -> glossary substitution (fashion-domain glossary), then
                           optional LLM polish if ANTHROPIC_API_KEY is set
  3. French / other     -> LLM if key set, else glossary + tagged low-confidence

Low-confidence documents stay in the corpus but are down-weighted by the
Trend Detection Agent and excluded from exemplar quotes.
"""
from __future__ import annotations

import re

from langdetect import DetectorFactory, detect_langs
from sqlalchemy import select

from ..config import ANTHROPIC_API_KEY, taxonomy
from ..db import Document, session
from ..utils.logging import get_logger

DetectorFactory.seed = 0
log = get_logger("agent.translator")

ARABIC_SCRIPT = re.compile(r"[\u0600-\u06FF]")
LATIN = re.compile(r"[a-zA-Z]")
# Arabizi / Darija markers: digits-as-letters and high-frequency Darija tokens
ARABIZI_TOKENS = re.compile(
    r"\b(bzf|bezzaf|zwina?|wa3ra?|khayba?|m[ez]yana?|dyal|had|hadi|kanbghi|3jeb\w*|"
    r"lbas|lebsa|serwal|sebbat|ghalia?|rkhisa|ghzala|3yana?|wakha|daba|chno)\b", re.I)
DARIJA_AR_TOKENS = ("ديال", "هاد", "بزاف", "زوين", "واعر", "خايب", "عجبني", "كنبغي", "مزيان", "غزالة")

_FASHION_PROTECT = [  # never translate these (placeholder-masked around any LLM call)
    "y2k", "quiet luxury", "old money", "streetwear", "gorpcore", "athleisure",
    "coquette", "balletcore", "ootd", "kaftan", "takchita", "abaya", "djellaba",
]


def detect_language(text: str) -> tuple[str, float]:
    """Return (lang, confidence) with lang in {en, fr, ar, ary, mixed, other}."""
    has_ar = bool(ARABIC_SCRIPT.search(text))
    has_lat = bool(LATIN.search(text))
    arabizi = bool(ARABIZI_TOKENS.search(text))
    if has_ar:
        darija = any(tok in text for tok in DARIJA_AR_TOKENS)
        if has_lat and len(LATIN.findall(text)) > 10:
            return ("mixed", 0.8)
        return ("ary", 0.85) if darija else ("ar", 0.8)
    if arabizi:
        return ("ary", 0.75)  # Latin-script Darija
    try:
        guesses = detect_langs(text)
        top = guesses[0]
        lang = top.lang if top.lang in ("en", "fr", "ar") else "other"
        return (lang, float(top.prob))
    except Exception:
        return ("other", 0.3)


def _apply_glossary(text: str) -> tuple[str, int]:
    """Longest-first glossary replacement (Darija/Arabic fashion terms -> English)."""
    glossary: dict = taxonomy("darija_glossary")["glossary"]
    hits = 0
    for src in sorted(glossary, key=len, reverse=True):
        if ARABIC_SCRIPT.search(src):
            if src in text:
                text = text.replace(src, f" {glossary[src]} ")
                hits += 1
        else:
            new, n = re.subn(rf"\b{re.escape(src)}\b", glossary[src], text, flags=re.I)
            text, hits = new, hits + n
    return re.sub(r"\s+", " ", text).strip(), hits


def _llm_translate(text: str, lang: str) -> str | None:
    """Optional GenAI translation via Anthropic API. Returns None if unavailable."""
    if not ANTHROPIC_API_KEY:
        return None
    try:
        import httpx
        masked = text
        for i, term in enumerate(_FASHION_PROTECT):
            masked = re.sub(re.escape(term), f"<<T{i}>>", masked, flags=re.I)
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": "claude-haiku-4-5-20251001", "max_tokens": 500,
                  "messages": [{"role": "user", "content":
                      f"Translate this {lang} fashion-related social media text to natural English. "
                      f"Keep <<T#>> placeholders unchanged. Reply with ONLY the translation.\n\n{masked}"}]},
            timeout=30,
        )
        resp.raise_for_status()
        out = "".join(b.get("text", "") for b in resp.json()["content"])
        for i, term in enumerate(_FASHION_PROTECT):
            out = out.replace(f"<<T{i}>>", term)
        return out.strip()
    except Exception as e:
        log.error(f"LLM translation failed, falling back: {e}")
        return None


def translate_document(text: str, lang: str) -> tuple[str, float, str]:
    """Return (english_text, confidence, method)."""
    if lang == "en":
        return text, 1.0, "passthrough"
    if lang in ("ary", "ar", "mixed"):
        glossed, hits = _apply_glossary(text)
        llm = _llm_translate(glossed, "Moroccan Darija/Arabic")
        if llm:
            return llm, 0.85, "glossary+llm"
        conf = min(0.75, 0.35 + 0.08 * hits)  # glossary-only confidence scales with coverage
        return glossed, conf, "glossary"
    if lang == "fr":
        llm = _llm_translate(text, "French")
        if llm:
            return llm, 0.9, "llm"
        glossed, _ = _apply_glossary(text)
        return glossed, 0.55, "glossary-fallback"
    return text, 0.3, "untranslated"


def translate_pending(batch_size: int = 2000) -> dict:
    """Process all documents lacking an english_text."""
    stats = {"translated": 0, "by_lang": {}}
    with session() as sess:
        while True:
            docs = sess.execute(
                select(Document).where(Document.english_text.is_(None)).limit(batch_size)
            ).scalars().all()
            if not docs:
                break
            for doc in docs:
                lang, _ = detect_language(doc.original_text)
                english, conf, method = translate_document(doc.original_text, lang)
                doc.original_lang = lang
                doc.english_text = english
                doc.translation_confidence = conf
                doc.translation_method = method
                stats["translated"] += 1
                stats["by_lang"][lang] = stats["by_lang"].get(lang, 0) + 1
            sess.commit()
    log.info(f"translation pass done: {stats}")
    return stats

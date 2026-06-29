"""Aspect-level sentiment extraction for clothing reviews (offline, no API key).

WHY THIS EXISTS
---------------
The dashboard's headline product is the *aspect rollup* — "customers love the
price but 40% of complaints are sizing runs small". Previously that table only
populated when the paid LLM engine ran. A local HuggingFace sentiment model
(see ``darija_hf.py``) gives an accurate *overall* polarity but not aspects.

This module fills that gap with a lightweight, multilingual aspect detector
that works on real Moroccan review text — Arabic script, Arabizi (Latin),
French, English, and code-switched mixes — so the aspect rollup populates from
real scraped reviews with zero API key. It is deterministic and auditable.

For each aspect (sizing, fabric, delivery, price, color, quality, seller) it:
  1. finds mentions via a multilingual surface-form lexicon,
  2. reads the polarity cue nearest the mention (falling back to the document's
     overall polarity when the clause itself carries no explicit cue),
  3. emits ``{aspect, sentiment, quote}`` in the exact shape the dashboard and
     the ``DarijaResult.aspects`` field already consume.
"""
from __future__ import annotations

import re
import unicodedata

# Reuse the construction-classifier's polarity lexicons so aspect sentiment and
# document sentiment stay consistent (one source of truth for Darija polarity).
from .darija import NEG as _DAR_NEG
from .darija import POS as _DAR_POS

# --- aspect surface forms: Arabic script + Arabizi + French + English -------- #
# Keep these high-precision; better to miss an aspect than to mislabel one.
ASPECT_LEXICON: dict[str, list[str]] = {
    "sizing": [
        "size", "sizing", "fit", "fits", "fitting", "taille", "pointure", " taille ",
        "9yas", "9ias", "kias", "9ayes", "mqass", "mкass", "sغir", "sghir", "sghira",
        "kbir", "kbira", "dee9", "dyiq", "wasse3", "was3a", "small", "large", "tight",
        "loose", "petit", "petite", "grand", "grande", "serré", "serree", "ample",
        "قياس", "مقاس", "صغير", "صغيرة", "كبير", "كبيرة", "ضيق", "ضيقة", "واسع", "واسعة",
    ],
    "fabric": [
        "fabric", "material", "tissu", "matière", "matiere", "khaam", "khamm", "9mach",
        "lqmach", "qmach", "tissue", "cotton", "coton", "qoton", "polyester", "rqiq",
        "rqiqa", "khchin", "khechin", "na3im", "na3ima", "quality of fabric",
        "قماش", "خام", "نسيج", "قطن", "رقيق", "رقيقة", "خشن", "خشين", "ناعم", "ناعمة",
    ],
    "delivery": [
        "delivery", "shipping", "livraison", "expedition", "expédition", "tawsil",
        "tawssil", "t3tlat", "t3tel", "t3ttel", "wsel", "wselni", "wsslat", "delay",
        "delayed", "retard", "fast", "rapide", "slow", "late", "colis", "package",
        "توصيل", "التوصيل", "ليفريزون", "تأخر", "تأخير", "وصل", "وصلني", "وصلات", "الطرد",
    ],
    "price": [
        "price", "prix", "cher", "chère", "chere", "expensive", "cheap", "ghali",
        "ghalia", "ghalya", "rkhis", "rkhisa", "rakhis", "thaman", "taman", "floss",
        "flouss", "value", "worth", "overpriced", "abordable", "غالي", "غالية", "رخيص",
        "رخيصة", "ثمن", "الثمن", "فلوس", "غالية بزاف",
    ],
    "color": [
        "color", "colour", "couleur", "lawn", "lawn dyal", "loon", "lون", "shade",
        "faded", "délavé", "delave", "vrai couleur", "true color", "different color",
        "لون", "اللون", "ألوان", "باهت", "باهتة",
    ],
    "quality": [
        "quality", "qualité", "qualite", "jawda", "joda", "khdma", "khedma", "fabrication",
        "finition", "stitching", "khyata", "mkhiyet", "mkheyet", "khit", "well made",
        "badly made", "solid", "solide", "durable", "fragile", "tqadd", "tqaddat",
        "جودة", "الجودة", "خدمة", "خياطة", "متين", "متينة", "هش", "هشة", "تقدت",
    ],
    "seller": [
        "seller", "vendeur", "service", "service client", "support", "store", "boutique",
        "magasin", "khedma dyalhom", "response", "réponse", "reponse", "contact",
        "البائع", "خدمة الزبناء", "المتجر", "البوتيك", "التواصل",
    ],
}

# Strong, aspect-agnostic polarity cues (augment the imported Darija lexicons).
_POS_EXTRA = {
    "perfect", "parfait", "parfaite", "great", "excellent", "excellente", "bien",
    "good", "nice", "love", "j'adore", "adore", "satisfait", "satisfaite", "happy",
    "fast", "rapide", "quick", "soft", "comfortable", "confortable", "worth",
    "ناعم", "ممتاز", "ممتازة", "رائع", "زوين", "زوينة", "مزيان", "مزيانة",
}
_NEG_EXTRA = {
    "bad", "mauvais", "mauvaise", "poor", "terrible", "horrible", "disappointed",
    "déçu", "decu", "déçue", "decue", "slow", "late", "delayed", "retard", "tard",
    "small", "tight", "petit", "thin", "fragile", "cheap", "broke", "broken", "fake",
    "fade", "faded", "rough", "scratchy", "uncomfortable", "expensive", "overpriced",
    "سيء", "سيئة", "رديء", "رديئة", "خايب", "خايبة", "ضعيف", "ضعيفة", "تأخر",
}
POS_CUES = {w.lower() for w in (_DAR_POS | _POS_EXTRA)}
NEG_CUES = {w.lower() for w in (_DAR_NEG | _NEG_EXTRA)}

# Negators that flip a nearby polarity cue (Arabic + Arabizi + fr/en).
_NEGATORS = {"not", "no", "ne", "pas", "jamais", "machi", "mashi", "ma", "mch", "msh",
             "ماشي", "مش", "ما", "لا", "بلا"}

_PUNCT = re.compile(r"[!؟?.,،;:\"'()\[\]/\\]+")
_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = _PUNCT.sub(" ", t)
    return _WS.sub(" ", t).strip()


def _clause_polarity(clause: str) -> int:
    """Return +1 / -1 / 0 for a short clause, honoring simple negation scope."""
    toks = clause.split()
    score = 0
    for i, tok in enumerate(toks):
        prev = toks[i - 1] if i > 0 else ""
        negated = prev in _NEGATORS
        if tok in POS_CUES:
            score += -1 if negated else 1
        elif tok in NEG_CUES:
            score += 1 if negated else -1
    return (score > 0) - (score < 0)  # sign only


def _window(norm: str, idx: int, span: int = 40) -> str:
    return norm[max(0, idx - span): idx + span]


def extract_aspects(text: str, doc_polarity: float = 0.0,
                    max_aspects: int = 6) -> list[dict]:
    """Detect aspect mentions and assign each a sentiment.

    ``doc_polarity`` (the model's overall score, -1..1) is the fallback for a
    mention whose own clause carries no explicit polarity cue. Returns at most
    ``max_aspects`` entries, one per aspect, in dashboard-ready shape.
    """
    norm = _norm(text)
    if not norm:
        return []
    doc_sign = "positive" if doc_polarity > 0.15 else \
               "negative" if doc_polarity < -0.15 else "neutral"

    out: list[dict] = []
    seen: set[str] = set()
    for aspect, surfaces in ASPECT_LEXICON.items():
        if aspect in seen:
            continue
        hit_idx = -1
        for s in surfaces:
            s = s.strip().lower()
            if not s:
                continue
            j = norm.find(s)
            if j != -1:
                hit_idx = j
                break
        if hit_idx == -1:
            continue
        local = _window(norm, hit_idx)
        sign = _clause_polarity(local)
        sentiment = ("positive" if sign > 0 else "negative" if sign < 0 else doc_sign)
        quote = local.strip()[:80]
        out.append({"aspect": aspect, "sentiment": sentiment, "quote": quote})
        seen.add(aspect)
        if len(out) >= max_aspects:
            break
    return out

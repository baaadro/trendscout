"""NLP Analysis Agent.

Turns normalized documents into structured Signal rows, then maintains the
entity_daily_counts aggregate table (the trend-detection substrate).

Extraction layers (production swaps each for a model; interfaces stay stable):
  * Taxonomy matchers   — garments, colors, fabrics, styles, brands, multilingual
                          surface forms matched on BOTH original and English text
                          (so Arabic-script terms hit even if translation missed them)
  * Hashtags            — extraction + compound segmentation (#quietluxuryoutfits)
                          segmented tags are ALSO re-matched against taxonomies
  * Keywords            — corpus-light TF scoring with stopword filtering
  * Sentiment           — multilingual lexicon with intensifiers + negation,
                          attributed as aspect sentiment to entities in the same doc
"""
from __future__ import annotations

import datetime as dt
import json as _json
import re
from collections import Counter, defaultdict
from functools import lru_cache

from sqlalchemy import delete, func, select

from ..config import taxonomy
from ..db import Document, EntityDailyCount, Signal, session
from ..utils.logging import get_logger
from ..utils.text import extract_hashtags, segment_hashtag, words

log = get_logger("agent.nlp")

ARABIC_SCRIPT = re.compile(r"[\u0600-\u06FF]")
STOPWORDS = set("""a an and are as at be but by for from has have i if in is it its just me my of on or our so
that the this to was we with you your le la les de des du un une et est dans pour sur avec ce cette new now
season look looks wear wearing style fashion trend trending right everything absolutely it's i'm""".split())

TYPE_FILES = {"garment": "categories", "color": "colors", "material": "materials",
              "style": "styles", "brand": "brands"}


@lru_cache
def _matchers() -> dict:
    """Compile {entity_type: [(canonical, surface, regex_or_None)]}, longest surface first."""
    compiled = {}
    for etype, fname in TYPE_FILES.items():
        entries = []
        for canonical, surfaces in taxonomy(fname).items():
            for s in surfaces:
                s = str(s).lower()
                rx = None if ARABIC_SCRIPT.search(s) else re.compile(rf"\b{re.escape(s)}\b", re.I)
                entries.append((canonical, s, rx))
        entries.sort(key=lambda e: len(e[1]), reverse=True)
        compiled[etype] = entries
    return compiled


@lru_cache
def _sentiment_lexicon():
    lex = taxonomy("sentiment")
    return set(lex["positive"]), set(lex["negative"]), set(lex["intensifiers"])


def doc_sentiment(text_en: str, text_orig: str) -> tuple[float, float]:
    """Lexicon sentiment. Returns (score in [-1,1], confidence in [0,1]).

    Checks the original text too, so Darija/Arabic sentiment words count even
    when translation is imperfect. Confidence rises with the number of polarity
    hits and falls when positive and negative cues conflict within one text."""
    pos, neg, intens = _sentiment_lexicon()
    toks = words(text_en) + words(text_orig)
    score, hits, pos_hits, neg_hits = 0.0, 0, 0, 0
    for i, tok in enumerate(toks):
        weight = 1.5 if (i > 0 and toks[i - 1] in intens) else 1.0
        negated = i > 0 and toks[i - 1] in {"not", "pas", "ماشي", "machi", "mashi", "ماعجبنيش"}
        if tok in pos:
            score += -weight if negated else weight
            hits += 1
            (neg_hits, pos_hits) = (neg_hits + 1, pos_hits) if negated else (neg_hits, pos_hits + 1)
        elif tok in neg:
            score += weight if negated else -weight
            hits += 1
            (pos_hits, neg_hits) = (pos_hits + 1, neg_hits) if negated else (pos_hits, neg_hits + 1)
    if hits == 0:
        return 0.0, 0.0
    score = max(-1.0, min(1.0, score / (hits + 1)))
    volume = min(1.0, hits / 3)                       # more cues -> more confident
    agreement = (abs(pos_hits - neg_hits) / hits) if hits else 0.0
    confidence = round(0.4 + 0.35 * volume + 0.25 * agreement, 3)
    return score, min(confidence, 0.99)


def extract_darija_keywords(text_orig: str, top_k: int = 6) -> list[str]:
    """Surface the Darija/Arabic content words actually driving a signal, using
    the glossary as the in-vocabulary filter (the moat asset doubles as a lexicon)."""
    glossary = taxonomy("darija_glossary")["glossary"]
    keys = set(glossary.keys())
    out, seen = [], set()
    for tok in words(text_orig):
        if tok in keys and tok not in seen:
            out.append(tok)
            seen.add(tok)
    for ar in keys:
        if ARABIC_SCRIPT.search(ar) and ar in text_orig and ar not in seen:
            out.append(ar)
            seen.add(ar)
    return out[:top_k]


def extract_entities(text_en: str, text_orig: str) -> list[tuple[str, str, str]]:
    """Return [(entity_type, canonical, surface)] — deduped per (type, canonical)."""
    found, seen = [], set()
    haystack_lower = f"{text_en}\n{text_orig}".lower()
    for etype, entries in _matchers().items():
        for canonical, surface, rx in entries:
            if (etype, canonical) in seen:
                continue
            hit = (surface in haystack_lower) if rx is None else bool(rx.search(haystack_lower))
            if hit:
                found.append((etype, canonical, surface))
                seen.add((etype, canonical))
    return found


def extract_keywords(text_en: str, top_k: int = 5) -> list[str]:
    counts = Counter(t for t in words(text_en) if len(t) > 3 and t not in STOPWORDS)
    return [w for w, _ in counts.most_common(top_k)]


def process_pending(batch_size: int = 2000) -> dict:
    """Extract signals from all translated-but-unprocessed documents."""
    stats = {"docs": 0, "signals": 0}
    with session() as sess:
        while True:
            docs = sess.execute(
                select(Document)
                .where(Document.nlp_done.is_(False), Document.english_text.is_not(None))
                .limit(batch_size)
            ).scalars().all()
            if not docs:
                break
            for doc in docs:
                if doc.original_lang in ("ary", "ar", "mixed"):
                    # Darija/Arabic -> unified engine: local HF model when
                    # installed, else the hosted LLM when a key is set, else the
                    # rule classifier (offline resilience). The engine handles
                    # sarcasm, negation, code-switch and may return aspects.
                    from .darija_llm import classify as _darija_classify
                    dr = _darija_classify(doc.original_text)
                    sentiment, sent_conf, label = dr.score, dr.confidence, dr.label
                    aspects = list(dr.aspects or [])
                    doc.sentiment_engine = dr.engine
                else:
                    sentiment, sent_conf = doc_sentiment(doc.english_text, doc.original_text)
                    label = ("positive" if sentiment > 0.15 else
                             "negative" if sentiment < -0.15 else "neutral")
                    aspects = []
                    doc.sentiment_engine = "lexicon"
                # The aspect rollup ("complaints: sizing, delivery…") should
                # populate for EVERY review, offline too — not only under the
                # LLM. Backfill with the deterministic multilingual extractor
                # whenever the engine didn't already supply aspects.
                if doc.is_comment and not aspects:
                    from .darija_aspects import extract_aspects
                    aspects = extract_aspects(
                        f"{doc.original_text} {doc.english_text or ''}", sentiment)
                doc.sentiment_aspects = _json.dumps(aspects) if aspects else None
                doc.sentiment = sentiment
                doc.sentiment_confidence = sent_conf
                doc.sentiment_label = label
                rows = []
                for etype, canonical, surface in extract_entities(doc.english_text, doc.original_text):
                    rows.append(Signal(doc_id=doc.doc_id, entity_type=etype, canonical=canonical,
                                       surface=surface, sentiment=sentiment, ts=doc.published_at,
                                       geo_country=doc.geo_country, source_type=doc.source_type))
                for tag in set(extract_hashtags(doc.original_text)):
                    rows.append(Signal(doc_id=doc.doc_id, entity_type="hashtag",
                                       canonical=f"hashtag.{tag}", surface=f"#{tag}",
                                       sentiment=sentiment, ts=doc.published_at,
                                       geo_country=doc.geo_country, source_type=doc.source_type))
                    # compound hashtags often carry taxonomy terms: #quietluxuryoutfits
                    seg = segment_hashtag(tag)
                    if seg != tag:
                        for etype, canonical, surface in extract_entities(seg, ""):
                            if not any(r.canonical == canonical for r in rows):
                                rows.append(Signal(doc_id=doc.doc_id, entity_type=etype,
                                                   canonical=canonical, surface=f"#{tag}",
                                                   sentiment=sentiment, ts=doc.published_at,
                                                   geo_country=doc.geo_country,
                                                   source_type=doc.source_type))
                for kw in extract_keywords(doc.english_text):
                    rows.append(Signal(doc_id=doc.doc_id, entity_type="keyword",
                                       canonical=f"keyword.{kw}", surface=kw, sentiment=sentiment,
                                       ts=doc.published_at, geo_country=doc.geo_country,
                                       source_type=doc.source_type))
                sess.add_all(rows)
                doc.nlp_done = True
                stats["docs"] += 1
                stats["signals"] += len(rows)
            sess.commit()
    log.info(f"nlp pass done: {stats}")
    return stats


def rebuild_daily_counts() -> int:
    """Recompute entity_daily_counts from signals (idempotent full rebuild).

    Production: incremental upserts / Timescale continuous aggregates. The full
    rebuild keeps the demo simple and is safe to run repeatedly.
    """
    with session() as sess:
        sess.execute(delete(EntityDailyCount))
        day_expr = func.date(Signal.ts)
        totals = dict(sess.execute(
            select(day_expr, func.count(func.distinct(Signal.doc_id))).group_by(day_expr)
        ).all())
        rows = sess.execute(
            select(day_expr, Signal.entity_type, Signal.canonical, Signal.geo_country,
                   func.count(), func.count(func.distinct(Signal.doc_id)),
                   func.avg(Signal.sentiment))
            .group_by(day_expr, Signal.entity_type, Signal.canonical, Signal.geo_country)
        ).all()
        agg: dict = defaultdict(lambda: dict(mentions=0, docs=0, sent_sum=0.0, sent_n=0))
        for day, etype, canon, geo, mentions, docs, sent in rows:
            for g in (geo, "*"):  # per-country and global rollup
                a = agg[(day, etype, canon, g)]
                a["mentions"] += mentions
                a["docs"] += docs
                if sent is not None:
                    a["sent_sum"] += sent * mentions
                    a["sent_n"] += mentions
        n = 0
        for (day, etype, canon, geo), a in agg.items():
            day_d = dt.date.fromisoformat(day) if isinstance(day, str) else day
            sess.add(EntityDailyCount(
                day=day_d, entity_type=etype, canonical=canon, geo_country=geo,
                mentions=a["mentions"], docs=a["docs"],
                sentiment_avg=(a["sent_sum"] / a["sent_n"]) if a["sent_n"] else None,
                total_docs_day=totals.get(day, 0),
            ))
            n += 1
        sess.commit()
    log.info(f"daily counts rebuilt: {n} rows")
    return n

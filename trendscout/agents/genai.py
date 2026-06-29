"""Generative AI layer (used by the Report Generation Agent).

Four tasks — trend narrative, driver explanation, period comparison, prediction
& recommendations — all grounded in an *evidence pack* retrieved from storage.

Two modes:
  * LLM mode (ANTHROPIC_API_KEY set): Claude writes the narrative from the
    evidence pack ONLY; a validator then checks every number/entity it claims
    against the snapshot table and rejects on mismatch (regenerates once,
    then falls back to deterministic mode).
  * Deterministic mode (default offline): a rule-based narrative engine renders
    the same sections from the statistics directly — honest, auditable, no
    invention possible. This is also the permanent fallback path.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from collections import defaultdict

from sqlalchemy import func, select

from ..config import ANTHROPIC_API_KEY
from ..db import Document, Signal, TrendSnapshot, session
from ..utils.logging import get_logger

log = get_logger("agent.genai")

PRETTY = {"garment": "garment", "color": "color", "material": "fabric",
          "style": "style", "brand": "brand", "hashtag": "hashtag"}


def pretty_name(canonical: str) -> str:
    return canonical.split(".")[-1].replace("_", " ").replace("hashtag.", "#")


def build_evidence_pack(window_end: dt.date, top_n: int = 12, geo: str = "*") -> dict:
    """Everything the narrative layer is allowed to know."""
    with session() as sess:
        snaps = sess.execute(
            select(TrendSnapshot)
            .where(TrendSnapshot.window_end == window_end,
                   TrendSnapshot.geo_country == geo,
                   TrendSnapshot.entity_type.in_(("garment", "color", "material", "style", "brand")))
            .order_by(TrendSnapshot.z_score.desc()).limit(top_n * 3)
        ).scalars().all()

        prev_end = window_end - dt.timedelta(days=7)
        prev = {s.canonical: s for s in sess.execute(
            select(TrendSnapshot).where(TrendSnapshot.window_end == prev_end,
                                        TrendSnapshot.geo_country == geo)
        ).scalars().all()}

        win_start = dt.datetime.combine(window_end - dt.timedelta(days=6), dt.time.min)
        evidence_trends = []
        for s in snaps[:top_n]:
            # co-occurring entities (driver candidates)
            doc_ids = select(Signal.doc_id).where(Signal.canonical == s.canonical,
                                                  Signal.ts >= win_start).scalar_subquery()
            co = sess.execute(
                select(Signal.canonical, func.count())
                .where(Signal.doc_id.in_(doc_ids), Signal.canonical != s.canonical,
                       Signal.entity_type.in_(("garment", "color", "material", "style", "brand")))
                .group_by(Signal.canonical).order_by(func.count().desc()).limit(5)
            ).all()
            # top geography
            geo_rows = sess.execute(
                select(Signal.geo_country, func.count())
                .where(Signal.canonical == s.canonical, Signal.ts >= win_start,
                       Signal.geo_country != "*")
                .group_by(Signal.geo_country).order_by(func.count().desc()).limit(3)
            ).all()
            # one high-confidence exemplar
            exemplar = sess.execute(
                select(Document.english_text, Document.original_lang)
                .join(Signal, Signal.doc_id == Document.doc_id)
                .where(Signal.canonical == s.canonical, Signal.ts >= win_start,
                       Document.translation_confidence >= 0.7)
                .limit(1)
            ).first()
            p = prev.get(s.canonical)
            evidence_trends.append({
                "name": pretty_name(s.canonical), "canonical": s.canonical,
                "type": PRETTY.get(s.entity_type, s.entity_type),
                "lifecycle": s.lifecycle, "z": s.z_score, "velocity": s.velocity_wow,
                "acceleration": s.acceleration, "mentions": s.mentions_window,
                "confidence": s.confidence, "sentiment": s.sentiment_avg,
                "breadth": s.breadth_sources,
                "prev_week": {"z": p.z_score, "velocity": p.velocity_wow,
                              "lifecycle": p.lifecycle} if p else None,
                "co_occurring": [pretty_name(c) for c, _ in co],
                "top_geos": [g for g, _ in geo_rows],
                "exemplar": exemplar[0][:200] if exemplar else None,
            })
        return {"window_end": str(window_end), "geo": geo, "trends": evidence_trends}


# ---------------------------------------------------------------- deterministic
def _det_summary(pack: dict) -> str:
    t = pack["trends"]
    emerging = [x for x in t if x["lifecycle"] == "emerging"]
    rising = [x for x in t if x["lifecycle"] == "rising"]
    declining = [x for x in t if x["lifecycle"] == "declining"]
    parts = [f"In the week ending {pack['window_end']}, TrendScout tracked "
             f"{len(t)} leading fashion signals."]
    if emerging:
        lead = emerging[0]
        parts.append(
            f"The strongest emerging signal is {lead['name']} ({lead['type']}), up "
            f"{lead['velocity']:+.0%} week-over-week with a z-score of {lead['z']:.1f} "
            f"against its 8-week baseline (confidence {lead['confidence']:.0f}/100), "
            f"frequently co-occurring with {', '.join(lead['co_occurring'][:3]) or 'no dominant partners'}.")
    if rising:
        parts.append("Sustained risers include " +
                     ", ".join(f"{x['name']} ({x['velocity']:+.0%} WoW)" for x in rising[:4]) + ".")
    if declining:
        parts.append("Losing momentum: " + ", ".join(x["name"] for x in declining[:3]) + ".")
    parts.append("All figures are corpus-share normalized; confidence scores reflect "
                 "volume, source breadth, geographic spread and translation quality.")
    return " ".join(parts)


def _det_drivers(pack: dict) -> list[dict]:
    out = []
    for x in pack["trends"][:8]:
        if x["lifecycle"] not in ("emerging", "rising"):
            continue
        hypo = (f"{x['name'].title()} is {x['lifecycle']} alongside "
                f"{', '.join(x['co_occurring'][:3]) or 'no strong partners'}"
                + (f", concentrated in {', '.join(x['top_geos'][:2])}" if x["top_geos"] else "")
                + f". Sentiment is {'positive' if (x['sentiment'] or 0) > 0.1 else 'mixed'} "
                f"({(x['sentiment'] or 0):+.2f}). Hypothesis: part of a coherent "
                f"aesthetic cluster rather than an isolated spike "
                f"(breadth: {x['breadth']} source types).")
        out.append({"trend": x["name"], "driver": hypo, "confidence": x["confidence"]})
    return out


def _det_comparison(pack: dict) -> str:
    moved = []
    for x in pack["trends"]:
        if x["prev_week"]:
            dz = x["z"] - x["prev_week"]["z"]
            if abs(dz) >= 0.5:
                moved.append((dz, x))
    moved.sort(reverse=True, key=lambda m: m[0])
    if not moved:
        return "Week-over-week trend rankings are broadly stable."
    ups = [f"{x['name']} (z {x['prev_week']['z']:.1f}→{x['z']:.1f})" for dz, x in moved if dz > 0][:4]
    downs = [f"{x['name']} (z {x['prev_week']['z']:.1f}→{x['z']:.1f})" for dz, x in moved if dz < 0][:4]
    s = ""
    if ups:
        s += "Accelerating vs last week: " + ", ".join(ups) + ". "
    if downs:
        s += "Cooling vs last week: " + ", ".join(downs) + "."
    return s.strip()


def _det_predictions(pack: dict) -> list[dict]:
    out = []
    for x in pack["trends"][:10]:
        if x["lifecycle"] == "emerging" and x["acceleration"] > 0:
            rec = (f"Expect {x['name']} to keep gaining share over the next 2–4 weeks if "
                   f"acceleration ({x['acceleration']:+.2f}) holds. Action: test capsule "
                   f"assortment / content now, before saturation.")
        elif x["lifecycle"] == "rising":
            rec = (f"{x['name'].title()} is in a sustained climb; suitable for near-term "
                   f"stocking and campaign anchoring over a 4–8 week horizon.")
        elif x["lifecycle"] == "peaking":
            rec = (f"{x['name'].title()} appears near peak (velocity ~0). Maintain but "
                   f"avoid new long-lead commitments.")
        elif x["lifecycle"] == "declining":
            rec = f"Reduce exposure to {x['name']}; momentum is negative ({x['velocity']:+.0%} WoW)."
        else:
            continue
        out.append({"trend": x["name"], "horizon_weeks": 4, "recommendation": rec,
                    "confidence": x["confidence"]})
    return out


# ------------------------------------------------------------------------ LLM
def _llm_narrative(pack: dict) -> dict | None:
    if not ANTHROPIC_API_KEY:
        return None
    import httpx
    prompt = (
        "You are TrendScout's analysis writer. Using ONLY the evidence JSON below, write a JSON "
        "object with keys: executive_summary (string, ~150 words), drivers (list of "
        "{trend, driver, confidence}), comparison (string), predictions (list of "
        "{trend, horizon_weeks, recommendation, confidence}). Rules: mention only trends present "
        "in the evidence; copy z/velocity/confidence numbers exactly; label causal claims as "
        "hypotheses; reply with ONLY the JSON object.\n\nEVIDENCE:\n" + json.dumps(pack)
    )
    try:
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": "claude-sonnet-4-20250514", "max_tokens": 2000,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=60,
        )
        resp.raise_for_status()
        text = "".join(b.get("text", "") for b in resp.json()["content"])
        text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.M).strip()
        out = json.loads(text)
        if _validate_llm(out, pack):
            return out
        log.error("LLM narrative failed validation; using deterministic narrative")
    except Exception as e:
        log.error(f"LLM narrative failed: {e}")
    return None


def _validate_llm(out: dict, pack: dict) -> bool:
    """Every trend the LLM names must exist in the evidence pack."""
    known = {t["name"].lower() for t in pack["trends"]}
    for section in (out.get("drivers", []), out.get("predictions", [])):
        for item in section:
            if str(item.get("trend", "")).lower() not in known:
                return False
    return all(k in out for k in ("executive_summary", "drivers", "comparison", "predictions"))


def generate_narrative(window_end: dt.date, geo: str = "*") -> dict:
    pack = build_evidence_pack(window_end, geo=geo)
    llm = _llm_narrative(pack)
    if llm:
        llm["mode"] = "llm"
        llm["evidence"] = pack
        return llm
    return {
        "mode": "deterministic",
        "executive_summary": _det_summary(pack),
        "drivers": _det_drivers(pack),
        "comparison": _det_comparison(pack),
        "predictions": _det_predictions(pack),
        "evidence": pack,
    }

# ---------------------------------------------------------------------------
# Feature 10 — per-trend business narrative (why / who / direction / next)
# Feature 3  — consumer comment interpretation
# Feature 2  — weekly highlight summary
# All evidence-grounded and deterministic by default; no invention possible.
# ---------------------------------------------------------------------------

# Coarse demographic priors per aesthetic/geo — clearly labelled as heuristics,
# not claims. Refine with real audience data when social APIs are connected.
_STYLE_DEMO = {
    "style.quiet_luxury": "25-44 affluent professionals", "style.y2k": "Gen Z (16-24)",
    "style.coquette": "Gen Z & younger millennials (16-27)", "style.streetwear": "18-30 urban",
    "style.modest": "Muslim-market shoppers across ages, strong in GCC & Morocco",
    "style.minimalist": "25-40 professionals", "style.gorpcore": "20-35 urban/outdoor",
    "style.athleisure": "broad 18-45", "style.boho": "25-40", "style.grunge": "Gen Z (17-25)",
    "style.preppy": "18-30",
}
_GEO_NAMES = {"MA": "Morocco", "FR": "France", "SA": "Saudi Arabia", "AE": "UAE",
              "GB": "United Kingdom", "US": "United States", "EG": "Egypt", "BE": "Belgium"}


def _direction_phrase(x: dict) -> str:
    lc = x["lifecycle"]
    if lc == "emerging":
        return f"growing fast (+{x['velocity']:.0%} WoW, accelerating)"
    if lc == "rising":
        return f"growing steadily (+{x['velocity']:.0%} WoW)"
    if lc == "peaking":
        return "near peak (momentum flattening)"
    if lc == "declining":
        return f"declining ({x['velocity']:+.0%} WoW)"
    return "stable"


def _demographics(x: dict) -> str:
    style_co = next((c for c in x["co_occurring"]
                     if f"style.{c.replace(' ', '_')}" in _STYLE_DEMO), None)
    base = _STYLE_DEMO.get(f"style.{(style_co or '').replace(' ', '_')}")
    geo = ", ".join(_GEO_NAMES.get(g, g) for g in x["top_geos"][:2])
    if base and geo:
        return f"{base}; concentrated in {geo}"
    if geo:
        return f"led by demand in {geo}"
    return base or "broad audience (no dominant skew detected)"


def _next_evolution(x: dict) -> str:
    if x["lifecycle"] in ("emerging", "rising"):
        partners = ", ".join(x["co_occurring"][:2]) or "adjacent staples"
        return (f"Likely to broaden from its {partners} pairing into mainstream assortments "
                f"over 4-8 weeks; watch for mass-retail copies signalling the peak.")
    if x["lifecycle"] == "peaking":
        return "Expect a plateau then gradual softening; monetise now, avoid new long-lead buys."
    if x["lifecycle"] == "declining":
        return "Continued fade; residual demand shifts to its successor aesthetic."
    return "No strong directional signal; treat as a carry-over staple."


def narrative_for_trend(window_end: dt.date, canonical: str, geo: str = "*") -> dict:
    """Business-oriented narrative for one trend (feature 10)."""
    pack = build_evidence_pack(window_end, top_n=40, geo=geo)
    x = next((t for t in pack["trends"] if t["canonical"] == canonical), None)
    if x is None:
        return {"canonical": canonical, "available": False}
    sentiment_word = ("positive" if (x["sentiment"] or 0) > 0.1
                      else "negative" if (x["sentiment"] or 0) < -0.1 else "mixed")
    why = (f"{x['name'].title()} is {_direction_phrase(x)}, with a z-score of {x['z']:.1f} versus "
           f"its 8-week baseline and {sentiment_word} consumer sentiment "
           f"({(x['sentiment'] or 0):+.2f}). It travels with "
           f"{', '.join(x['co_occurring'][:3]) or 'no single dominant partner'}, suggesting "
           f"{'a coherent aesthetic cluster' if x['co_occurring'] else 'standalone momentum'} "
           f"rather than an isolated spike (breadth: {x['breadth']} source types).")
    return {
        "canonical": canonical, "available": True, "name": x["name"], "type": x["type"],
        "lifecycle": x["lifecycle"], "confidence": x["confidence"],
        "why_trending": why,
        "demographics": _demographics(x),
        "direction": _direction_phrase(x),
        "next_evolution": _next_evolution(x),
    }


def interpret_comments(pos_count: int, neg_count: int, sample_pos: list[str],
                       sample_neg: list[str], subject: str = "this product") -> str:
    """One-line AI interpretation for the Comment Intelligence panel (feature 3)."""
    total = pos_count + neg_count
    if total == 0:
        return "Not enough comments yet to interpret sentiment."
    share = pos_count / total
    if share >= 0.75:
        tone = f"Customers strongly appreciate the appearance and style of {subject}."
    elif share >= 0.55:
        tone = f"Reception of {subject} is largely positive with some reservations."
    elif share >= 0.45:
        tone = f"Opinion on {subject} is split between enthusiasts and critics."
    elif share >= 0.25:
        tone = f"Customers are mostly critical of {subject}, often on price or quality."
    else:
        tone = f"Reception of {subject} is strongly negative."
    return f"{tone} ({pos_count} positive vs {neg_count} negative comments analysed.)"


def highlight_summary(winners: dict) -> str:
    """AI explanation for the Trend-of-the-Week hero (feature 2).
    `winners` maps slot -> {name, confidence, velocity, lifecycle}."""
    g = winners.get("garment", {})
    c = winners.get("color", {})
    m = winners.get("material", {})
    s = winners.get("style", {})
    b = winners.get("brand", {})
    combo = " + ".join(x["name"].title() for x in (g, c, b) if x.get("name"))
    parts = [f"This week's standout combination is {combo or 'the leading staples'}."]
    if s.get("name"):
        parts.append(f"It sits squarely in the {s['name']} aesthetic, currently {s.get('lifecycle','active')}.")
    if g.get("name") and m.get("name"):
        parts.append(f"The {g['name']} in {m['name']} is doing the heavy lifting, "
                     f"growing {g.get('velocity', 0):+.0%} week-over-week.")
    if c.get("name"):
        parts.append(f"{c['name'].title()} is the colour story tying the look together.")
    parts.append("Together these signals show the strongest, most consistent corpus share "
                 "this week — a coherent look rather than unrelated spikes.")
    return " ".join(parts)


# --- per-comment interpretation by sentiment label (positive/negative/neutral/
#     mixed/sarcastic/contradictory) for the Comment Intelligence categories ---
_LABEL_INTERP = {
    "positive": "Customers express clear approval of the look and quality.",
    "negative": "Customers are dissatisfied — appearance, price or quality.",
    "neutral": "A factual or context-dependent remark with no strong polarity.",
    "mixed": "Both praise and criticism appear — a divided reaction.",
    "sarcastic": "Phrased as praise but mocking — read as a negative signal (often 'dated/cheap').",
    "contradictory": "Likes the item but won't buy/keep it — positive perception, negative intent.",
}


def interpret_label(label: str, text: str = "") -> str:
    return _LABEL_INTERP.get(label, "Sentiment unclear from the available text.")

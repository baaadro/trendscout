"""Dashboard Agent — FastAPI backend + single-page fashion-intelligence frontend.

Run:  python -m trendscout dashboard   (serves http://localhost:8000)

Endpoints
  Core
    GET /api/overview                      headline stats + lifecycle buckets
    GET /api/trends?type=&lifecycle=&q=&geo=&window=   filtered trend table
    GET /api/timeseries?canonical=&days=   share series for charts
    GET /api/compare?canonical=&w1=&w2=    two-window snapshot diff
    GET /api/search?q=                     raw multilingual post/comment search
  Visual & intelligence (new)
    GET /api/highlight                     Trend of the Week (winners + images + AI summary)
    GET /api/gallery?type=&limit=          trends with representative product images
    GET /api/images?canonical=             images for one trend (carousel)
    GET /api/comments?limit=               consumer comment intelligence (sentiment)
    GET /api/spotlight                     Moroccan / Darija trend spotlight
    GET /api/narrative?canonical=          per-trend business narrative (why/who/dir/next)
    GET /api/attribution?canonical=        source / mentions / products / comments counts
    GET /api/report.pdf                    executive visual PDF (generated on demand)
  Realtime
    WS  /ws                                pushes 'trends.updated'
"""
from __future__ import annotations

import datetime as dt
import json as _json


def _jloads(raw):
    try:
        v = _json.loads(raw) if raw else []
        return v if isinstance(v, list) else []
    except Exception:
        return []

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import desc, func, or_, select

from ..config import DASHBOARD_STATIC, as_of_date
from ..db import Document, EntityDailyCount, Signal, TrendSnapshot, init_db, session
from ..utils.logging import get_logger
from .genai import (highlight_summary, interpret_comments, interpret_label,
                    narrative_for_trend, pretty_name)

log = get_logger("agent.dashboard")
app = FastAPI(title="TrendScout — Fashion Trend Intelligence", version="0.2.0")

# Serve bundled trend imagery (curated demo visuals, one per category) at /img/*
_IMG_DIR = DASHBOARD_STATIC / "img"
if _IMG_DIR.exists():
    app.mount("/img", StaticFiles(directory=str(_IMG_DIR)), name="img")

# Curated demo image per trend category. Keyed by tokens found in a trend's
# canonical / surface name; first match wins. Files live in dashboard_static/img/trends/.
_TREND_IMG = [
    (("leatherjacket", "leather_jacket", "leather jacket", "biker"), "leatherjacket"),
    (("kneeboot", "knee_boot", "knee boot", "knee-high", "kneehigh"), "kneeboots"),
    (("cherry", "red"), "cherry"),
    (("butter", "yellow", "lemon", "lime"), "butter"),
    (("leather",), "leather"),
    (("satin", "silk", "silky"), "satin"),
    (("sheer", "mesh", "organza", "tulle"), "sheer"),
    (("grunge",), "grunge"),
    (("streetwear", "street", "utility", "cargo"), "streetwear"),
    (("slip",), "slip"),
    (("maxi", "gown"), "maxi"),
    (("ballet", "ballerina", "flats", "coquette"), "ballet"),
]
# sensible fallbacks by entity type when no keyword matches
_TREND_IMG_FALLBACK = {"color": "cherry", "material": "satin", "garment": "maxi",
                       "style": "streetwear", "brand": "leatherjacket"}


def _trend_image(canonical: str, etype: str = "", name: str = "") -> str | None:
    """Return the served URL of the curated image for this trend's category."""
    blob = f"{canonical} {name}".lower().replace(".", " ").replace("-", " ")
    for tokens, key in _TREND_IMG:
        if any(t in blob for t in tokens):
            return f"/img/trends/{key}.jpg"
    key = _TREND_IMG_FALLBACK.get(etype)
    return f"/img/trends/{key}.jpg" if key else None

_ws_clients: set[WebSocket] = set()


def _latest_window(sess):
    return sess.execute(select(func.max(TrendSnapshot.window_end))).scalar()


def _window_start(window_end: dt.date) -> dt.datetime:
    return dt.datetime.combine(window_end - dt.timedelta(days=6), dt.time.min)


def _comment_window_start() -> dt.datetime:
    """Comment intelligence is NOT a 7-day trend window. Real scraped reviews are
    often dated weeks or months back, so the Comment Intelligence and Darija
    Spotlight panels use a generous lookback (report.comment_lookback_days,
    default 365) — otherwise live reviews would be classified but never shown."""
    from ..config import settings
    days = int((settings().get("report", {}) or {}).get("comment_lookback_days", 365))
    return dt.datetime.combine(as_of_date() - dt.timedelta(days=days), dt.time.min)


def _images_for(sess, canonical: str, win_start: dt.datetime, limit: int = 12) -> list[dict]:
    """Representative product images whose documents contributed this trend's signals."""
    doc_ids = select(Signal.doc_id).where(
        Signal.canonical == canonical, Signal.ts >= win_start).scalar_subquery()
    rows = sess.execute(
        select(Document.image_url, Document.product_title, Document.price,
               Document.currency, Document.source_id, Document.url)
        .where(Document.doc_id.in_(doc_ids), Document.image_url.is_not(None))
        .group_by(Document.image_url).limit(limit)
    ).all()
    out = []
    for r in rows:
        img = r[0]
        src_url = None
        if img and "Special:FilePath/" in img:
            fn = img.split("Special:FilePath/")[-1].split("?")[0]
            src_url = f"https://commons.wikimedia.org/wiki/File:{fn}"
        out.append({"image_url": img, "product_title": r[1], "price": r[2],
                    "currency": r[3], "source": r[4], "url": r[5], "source_url": src_url})
    return out


def _attribution(sess, canonical: str, win_start: dt.datetime) -> dict:
    mentions = sess.execute(select(func.count()).select_from(Signal).where(
        Signal.canonical == canonical, Signal.ts >= win_start)).scalar() or 0
    doc_ids = select(Signal.doc_id).where(
        Signal.canonical == canonical, Signal.ts >= win_start).scalar_subquery()
    products = sess.execute(select(func.count(func.distinct(Document.url))).where(
        Document.doc_id.in_(doc_ids), Document.image_url.is_not(None))).scalar() or 0
    comments = sess.execute(select(func.count()).select_from(Document).where(
        Document.doc_id.in_(doc_ids), Document.is_comment.is_(True))).scalar() or 0
    src_ids = [s for (s,) in sess.execute(
        select(Document.source_id).where(Document.doc_id.in_(doc_ids))
        .group_by(Document.source_id)).all()]
    return {"mentions": mentions, "products": products, "comments": comments,
            "sources": src_ids}


@app.get("/")
def index():
    return FileResponse(DASHBOARD_STATIC / "index.html")


@app.get("/api/overview")
def overview():
    with session() as sess:
        w = _latest_window(sess)
        docs = sess.execute(select(func.count()).select_from(Document)).scalar()
        products = sess.execute(select(func.count()).select_from(Document)
                                .where(Document.image_url.is_not(None))).scalar()
        comments = sess.execute(select(func.count()).select_from(Document)
                                .where(Document.is_comment.is_(True))).scalar()
        langs = dict(sess.execute(
            select(Document.original_lang, func.count()).group_by(Document.original_lang)).all())
        buckets = dict(sess.execute(
            select(TrendSnapshot.lifecycle, func.count())
            .where(TrendSnapshot.window_end == w, TrendSnapshot.geo_country == "*",
                   TrendSnapshot.entity_type != "keyword")
            .group_by(TrendSnapshot.lifecycle)).all())
        from .darija_llm import active_engine
        engine, eng_detail = active_engine()
        return {"window_end": str(w), "documents": docs, "products": products,
                "comments": comments, "languages": langs, "lifecycle_buckets": buckets,
                "darija_engine": engine, "darija_engine_detail": eng_detail}


@app.get("/api/trends")
def trends(type: str = "", lifecycle: str = "", q: str = "", geo: str = "*",
           window: str = "", limit: int = 40):
    with session() as sess:
        w = dt.date.fromisoformat(window) if window else _latest_window(sess)
        query = (select(TrendSnapshot)
                 .where(TrendSnapshot.window_end == w, TrendSnapshot.geo_country == geo,
                        TrendSnapshot.entity_type != "keyword")
                 .order_by(desc(TrendSnapshot.z_score)).limit(limit))
        if type:
            query = query.where(TrendSnapshot.entity_type == type)
        if lifecycle:
            query = query.where(TrendSnapshot.lifecycle == lifecycle)
        if q:
            query = query.where(TrendSnapshot.canonical.like(f"%{q.lower().replace(' ', '_')}%")
                                | TrendSnapshot.canonical.like(f"%{q.lower()}%"))
        rows = sess.execute(query).scalars().all()
        return [{"name": pretty_name(s.canonical), "canonical": s.canonical,
                 "type": s.entity_type, "lifecycle": s.lifecycle, "z": s.z_score,
                 "velocity": s.velocity_wow, "mentions": s.mentions_window,
                 "sentiment": s.sentiment_avg, "confidence": s.confidence} for s in rows]


@app.get("/api/timeseries")
def timeseries(canonical: str, days: int = 90, geo: str = "*"):
    end = as_of_date()
    start = end - dt.timedelta(days=days)
    with session() as sess:
        rows = sess.execute(
            select(EntityDailyCount)
            .where(EntityDailyCount.canonical == canonical,
                   EntityDailyCount.geo_country == geo, EntityDailyCount.day >= start)
            .order_by(EntityDailyCount.day)).scalars().all()
        # Build a CONTINUOUS daily series: one point per day across the whole
        # window, filling missing days with 0. Without this, an entity with gaps
        # produces a short list that gets plotted against another series' full
        # axis and the line stops partway across the chart.
        by_day = {r.day: r for r in rows}
        points, d = [], start
        while d <= end:
            r = by_day.get(d)
            if r and r.total_docs_day:
                points.append({"day": str(d),
                               "share": round(100 * r.mentions / r.total_docs_day, 3),
                               "mentions": r.mentions, "sentiment": r.sentiment_avg})
            else:
                points.append({"day": str(d), "share": 0, "mentions": 0, "sentiment": None})
            d += dt.timedelta(days=1)
        return {"canonical": canonical, "name": pretty_name(canonical), "points": points}


@app.get("/api/compare")
def compare(canonical: str, w1: str, w2: str, geo: str = "*"):
    with session() as sess:
        out = {}
        for key, w in (("a", w1), ("b", w2)):
            s = sess.execute(select(TrendSnapshot).where(
                TrendSnapshot.canonical == canonical, TrendSnapshot.geo_country == geo,
                TrendSnapshot.window_end == dt.date.fromisoformat(w))).scalar()
            out[key] = None if s is None else {
                "window": w, "z": s.z_score, "velocity": s.velocity_wow,
                "lifecycle": s.lifecycle, "mentions": s.mentions_window,
                "confidence": s.confidence}
        return out


@app.get("/api/search")
def search(q: str, limit: int = 20):
    with session() as sess:
        rows = sess.execute(
            select(Document)
            .where(or_(Document.english_text.like(f"%{q}%"),
                       Document.original_text.like(f"%{q}%")))
            .order_by(desc(Document.published_at)).limit(limit)).scalars().all()
        return [{"doc_id": d.doc_id, "published_at": str(d.published_at),
                 "lang": d.original_lang, "source": d.source_id, "geo": d.geo_country,
                 "original": d.original_text[:240], "english": (d.english_text or "")[:240],
                 "translation_confidence": d.translation_confidence,
                 "is_comment": d.is_comment} for d in rows]


# ----------------------------------------------------------------- highlight
@app.get("/api/highlight")
def highlight():
    """Trend of the Week: top winner per slot, hero images, AI explanation."""
    with session() as sess:
        w = _latest_window(sess)
        if not w:
            return {"available": False}
        win_start = _window_start(w)
        winners, hero_images = {}, []
        for slot in ("garment", "color", "material", "style", "brand"):
            s = sess.execute(
                select(TrendSnapshot)
                .where(TrendSnapshot.window_end == w, TrendSnapshot.geo_country == "*",
                       TrendSnapshot.entity_type == slot)
                .order_by(desc(TrendSnapshot.mentions_window)).limit(1)).scalar()
            if s:
                winners[slot] = {"name": pretty_name(s.canonical), "canonical": s.canonical,
                                 "confidence": s.confidence, "velocity": s.velocity_wow,
                                 "lifecycle": s.lifecycle, "mentions": s.mentions_window}
                if slot in ("garment", "color", "style", "material"):
                    ci = _trend_image(s.canonical, slot, pretty_name(s.canonical))
                    if ci:
                        hero_images.append({"image_url": ci, "product_title": pretty_name(s.canonical),
                                            "price": None, "currency": None, "source": "curated",
                                            "url": None, "source_url": None})
        seen, images = set(), []
        for im in hero_images:
            if im["image_url"] and im["image_url"] not in seen:
                seen.add(im["image_url"])
                images.append(im)
        confidence = round(sum(x["confidence"] for x in winners.values()) / max(len(winners), 1), 1)
        return {"available": True, "window_end": str(w), "winners": winners,
                "confidence": confidence, "summary": highlight_summary(winners),
                "images": images[:10]}


# ------------------------------------------------------------------- gallery
@app.get("/api/gallery")
def gallery(type: str = "", limit: int = 12):
    """Top trends with representative images, score, growth and attribution."""
    with session() as sess:
        w = _latest_window(sess)
        if not w:
            return []
        win_start = _window_start(w)
        q = (select(TrendSnapshot)
             .where(TrendSnapshot.window_end == w, TrendSnapshot.geo_country == "*",
                    TrendSnapshot.entity_type.in_(("garment", "color", "material", "style", "brand")))
             .order_by(desc(TrendSnapshot.z_score)).limit(limit * 3))
        if type:
            q = q.where(TrendSnapshot.entity_type == type)
        out = []
        for s in sess.execute(q).scalars().all():
            name = pretty_name(s.canonical)
            cat_img = _trend_image(s.canonical, s.entity_type, name)
            if cat_img:
                images = [{"image_url": cat_img, "product_title": name, "price": None,
                           "currency": None, "source": "curated", "url": None,
                           "source_url": None}]
            else:
                images = _images_for(sess, s.canonical, win_start, limit=8)
            if not images:
                continue
            out.append({"name": name, "canonical": s.canonical,
                        "type": s.entity_type, "lifecycle": s.lifecycle,
                        "score": s.confidence, "z": s.z_score, "growth": s.velocity_wow,
                        "sentiment": s.sentiment_avg, "images": images,
                        "attribution": _attribution(sess, s.canonical, win_start)})
            if len(out) >= limit:
                break
        return out


@app.get("/api/images")
def images(canonical: str, limit: int = 20):
    with session() as sess:
        w = _latest_window(sess)
        return _images_for(sess, canonical, _window_start(w), limit=limit) if w else []


# ------------------------------------------------------------------ comments
_PLATFORM = {"jumia": "Jumia Morocco", "marjane": "Marjane Mall", "avito": "Avito",
             "instagram": "Instagram", "facebook": "Facebook", "zara": "Zara",
             "hm": "H&M", "asos": "ASOS", "wikimedia": "Wikimedia Commons",
             "demo_seed": "synthetic demo"}


def _platform_of(d) -> str:
    key = (d.source_id or "").lower()
    for k, v in _PLATFORM.items():
        if k in key or k in (d.url or "").lower():
            return v
    return d.source_id or "unknown"


@app.get("/api/comments")
def comments(limit: int = 8):
    """Consumer Comment Intelligence, bucketed by the advanced sentiment label.
    Categories: positive | negative | sarcastic | controversial | mixed.
    Each comment carries its source platform, detected language, label,
    confidence and an AI interpretation. Populated from REAL scraped comments;
    empty until a real source (e.g. Jumia/Avito) is enabled."""
    with session() as sess:
        win_start = _comment_window_start()
        base = (select(Document)
                .where(Document.is_comment.is_(True), Document.sentiment_label.is_not(None),
                       Document.published_at >= win_start))

        def serialize(d):
            return {"original": d.original_text, "english": d.english_text,
                    "source": _platform_of(d), "lang": d.original_lang,
                    "label": d.sentiment_label, "sentiment": d.sentiment,
                    "confidence_pct": round((d.sentiment_confidence or 0) * 100),
                    "aspects": _jloads(d.sentiment_aspects), "engine": d.sentiment_engine,
                    "interpretation": interpret_label(d.sentiment_label, d.original_text)}

        def bucket(label, order_neg=False):
            # The demo emits each sample review across many products, so without
            # de-duplication the same text floats to the top repeatedly. Pull a
            # wide candidate set, then keep only the first occurrence of each
            # distinct comment text, up to `limit`.
            q = base.where(Document.sentiment_label == label)
            q = q.order_by(Document.sentiment if order_neg else desc(Document.sentiment),
                           desc(Document.sentiment_confidence)).limit(limit * 20)
            out, seen = [], set()
            for d in sess.execute(q).scalars().all():
                key = (d.original_text or "").strip()
                if not key or key in seen:
                    continue
                seen.add(key)
                out.append(serialize(d))
                if len(out) >= limit:
                    break
            return out

        categories = {
            "positive": bucket("positive"),
            "negative": bucket("negative", order_neg=True),
            "sarcastic": bucket("sarcastic", order_neg=True),
            "controversial": bucket("contradictory"),   # contradictory = controversial intent
            "mixed": bucket("mixed"),
        }
        totals = dict(sess.execute(
            select(Document.sentiment_label, func.count())
            .where(Document.is_comment.is_(True), Document.sentiment_label.is_not(None),
                   Document.published_at >= win_start)
            .group_by(Document.sentiment_label)).all())

        prod = sess.execute(
            select(Document.parent_url, func.count(), func.avg(Document.sentiment))
            .where(Document.is_comment.is_(True), Document.parent_url.is_not(None),
                   Document.published_at >= win_start)
            .group_by(Document.parent_url).order_by(desc(func.count())).limit(8)).all()
        products = [{"product": (u or "").split("/")[-1].split("#")[0].replace("-", " ") or u,
                     "url": u, "comments": n, "avg_sentiment": round(a or 0, 2)} for u, n, a in prod]
        brand = sess.execute(
            select(Signal.canonical, func.count(), func.avg(Signal.sentiment))
            .join(Document, Document.doc_id == Signal.doc_id)
            .where(Signal.entity_type == "brand", Document.is_comment.is_(True),
                   Signal.ts >= win_start)
            .group_by(Signal.canonical).order_by(desc(func.count())).limit(8)).all()
        brands = [{"brand": pretty_name(c), "comments": n, "avg_sentiment": round(a or 0, 2)}
                  for c, n, a in brand]

        pos_t, neg_t = totals.get("positive", 0), totals.get("negative", 0)

        # Aspect rollup — the actual product: WHAT customers praise/complain about.
        aspect_rows = sess.execute(
            select(Document.sentiment_aspects)
            .where(Document.is_comment.is_(True), Document.sentiment_aspects.is_not(None),
                   Document.published_at >= win_start)).scalars().all()
        agg: dict = {}
        for raw in aspect_rows:
            for a in _jloads(raw):
                k = a.get("aspect", "other")
                d = agg.setdefault(k, {"aspect": k, "positive": 0, "negative": 0, "neutral": 0})
                d[a.get("sentiment", "neutral")] = d.get(a.get("sentiment", "neutral"), 0) + 1
        aspect_summary = sorted(
            ({**v, "total": v["positive"] + v["negative"] + v["neutral"],
              "complaints": v["negative"]} for v in agg.values()),
            key=lambda x: x["total"], reverse=True)

        return {"categories": categories, "totals": totals,
                "aspect_summary": aspect_summary,
                "most_discussed_products": products, "most_discussed_brands": brands,
                "interpretation": interpret_comments(pos_t, neg_t, [], [], "the tracked garments")}


# ----------------------------------------------------- darija sentiment lab (eval)
@app.get("/api/darija_eval")
def darija_eval():
    """Live classifier evaluation on a LABELED Darija test set. Transparency panel
    showing how the ACTIVE engine reasons (rule classifier offline, or the LLM when
    a provider key is configured). Fixed test fixture — NOT scraped data."""
    from .darija_llm import active_engine, classify
    fixtures = [
        ("zwina bzf man3awdch nxriha", "Mixed / contradictory"),
        ("style zwin dyal 1990", "Sarcastic negative"),
        ("wakha nkoun mkheytah brejli hsen mn hadi", "Strong negative"),
        ("wa3er chwiya", "Context-dependent"),
        ("hadik haja okhra", "Positive (idiom)"),
        ("lah i3tikom se7a", "Strong positive (idiom)"),
        ("هاد الجاكيت زوين بزاف", "Positive"),
        ("ghali bzaf walakin zwin", "Mixed"),
        ("ma3jbnich 3yan", "Negative"),
        ("machi khayb", "Positive (not ugly)"),
        ("3yan bzaf ma3jbnich", "Negative"),
        ("l'livraison t3tlat o l'tissu rqiq, ghali bzaf", "Negative (aspects)"),
    ]
    out = []
    for text, expected in fixtures:
        r = classify(text)            # active engine (LLM if key set, else rule)
        out.append({"text": text, "expected": expected, "label": r.label,
                    "score": round(r.score, 2), "confidence_pct": round(r.confidence * 100),
                    "rules": r.rules, "rationale": r.rationale,
                    "aspects": r.aspects, "sarcasm": r.sarcasm, "engine": r.engine})
    engine, detail = active_engine()
    notes = {
        "hf": f"Local HuggingFace model active ({detail}). Real fine-tuned "
              "DarijaBERT sentiment + rule nuance (sarcasm/negation) + aspect extraction.",
        "llm": "LLM engine active — sarcasm, negation and aspect extraction.",
        "rule": "Offline rule engine active. Set darija.engine: hf and "
                "`pip install transformers torch` for a real local model, or "
                "darija.engine: llm with a provider key.",
    }
    return {"cases": out, "engine": engine, "engine_detail": detail,
            "note": notes.get(engine, notes["rule"])}


# ------------------------------------------------------------- darija spotlight
@app.get("/api/spotlight")
def spotlight(limit: int = 10):
    """Moroccan / Darija spotlight: trends carried by Darija content + samples."""
    with session() as sess:
        w = _latest_window(sess)
        win_start = _comment_window_start()
        ary_docs = select(Document.doc_id).where(
            Document.original_lang.in_(("ary", "ar")),
            Document.published_at >= win_start).scalar_subquery()
        rows = sess.execute(
            select(Signal.canonical, Signal.entity_type, func.count())
            .where(Signal.doc_id.in_(ary_docs),
                   Signal.entity_type.in_(("garment", "color", "style", "material")))
            .group_by(Signal.canonical).order_by(desc(func.count())).limit(limit)).all()
        trends_ = []
        for canon, etype, n in rows:
            s = sess.execute(select(TrendSnapshot).where(
                TrendSnapshot.window_end == w, TrendSnapshot.geo_country == "*",
                TrendSnapshot.canonical == canon)).scalar()
            trends_.append({"name": pretty_name(canon), "canonical": canon, "type": etype,
                            "darija_mentions": n, "lifecycle": s.lifecycle if s else "—",
                            "growth": s.velocity_wow if s else None, "from_darija": True})
        samples = sess.execute(
            select(Document).where(Document.is_comment.is_(True),
                                   Document.original_lang.in_(("ary", "ar")),
                                   Document.sentiment.is_not(None),
                                   Document.published_at >= win_start)
            .order_by(desc(Document.published_at)).limit(8 * 20)).scalars().all()
        sample_list, _seen = [], set()
        for d in samples:
            key = (d.original_text or "").strip()
            if not key or key in _seen:
                continue
            _seen.add(key)
            sample_list.append({"original": d.original_text, "english": d.english_text,
                                "lang": d.original_lang, "sentiment": d.sentiment, "mentions": 1,
                                "label": d.sentiment_label,
                                "aspects": _jloads(d.sentiment_aspects),
                                "engine": d.sentiment_engine,
                                "confidence_pct": round((d.sentiment_confidence or 0) * 100)})
            if len(sample_list) >= 8:
                break
        return {"window_end": str(w), "trends": trends_, "samples": sample_list}


# ------------------------------------------------------------------ narrative
@app.get("/api/narrative")
def narrative(canonical: str):
    with session() as sess:
        w = _latest_window(sess)
    if not w:
        return {"available": False}
    return narrative_for_trend(w, canonical)


@app.get("/api/attribution")
def attribution(canonical: str):
    with session() as sess:
        w = _latest_window(sess)
        if not w:
            return {}
        return _attribution(sess, canonical, _window_start(w))


# --------------------------------------------------------------------- report
@app.get("/api/report.pdf")
def report_pdf():
    from .reporter import generate_executive_pdf
    path = generate_executive_pdf()
    return FileResponse(path, media_type="application/pdf",
                        filename="TrendScout_Executive_Report.pdf")


# --------------------------------------------------------------------- realtime
@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    _ws_clients.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        _ws_clients.discard(websocket)


async def broadcast(event: dict):
    dead = []
    for client in _ws_clients:
        try:
            await client.send_json(event)
        except Exception:
            dead.append(client)
    for d in dead:
        _ws_clients.discard(d)


def serve(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn
    init_db()
    uvicorn.run(app, host=host, port=port, log_level="warning")
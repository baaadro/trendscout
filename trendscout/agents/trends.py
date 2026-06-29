"""Trend Detection Agent.

Operates purely on entity_daily_counts. For every entity (per geography):

  share(t)        mentions / total docs that day            (corpus-normalized)
  EMA smoothing   reduces day-of-week noise
  z-score         current-window mean share vs trailing baseline distribution
  velocity        week-over-week % change of smoothed share
  acceleration    change in velocity vs previous week
  breadth         distinct source types mentioning the entity in the window
  lifecycle       emerging | rising | peaking | declining | stable | dormant
  confidence      0-100 composite of volume, significance, breadth, geo spread,
                  and translation-confidence of the underlying documents

Writes TrendSnapshot rows (permanent history).
"""
from __future__ import annotations

import datetime as dt
import math
from collections import defaultdict

from sqlalchemy import delete, func, select

from ..config import settings, as_of_date
from ..db import Document, EntityDailyCount, Signal, TrendSnapshot, session
from ..utils.logging import get_logger

log = get_logger("agent.trends")


def _ema(series: list[float], alpha: float) -> list[float]:
    out, prev = [], None
    for x in series:
        prev = x if prev is None else alpha * x + (1 - alpha) * prev
        out.append(prev)
    return out


def _series(rows, start: dt.date, end: dt.date) -> tuple[list[float], list[int]]:
    """Dense daily (share, mentions) series across [start, end]."""
    by_day = {r.day: r for r in rows}
    shares, mentions = [], []
    day = start
    while day <= end:
        r = by_day.get(day)
        if r and r.total_docs_day:
            shares.append(r.mentions / r.total_docs_day)
            mentions.append(r.mentions)
        else:
            shares.append(0.0)
            mentions.append(0)
        day += dt.timedelta(days=1)
    return shares, mentions


def _lifecycle(z: float, velocity: float, accel: float, share_now: float,
               share_base: float, cfg: dict) -> str:
    if share_now == 0 and share_base == 0:
        return "dormant"
    if z >= cfg["z_emerging"] and velocity >= cfg["velocity_emerging"] and accel > 0:
        return "emerging"
    if velocity >= 0.10 and z > 0.5:
        return "rising"
    if z > 1.0 and abs(velocity) < 0.10:
        return "peaking"
    if velocity <= -0.15:
        return "declining"
    return "stable"


def _confidence(mentions: int, z: float, breadth: int, geo_spread: int,
                trans_conf: float) -> float:
    vol = min(1.0, math.log10(max(mentions, 1)) / 3)          # saturates ~1000 mentions
    sig = min(1.0, abs(z) / 4)
    brd = min(1.0, breadth / 4)
    geo = min(1.0, geo_spread / 5)
    score = 100 * (0.30 * vol + 0.25 * sig + 0.20 * brd + 0.10 * geo + 0.15 * trans_conf)
    return round(score, 1)


def detect(window_end: dt.date | None = None, geo: str = "*") -> dict:
    cfg = settings()["trend"]
    window_end = window_end or as_of_date()
    cur_days = cfg["current_window_days"]
    base_days = cfg["baseline_window_days"]
    cur_start = window_end - dt.timedelta(days=cur_days - 1)
    base_start = cur_start - dt.timedelta(days=base_days)
    base_end = cur_start - dt.timedelta(days=1)

    stats = {"entities": 0, "snapshots": 0}
    with session() as sess:
        sess.execute(delete(TrendSnapshot).where(
            TrendSnapshot.window_end == window_end, TrendSnapshot.geo_country == geo))

        rows = sess.execute(
            select(EntityDailyCount).where(
                EntityDailyCount.geo_country == geo,
                EntityDailyCount.day >= base_start,
                EntityDailyCount.day <= window_end,
            )
        ).scalars().all()
        by_entity: dict = defaultdict(list)
        for r in rows:
            by_entity[(r.entity_type, r.canonical)].append(r)

        # breadth + geo spread + translation confidence per entity, from signals in window
        win_start_ts = dt.datetime.combine(cur_start, dt.time.min)
        breadth_rows = sess.execute(
            select(Signal.canonical,
                   func.count(func.distinct(Signal.source_type)),
                   func.count(func.distinct(Signal.geo_country)),
                   func.avg(Document.translation_confidence))
            .join(Document, Document.doc_id == Signal.doc_id)
            .where(Signal.ts >= win_start_ts)
            .group_by(Signal.canonical)
        ).all()
        meta = {c: (b, g, t or 0.5) for c, b, g, t in breadth_rows}

        for (etype, canon), erows in by_entity.items():
            stats["entities"] += 1
            cur_shares, cur_mentions = _series(erows, cur_start, window_end)
            base_shares, _ = _series(erows, base_start, base_end)
            mentions_window = sum(cur_mentions)
            if mentions_window < cfg["min_mentions"]:
                continue

            smooth_all = _ema(base_shares + cur_shares, cfg["ema_alpha"])
            share_now = sum(cur_shares) / len(cur_shares)
            mu = sum(base_shares) / len(base_shares) if base_shares else 0.0
            var = (sum((x - mu) ** 2 for x in base_shares) / len(base_shares)) if base_shares else 0.0
            sigma = math.sqrt(var)
            z = (share_now - mu) / sigma if sigma > 1e-9 else (4.0 if share_now > mu else 0.0)

            this_week = smooth_all[-1]
            last_week = smooth_all[-8] if len(smooth_all) >= 8 else smooth_all[0]
            prev_week = smooth_all[-15] if len(smooth_all) >= 15 else smooth_all[0]
            velocity = (this_week - last_week) / last_week if last_week > 1e-9 else (1.0 if this_week > 0 else 0.0)
            vel_prev = (last_week - prev_week) / prev_week if prev_week > 1e-9 else 0.0
            accel = velocity - vel_prev

            breadth, geo_spread, trans_conf = meta.get(canon, (1, 1, 0.5))
            lifecycle = _lifecycle(z, velocity, accel, share_now, mu, cfg)
            conf = _confidence(mentions_window, z, breadth, geo_spread, trans_conf)
            sent = [r.sentiment_avg for r in erows if r.day >= cur_start and r.sentiment_avg is not None]

            sess.add(TrendSnapshot(
                window_end=window_end, entity_type=etype, canonical=canon, geo_country=geo,
                share_now=round(share_now, 6), share_baseline=round(mu, 6),
                z_score=round(z, 2), velocity_wow=round(velocity, 3),
                acceleration=round(accel, 3), breadth_sources=breadth,
                sentiment_avg=round(sum(sent) / len(sent), 3) if sent else None,
                lifecycle=lifecycle, confidence=conf, mentions_window=mentions_window,
                extra={"geo_spread": geo_spread, "translation_confidence": round(trans_conf, 2)},
            ))
            stats["snapshots"] += 1
        sess.commit()
    log.info(f"trend detection done for {window_end}: {stats}")
    return stats


def top_trends(window_end: dt.date | None = None, entity_types: tuple = ("garment", "color",
               "material", "style", "brand", "hashtag"), limit: int = 50,
               geo: str = "*") -> list[TrendSnapshot]:
    with session() as sess:
        q = select(TrendSnapshot).where(TrendSnapshot.geo_country == geo,
                                        TrendSnapshot.entity_type.in_(entity_types))
        if window_end:
            q = q.where(TrendSnapshot.window_end == window_end)
        else:
            latest = sess.execute(select(func.max(TrendSnapshot.window_end))).scalar()
            q = q.where(TrendSnapshot.window_end == latest)
        q = q.order_by(TrendSnapshot.z_score.desc()).limit(limit)
        return sess.execute(q).scalars().all()

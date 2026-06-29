"""TrendScout storage layer.

SQLite by default (zero-setup demo); set TRENDSCOUT_DB_URL to a Postgres/Timescale
DSN in production. Schema mirrors the design doc: documents -> signals ->
entity_daily_counts -> trend_snapshots.
"""
from __future__ import annotations

import datetime as dt
import json
import uuid

from sqlalchemy import (
    JSON, Boolean, Column, Date, DateTime, Float, ForeignKey, Index, Integer,
    String, Text, create_engine, func,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from .config import DB_URL, ensure_dirs

Base = declarative_base()


def _uuid() -> str:
    return uuid.uuid4().hex


class Document(Base):
    __tablename__ = "documents"
    doc_id = Column(String, primary_key=True, default=_uuid)
    source_id = Column(String, index=True, nullable=False)
    source_type = Column(String, index=True, nullable=False)  # ecommerce|blog|magazine|social_api
    url = Column(Text)
    fetched_at = Column(DateTime, default=dt.datetime.utcnow)
    published_at = Column(DateTime, index=True)
    title = Column(Text)
    original_text = Column(Text, nullable=False)
    original_lang = Column(String(8), index=True)        # en|fr|ar|ary|mixed
    english_text = Column(Text)
    translation_confidence = Column(Float, default=1.0)
    translation_method = Column(String(32))
    geo_country = Column(String(8), index=True)
    geo_confidence = Column(Float, default=0.5)
    content_hash = Column(String(64), unique=True, index=True)
    pipeline_version = Column(String(16))
    nlp_done = Column(Boolean, default=False, index=True)
    # --- product/visual fields (populated for source_type='ecommerce' product listings) ---
    image_url = Column(Text)                 # representative product image
    product_title = Column(Text)             # product name as listed
    price = Column(Float)
    currency = Column(String(8))
    # --- comment fields (populated for source_type='comment') ---
    is_comment = Column(Boolean, default=False, index=True)
    parent_url = Column(Text)                # the product/page this comment is attached to
    # --- document-level sentiment (used by the Comment Intelligence section) ---
    sentiment = Column(Float)                # [-1, 1]
    sentiment_confidence = Column(Float)     # 0..1
    sentiment_label = Column(String(16), index=True)  # positive|negative|neutral|mixed|sarcastic|contradictory
    sentiment_aspects = Column(Text)         # JSON: [{aspect, sentiment, quote}] from the LLM engine
    sentiment_engine = Column(String(40))    # 'rule' | 'llm:anthropic/claude-...'


class Signal(Base):
    """One extracted entity occurrence (garment, color, material, style, brand, hashtag, keyword)."""
    __tablename__ = "signals"
    id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(String, ForeignKey("documents.doc_id"), index=True, nullable=False)
    entity_type = Column(String(16), index=True)   # garment|color|material|style|brand|hashtag|keyword
    canonical = Column(String(128), index=True)    # e.g. garment.outerwear.trench
    surface = Column(String(256))                  # text as found
    sentiment = Column(Float)                      # aspect sentiment [-1, 1]
    ts = Column(DateTime, index=True)              # document published_at
    geo_country = Column(String(8), index=True)
    source_type = Column(String(16), index=True)


Index("ix_signals_entity_ts", Signal.canonical, Signal.ts)


class EntityDailyCount(Base):
    """Aggregated counts per (entity, day, geo) — the trend-detection substrate."""
    __tablename__ = "entity_daily_counts"
    id = Column(Integer, primary_key=True, autoincrement=True)
    day = Column(Date, index=True, nullable=False)
    entity_type = Column(String(16), index=True)
    canonical = Column(String(128), index=True)
    geo_country = Column(String(8), index=True, default="*")
    mentions = Column(Integer, default=0)
    docs = Column(Integer, default=0)
    sentiment_avg = Column(Float)
    total_docs_day = Column(Integer, default=0)    # corpus size that day (for share)


Index("ix_edc_unique", EntityDailyCount.day, EntityDailyCount.canonical,
      EntityDailyCount.geo_country, unique=True)


class TrendSnapshot(Base):
    """Computed trend state for an entity at a window close — permanently reconstructible history."""
    __tablename__ = "trend_snapshots"
    id = Column(Integer, primary_key=True, autoincrement=True)
    window_end = Column(Date, index=True, nullable=False)
    entity_type = Column(String(16), index=True)
    canonical = Column(String(128), index=True)
    geo_country = Column(String(8), default="*", index=True)
    share_now = Column(Float)          # mean daily share over current window
    share_baseline = Column(Float)     # mean daily share over baseline window
    z_score = Column(Float)
    velocity_wow = Column(Float)       # week-over-week % change of smoothed share
    acceleration = Column(Float)
    breadth_sources = Column(Integer)
    sentiment_avg = Column(Float)
    lifecycle = Column(String(16))     # emerging|rising|peaking|declining|stable|dormant
    confidence = Column(Float)         # 0..100
    mentions_window = Column(Integer)
    extra = Column(JSON)


class Alert(Base):
    """DEPRECATED — Alerts module was removed. This inert table definition is
    retained only so existing databases that already contain an `alerts` table
    do not raise on metadata reflection. Nothing reads or writes it anymore."""
    __tablename__ = "alerts"
    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=dt.datetime.utcnow)
    rule = Column(String(64))
    canonical = Column(String(128))
    message = Column(Text)
    severity = Column(String(8), default="info")
    acknowledged = Column(Boolean, default=False)


class TaskRun(Base):
    """Orchestrator bookkeeping: every agent task run with status, for monitoring."""
    __tablename__ = "task_runs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    task = Column(String(64), index=True)
    started_at = Column(DateTime, default=dt.datetime.utcnow)
    finished_at = Column(DateTime)
    status = Column(String(16), default="running")  # running|ok|failed
    detail = Column(Text)
    retries = Column(Integer, default=0)


ensure_dirs()
engine = create_engine(DB_URL, future=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)


def init_db() -> None:
    Base.metadata.create_all(engine)


def session():
    return SessionLocal()

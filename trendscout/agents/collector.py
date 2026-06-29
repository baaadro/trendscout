"""Data Collection Agent.

Walks every enabled source in settings.yaml, pulls new items through its
adapter, cleans + deduplicates them, archives the raw payload immutably to the
raw lake (output/raw/...), and inserts Document rows awaiting translation/NLP.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json

from sqlalchemy import func, select

from ..config import RAW_DIR, PIPELINE_VERSION, settings
from ..db import Document, session
from ..utils.logging import get_logger
from ..utils.text import clean_text, content_hash
from .adapters import get_adapter

log = get_logger("agent.collector")


def _last_seen(sess, source_id: str) -> dt.datetime:
    last = sess.execute(
        select(func.max(Document.published_at)).where(Document.source_id == source_id)
    ).scalar()
    return last or dt.datetime(1970, 1, 1)


def _archive_raw(item) -> None:
    day_dir = RAW_DIR / item.source_id / item.published_at.strftime("%Y/%m/%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_id": item.source_id, "source_type": item.source_type, "url": item.url,
        "title": item.title, "text": item.text, "published_at": item.published_at.isoformat(),
        "geo_country": item.geo_country, "meta": item.meta,
        "archived_at": dt.datetime.utcnow().isoformat(),
    }
    fname = day_dir / f"{content_hash(item.text)[:16]}.json.gz"
    with gzip.open(fname, "wt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def collect_all() -> dict:
    """Run one collection pass across all enabled sources. Returns stats."""
    stats = {"sources": 0, "fetched": 0, "inserted": 0, "duplicates": 0, "failed_sources": []}
    with session() as sess:
        for cfg in settings()["sources"]:
            if not cfg.get("enabled", False):
                continue
            stats["sources"] += 1
            try:
                adapter = get_adapter(cfg)
                since = _last_seen(sess, cfg["id"])
                batch = 0
                for item in adapter.fetch_new(since):
                    stats["fetched"] += 1
                    text = clean_text(item.text)
                    if len(text) < 10:
                        continue
                    # Comments are identified by (product, text): the same review on
                    # two different products is two distinct comments. Posts/products
                    # keep pure text-dedup.
                    chash = content_hash(
                        f"{item.parent_url}\n{text}" if item.is_comment else text)
                    exists = sess.execute(
                        select(Document.doc_id).where(Document.content_hash == chash)
                    ).first()
                    if exists:
                        stats["duplicates"] += 1
                        continue
                    _archive_raw(item)
                    sess.add(Document(
                        source_id=item.source_id, source_type=item.source_type,
                        url=item.url, title=item.title, original_text=text,
                        published_at=item.published_at, geo_country=item.geo_country,
                        geo_confidence=item.geo_confidence, content_hash=chash,
                        pipeline_version=PIPELINE_VERSION,
                        image_url=item.image_url, product_title=item.product_title,
                        price=item.price, currency=item.currency,
                        is_comment=item.is_comment, parent_url=item.parent_url,
                    ))
                    stats["inserted"] += 1
                    batch += 1
                    if batch % 500 == 0:
                        sess.commit()
                sess.commit()
                log.info(f"source {cfg['id']}: +{batch} new documents")
            except Exception as e:  # circuit-breaker behaviour: isolate per-source failures
                sess.rollback()
                stats["failed_sources"].append(cfg["id"])
                log.error(f"source {cfg['id']} failed: {e}", exc_info=True)
    log.info(f"collection pass done: {stats}")
    return stats

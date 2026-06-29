"""RSS/Atom adapter — covers most blogs and magazines with zero per-site code."""
from __future__ import annotations

import datetime as dt
import time
from typing import Iterable

import feedparser

from ...utils.logging import get_logger
from ...utils.text import clean_text
from .base import RawItem, register

log = get_logger("adapter.rss")


@register("rss")
class RssAdapter:
    def __init__(self, cfg: dict):
        self.source_id = cfg["id"]
        self.cfg = cfg

    def fetch_new(self, since: dt.datetime) -> Iterable[RawItem]:
        feed = feedparser.parse(self.cfg["url"])
        if feed.bozo and not feed.entries:
            raise RuntimeError(f"RSS parse failed for {self.cfg['url']}: {feed.bozo_exception}")
        for entry in feed.entries:
            published = entry.get("published_parsed") or entry.get("updated_parsed")
            ts = dt.datetime.fromtimestamp(time.mktime(published)) if published else dt.datetime.utcnow()
            if ts <= since:
                continue
            body = ""
            if entry.get("content"):
                body = entry.content[0].get("value", "")
            text = clean_text(f"{entry.get('summary', '')} {body}")
            if not text:
                continue
            yield RawItem(
                source_id=self.source_id,
                source_type=self.cfg.get("source_type", "blog"),
                url=entry.get("link"),
                title=clean_text(entry.get("title", "")),
                text=text,
                published_at=ts,
                geo_country=self.cfg.get("geo_country", "*"),
            )

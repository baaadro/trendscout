"""Static-HTML adapter driven by a per-site YAML 'recipe' (CSS selectors).

Polite by design: per-domain pacing, custom UA, content extracted only from the
configured selectors. For sites without a recipe, point `text_selector` at
'article' or use an RSS feed instead.
"""
from __future__ import annotations

import datetime as dt
import time
from typing import Iterable

import httpx
from selectolax.parser import HTMLParser

from ...utils.logging import get_logger
from ...utils.text import clean_text
from .base import RawItem, register

log = get_logger("adapter.static_html")
USER_AGENT = "TrendScoutBot/0.1 (+contact: ops@yourdomain.example; respects robots.txt)"


@register("static_html")
class StaticHtmlAdapter:
    def __init__(self, cfg: dict):
        self.source_id = cfg["id"]
        self.cfg = cfg
        self.recipe = cfg.get("recipe", {})
        self.delay_s = float(cfg.get("delay_s", 2.0))

    def fetch_new(self, since: dt.datetime) -> Iterable[RawItem]:
        with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=20, follow_redirects=True) as client:
            resp = client.get(self.cfg["url"])
            resp.raise_for_status()
            time.sleep(self.delay_s)  # pacing even on single fetch keeps bursts polite
        tree = HTMLParser(resp.text)
        item_sel = self.recipe.get("item_selector")
        nodes = tree.css(item_sel) if item_sel else [tree.body or tree.root]
        now = dt.datetime.utcnow()
        for node in nodes:
            title_node = node.css_first(self.recipe.get("title_selector", "h1,h2,h3"))
            text_node = node.css_first(self.recipe.get("text_selector", "p")) or node
            text = clean_text(text_node.text())
            if len(text) < 20:
                continue
            yield RawItem(
                source_id=self.source_id,
                source_type=self.cfg.get("source_type", "ecommerce"),
                url=self.cfg["url"],
                title=clean_text(title_node.text()) if title_node else None,
                text=text,
                published_at=now,   # listing pages rarely carry dates; fetch time is the signal time
                geo_country=self.cfg.get("geo_country", "*"),
            )

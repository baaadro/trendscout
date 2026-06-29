"""Playwright adapter for JS-rendered pages (infinite scroll, client-side stores).

Requires:  pip install playwright && playwright install chromium
Kept import-lazy so the rest of TrendScout runs without browsers installed.
NOTE: do not point this at platforms whose ToS prohibit scraping (Instagram,
TikTok, Pinterest) — use their official APIs via a dedicated adapter instead.
"""
from __future__ import annotations

import datetime as dt
from typing import Iterable

from ...utils.logging import get_logger
from ...utils.text import clean_text
from .base import RawItem, register

log = get_logger("adapter.playwright")


@register("playwright")
class PlaywrightAdapter:
    def __init__(self, cfg: dict):
        self.source_id = cfg["id"]
        self.cfg = cfg
        self.recipe = cfg.get("recipe", {})

    def fetch_new(self, since: dt.datetime) -> Iterable[RawItem]:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as e:
            raise RuntimeError("Playwright not installed: pip install playwright && playwright install chromium") from e

        max_scrolls = int(self.recipe.get("max_scrolls", 5))
        item_sel = self.recipe.get("item_selector", "article")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page(user_agent=self.recipe.get("user_agent"))
            page.goto(self.cfg["url"], wait_until="networkidle", timeout=45000)
            for _ in range(max_scrolls):
                page.mouse.wheel(0, 4000)
                page.wait_for_timeout(1500)
            nodes = page.query_selector_all(item_sel)
            now = dt.datetime.utcnow()
            for node in nodes:
                text = clean_text(node.inner_text())
                if len(text) < 20:
                    continue
                yield RawItem(
                    source_id=self.source_id,
                    source_type=self.cfg.get("source_type", "ecommerce"),
                    url=self.cfg["url"], title=None, text=text, published_at=now,
                    geo_country=self.cfg.get("geo_country", "*"),
                )
            browser.close()

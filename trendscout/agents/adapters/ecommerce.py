"""E-commerce adapter — real product listings + images + prices + comments.

Recipe-driven (CSS selectors in settings.yaml), so one class handles many sites
with zero bespoke code. Extracts, per product card:
  * title, description, price, currency
  * representative image URL (resolved to absolute)
  * optional inline customer comments/reviews

Politeness & legality (read before enabling a source):
  * Honors a per-source delay; sends a real UA; only reads configured selectors.
  * Check each site's robots.txt and Terms of Service first. Large retailers
    (Zara, H&M, ASOS) generally PROHIBIT scraping — prefer their product APIs,
    affiliate feeds, or a licensed data provider. Smaller Moroccan retailers
    vary; verify before pointing this adapter at them.
This adapter gives you the mechanism; using it lawfully is your call per source.
"""
from __future__ import annotations

import datetime as dt
import time
from typing import Iterable
from urllib.parse import urljoin

import httpx
from selectolax.parser import HTMLParser

from ...utils.logging import get_logger
from ...utils.text import clean_text
from .base import RawItem, register

log = get_logger("adapter.ecommerce")
USER_AGENT = "TrendScoutBot/0.1 (+contact: ops@yourdomain.example; respects robots.txt)"


def _attr_image(node, base_url: str, sel: str | None) -> str | None:
    if not sel:
        return None
    img = node.css_first(sel)
    if not img:
        return None
    for attr in ("src", "data-src", "data-original", "data-lazy", "srcset"):
        val = img.attributes.get(attr)
        if val:
            if attr == "srcset":
                val = val.split(",")[0].strip().split(" ")[0]
            return urljoin(base_url, val)
    return None


def _parse_price(text: str) -> tuple[float | None, str | None]:
    import re
    if not text:
        return None, None
    cur = None
    for sym, code in (("MAD", "MAD"), ("DH", "MAD"), ("درهم", "MAD"), ("€", "EUR"),
                      ("£", "GBP"), ("$", "USD")):
        if sym in text:
            cur = code
            break
    m = re.search(r"(\d[\d\s.,]*\d|\d)", text.replace("\xa0", " "))
    if not m:
        return None, cur
    raw = m.group(1).replace(" ", "").replace(",", ".")
    try:
        return float(raw), cur
    except ValueError:
        return None, cur


@register("ecommerce")
class EcommerceAdapter:
    def __init__(self, cfg: dict):
        self.source_id = cfg["id"]
        self.cfg = cfg
        self.recipe = cfg.get("recipe", {})
        self.delay_s = float(cfg.get("delay_s", 2.0))

    def fetch_new(self, since: dt.datetime) -> Iterable[RawItem]:
        urls = self.cfg.get("urls") or [self.cfg["url"]]
        r = self.recipe
        now = dt.datetime.utcnow()
        with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=25,
                          follow_redirects=True) as client:
            for page_url in urls:
                try:
                    resp = client.get(page_url)
                    resp.raise_for_status()
                except Exception as e:
                    log.error(f"{self.source_id}: fetch failed for {page_url}: {e}")
                    continue
                time.sleep(self.delay_s)
                tree = HTMLParser(resp.text)
                for node in tree.css(r.get("item_selector", "article")):
                    title_node = node.css_first(r.get("title_selector", "h2,h3"))
                    desc_node = node.css_first(r.get("text_selector", "p")) or title_node
                    title = clean_text(title_node.text()) if title_node else None
                    desc = clean_text(desc_node.text()) if desc_node else ""
                    text = clean_text(f"{title or ''} {desc}")
                    if len(text) < 8:
                        continue
                    price_node = node.css_first(r["price_selector"]) if r.get("price_selector") else None
                    price, currency = _parse_price(price_node.text() if price_node else "")
                    link_node = node.css_first(r.get("link_selector", "a"))
                    product_url = urljoin(page_url, link_node.attributes.get("href", "")) \
                        if link_node and link_node.attributes.get("href") else page_url
                    yield RawItem(
                        source_id=self.source_id, source_type="ecommerce",
                        url=product_url, title=title, text=text, published_at=now,
                        geo_country=self.cfg.get("geo_country", "*"),
                        image_url=_attr_image(node, page_url, r.get("image_selector", "img")),
                        product_title=title, price=price,
                        currency=currency or self.cfg.get("default_currency"),
                        meta={"source": self.source_id},
                    )
                    # inline reviews/comments, if the recipe maps them
                    if r.get("comment_selector"):
                        for c in node.css(r["comment_selector"]):
                            ctext = clean_text(c.text())
                            if len(ctext) >= 4:
                                yield RawItem(
                                    source_id=self.source_id, source_type="comment",
                                    url=product_url + "#review", title=None, text=ctext,
                                    published_at=now, geo_country=self.cfg.get("geo_country", "*"),
                                    is_comment=True, parent_url=product_url,
                                    meta={"source": self.source_id},
                                )

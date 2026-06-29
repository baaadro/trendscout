"""Judge.me reviews adapter — REAL live scraping of a hosted store reviews page.

Target: a public Judge.me store reviews page, e.g.
    https://judge.me/reviews/stores/maisondemode.ma

WHY A BROWSER
-------------
Judge.me renders its hosted store page client-side: the initial HTML carries no
review text (only the page shell + meta), and the reviews are injected by JS and
paginated behind a "Load more" control / infinite scroll. So we drive a headless
Chromium via Playwright, let the widget hydrate, page through the reviews, then
parse the rendered DOM. (`pip install playwright && playwright install chromium`.)

RESILIENCE
----------
Judge.me ships several widget skins and occasionally changes class names, so this
adapter does not depend on one selector. It tries a list of candidate selectors
for each field (card / body / author / rating / date / product) and uses the
first that yields content. All of them are overridable per-source in
settings.yaml under ``recipe:`` if the markup ever drifts.

Imports of Playwright and BeautifulSoup are LAZY (inside ``fetch_new``) so the
rest of TrendScout still imports and runs on a machine without a browser stack —
the adapter only needs them when this source is actually enabled.

Each review becomes a ``RawItem`` with ``is_comment=True`` and ``geo_country="MA"``,
so it flows through translation → the Darija sentiment engine → the dashboard's
Comment Intelligence and Darija Spotlight panels exactly like any other comment.
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Iterable

from ...utils.logging import get_logger
from ...utils.text import clean_text
from .base import RawItem, register

log = get_logger("adapter.judgeme")

# Candidate selectors, tried in order; first that matches wins. Override any of
# these via the source's ``recipe:`` block in settings.yaml.
_CARD_SELECTORS = [".jdgm-rev", "[data-review-id]", ".jdgm-rev-widget .jdgm-rev",
                   ".review", "[class*='review-card']", "[class*='jdgm-rev']"]
_BODY_SELECTORS = [".jdgm-rev__body", ".jdgm-rev__content", ".jdgm-rev__body-text",
                   "[class*='rev__body']", ".review__body", ".review-content",
                   "[class*='review-text']", "[itemprop='reviewBody']"]
_AUTHOR_SELECTORS = [".jdgm-rev__author", "[class*='rev__author']", ".review__author",
                     "[itemprop='author']", "[class*='reviewer']"]
_TITLE_SELECTORS = [".jdgm-rev__title", "[class*='rev__title']", ".review__title",
                    "[itemprop='name']"]
_PRODUCT_SELECTORS = [".jdgm-rev__product-link", ".jdgm-rev__product",
                      "[class*='product-link']", "[class*='rev__product']"]
_RATING_SELECTORS = [".jdgm-rev__rating", "[data-score]", "[class*='rev__rating']",
                     "[class*='star-rating']", "[aria-label*='star']"]
_DATE_SELECTORS = ["time", "[datetime]", ".jdgm-rev__timestamp",
                   "[class*='timestamp']", "[class*='rev__date']"]
_LOADMORE_TEXTS = ["Load more", "load more", "Show more", "See more", "Voir plus",
                   "Charger plus", "Afficher plus", "المزيد", "تحميل المزيد"]


def _first_text(card, selectors) -> str:
    for sel in selectors:
        try:
            el = card.select_one(sel)
        except Exception:
            el = None
        if el:
            txt = el.get_text(" ", strip=True)
            if txt:
                return txt
    return ""


def _rating(card) -> float | None:
    """Read a 0–5 rating from a data-score attr, aria-label, or filled-star count."""
    for sel in _RATING_SELECTORS:
        try:
            el = card.select_one(sel)
        except Exception:
            el = None
        if not el:
            continue
        for attr in ("data-score", "data-rating", "data-value"):
            v = el.get(attr)
            if v:
                try:
                    return float(v)
                except ValueError:
                    pass
        aria = el.get("aria-label") or ""
        m = re.search(r"(\d(?:[.,]\d)?)\s*(?:/\s*5|star|étoile|نجم)", aria, re.I)
        if m:
            try:
                return float(m.group(1).replace(",", "."))
            except ValueError:
                pass
    # fallback: count filled star nodes
    try:
        filled = card.select(".jdgm-star.jdgm--on, [class*='star']--on, [class*='star-full']")
        if filled:
            return float(min(5, len(filled)))
    except Exception:
        pass
    return None


_REL = re.compile(r"\b(a|an|\d+)\s+(second|minute|hour|day|week|month|year)s?\s+ago\b", re.I)
_REL_UNIT = {"second": "seconds", "minute": "minutes", "hour": "hours",
             "day": "days", "week": "weeks", "month": "days", "year": "days"}
_REL_MULT = {"month": 30, "year": 365}


def _parse_date(card, now: dt.datetime) -> dt.datetime:
    """Best-effort date: <time datetime>, ISO text, or 'N days ago'. Falls back
    to ``now`` so an undated review is kept (never silently dropped)."""
    for sel in _DATE_SELECTORS:
        try:
            el = card.select_one(sel)
        except Exception:
            el = None
        if not el:
            continue
        iso = el.get("datetime") or el.get("data-date") or ""
        if iso:
            try:
                return dt.datetime.fromisoformat(iso.replace("Z", "+00:00")).replace(tzinfo=None)
            except ValueError:
                pass
        txt = el.get_text(" ", strip=True)
        m = _REL.search(txt or "")
        if m:
            qty = 1 if m.group(1).lower() in ("a", "an") else int(m.group(1))
            unit = m.group(2).lower()
            days = qty * _REL_MULT.get(unit, 1) if unit in _REL_MULT else None
            try:
                if days is not None:
                    return now - dt.timedelta(days=days)
                return now - dt.timedelta(**{_REL_UNIT[unit]: qty})
            except Exception:
                return now
    return now


def _extract_cards(html: str, card_sel: list[str] | None = None,
                   body_sel: list[str] | None = None):
    """Return cards from rendered HTML, honoring any recipe selector overrides."""
    from bs4 import BeautifulSoup  # lazy
    soup = BeautifulSoup(html, "html.parser")
    cards_try = (card_sel or []) + _CARD_SELECTORS
    bodies = (body_sel or []) + _BODY_SELECTORS
    for sel in cards_try:
        try:
            cards = soup.select(sel)
        except Exception:
            continue
        good = [c for c in cards if _first_text(c, bodies)]
        if good:
            return good
    return []


@register("judgeme")
class JudgeMeAdapter:
    """Scrapes a hosted Judge.me store reviews page into review RawItems."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.source_id = cfg["id"]
        self.url = cfg["url"]
        r = cfg.get("recipe", {}) or {}
        self.max_reviews = int(cfg.get("max_reviews", r.get("max_reviews", 200)))
        self.max_pages = int(cfg.get("max_pages", r.get("max_pages", 40)))
        self.delay_ms = int(cfg.get("delay_ms", r.get("delay_ms", 1200)))
        self.headless = bool(cfg.get("headless", True))
        self.store_name = cfg.get("store_name", "Maison de Mode")
        self.geo = cfg.get("geo_country", "MA")
        # optional selector overrides (used first, before the auto-detect list)
        self._card_sel = [r["card_selector"]] if r.get("card_selector") else []
        self._body_sel = [r["body_selector"]] if r.get("body_selector") else []

    # ---------------------------------------------------------------- render
    def _render(self) -> str:
        """Open the page, page through all reviews, return the final HTML."""
        try:
            from playwright.sync_api import sync_playwright  # lazy
        except ImportError as e:
            raise RuntimeError(
                "Playwright not installed. Run: "
                "pip install playwright && playwright install chromium"
            ) from e

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=self.headless)
            page = browser.new_page(
                user_agent=("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/124.0 Safari/537.36"))
            page.goto(self.url, wait_until="domcontentloaded", timeout=60000)

            # wait for the widget to hydrate (any card selector to appear)
            for sel in _CARD_SELECTORS:
                try:
                    page.wait_for_selector(sel, timeout=8000)
                    break
                except Exception:
                    continue
            page.wait_for_timeout(self.delay_ms)

            def card_count() -> int:
                for sel in _CARD_SELECTORS:
                    try:
                        n = page.locator(sel).count()
                    except Exception:
                        n = 0
                    if n:
                        return n
                return 0

            # page through: prefer an explicit "Load more"; else infinite scroll
            stagnant = 0
            for _ in range(self.max_pages):
                before = card_count()
                if before >= self.max_reviews:
                    break
                clicked = False
                for label in _LOADMORE_TEXTS:
                    try:
                        btn = page.get_by_text(label, exact=False)
                        if btn.count() and btn.first.is_visible():
                            btn.first.click(timeout=2500)
                            clicked = True
                            break
                    except Exception:
                        continue
                if not clicked:
                    page.mouse.wheel(0, 6000)
                page.wait_for_timeout(self.delay_ms)
                after = card_count()
                if after <= before:
                    stagnant += 1
                    if stagnant >= 3:   # no growth after a few tries -> done
                        break
                else:
                    stagnant = 0

            html = page.content()
            log.info(f"{self.source_id}: rendered page, ~{card_count()} review cards")
            browser.close()
            return html

    # ---------------------------------------------------------------- fetch
    def fetch_new(self, since: dt.datetime) -> Iterable[RawItem]:
        now = dt.datetime.utcnow()
        try:
            html = self._render()
        except Exception as e:
            log.error(f"{self.source_id}: render failed: {e}")
            return

        cards = _extract_cards(html, self._card_sel, self._body_sel)
        log.info(f"{self.source_id}: parsed {len(cards)} review cards from DOM")
        if not cards:
            log.warning(f"{self.source_id}: no review cards parsed — the widget "
                        f"markup may have changed; set `recipe.card_selector` in "
                        f"settings.yaml to the live review container.")
            return

        body_selectors = self._body_sel + _BODY_SELECTORS
        emitted = 0
        for card in cards:
            if emitted >= self.max_reviews:
                break
            body = clean_text(_first_text(card, body_selectors))
            if len(body) < 3:
                continue
            title = _first_text(card, _TITLE_SELECTORS)
            author = _first_text(card, _AUTHOR_SELECTORS)
            product = _first_text(card, _PRODUCT_SELECTORS)
            rating = _rating(card)
            date = _parse_date(card, now)

            # only skip when we have a real, older-than-watermark date
            if date < since and date != now:
                continue

            # combine a review title with its body so short titles add signal
            text = f"{title}. {body}" if (title and title.lower() not in body.lower()) else body

            yield RawItem(
                source_id=self.source_id,
                source_type="comment",
                url=self.url,
                title=product or title or None,
                text=text,
                published_at=date,
                geo_country=self.geo,
                geo_confidence=1.0,
                product_title=product or None,
                is_comment=True,
                parent_url=(f"{self.url}#{product}" if product else self.url),
                meta={"author": author, "rating": rating,
                      "store": self.store_name, "platform": "judgeme"},
            )
            emitted += 1

        log.info(f"{self.source_id}: emitted {emitted} review comments")

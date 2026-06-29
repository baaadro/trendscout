"""Source adapter contract.

Every source (e-commerce page, blog RSS, magazine, social API, demo stream)
implements `fetch_new()` and yields RawItem records. The rest of the pipeline
never knows or cares where data came from — this is what lets you swap a
scraper for an official API without touching anything downstream.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Iterable, Protocol


@dataclass
class RawItem:
    source_id: str
    source_type: str
    url: str | None
    title: str | None
    text: str
    published_at: dt.datetime
    geo_country: str = "*"
    geo_confidence: float = 0.5
    # product/visual fields (ecommerce listings)
    image_url: str | None = None
    product_title: str | None = None
    price: float | None = None
    currency: str | None = None
    # comment fields
    is_comment: bool = False
    parent_url: str | None = None
    meta: dict = field(default_factory=dict)


class SourceAdapter(Protocol):
    source_id: str

    def fetch_new(self, since: dt.datetime) -> Iterable[RawItem]: ...


_REGISTRY: dict[str, type] = {}


def register(name: str):
    def deco(cls):
        _REGISTRY[name] = cls
        return cls
    return deco


def get_adapter(cfg: dict) -> "SourceAdapter":
    """Instantiate the adapter named in a settings.yaml source entry."""
    from . import demo, rss, static_html, playwright_dynamic, ecommerce, judgeme  # noqa: F401  (registers)
    kind = cfg["adapter"]
    if kind not in _REGISTRY:
        raise ValueError(f"Unknown adapter '{kind}'. Registered: {list(_REGISTRY)}")
    return _REGISTRY[kind](cfg)

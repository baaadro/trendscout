"""TrendScout configuration: loads settings.yaml + taxonomy files."""
from __future__ import annotations

import datetime as dt
import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("TRENDSCOUT_ROOT", Path(__file__).resolve().parent.parent))
CONFIG_DIR = ROOT / "config"
TAXONOMY_DIR = ROOT / "taxonomy"
OUTPUT_DIR = Path(os.environ.get("TRENDSCOUT_OUTPUT", ROOT / "output"))
REPORTS_DIR = OUTPUT_DIR / "reports"
RAW_DIR = OUTPUT_DIR / "raw"
TEMPLATES_DIR = ROOT / "templates"
DASHBOARD_STATIC = ROOT / "dashboard_static"

DB_URL = os.environ.get("TRENDSCOUT_DB_URL", f"sqlite:///{OUTPUT_DIR / 'trendscout.db'}")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")  # optional GenAI layer
PIPELINE_VERSION = "0.1.0"


@lru_cache
def settings() -> dict:
    with open(CONFIG_DIR / "settings.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def as_of_date() -> dt.date:
    """The date the whole app treats as "today".

    Set `as_of_date: "YYYY-MM-DD"` in settings.yaml (or the TRENDSCOUT_TODAY env
    var) to FREEZE the demo data and every chart on one fixed day, so a report
    screenshot and a viva demo a week later look identical. Leave it null/empty
    to follow the real calendar (live mode), where the window advances daily.
    """
    raw = os.environ.get("TRENDSCOUT_TODAY") or (settings() or {}).get("as_of_date")
    if raw:
        try:
            return dt.date.fromisoformat(str(raw)[:10])
        except ValueError:
            pass
    return dt.date.today()


def as_of_datetime() -> dt.datetime:
    """Noon on the as-of date, for generators that need a timestamp."""
    return dt.datetime.combine(as_of_date(), dt.time(12, 0))


@lru_cache
def taxonomy(name: str) -> dict:
    """Load a taxonomy file: colors, materials, styles, categories, darija_glossary, sentiment."""
    with open(TAXONOMY_DIR / f"{name}.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs() -> None:
    for d in (OUTPUT_DIR, REPORTS_DIR, RAW_DIR):
        d.mkdir(parents=True, exist_ok=True)

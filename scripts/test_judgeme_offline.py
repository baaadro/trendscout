"""Offline end-to-end test for the Judge.me → Darija → dashboard path.

This proves the WIRING without any network: it monkeypatches the Judge.me
adapter's page render to return a fixture that mimics the real rendered DOM of a
Judge.me store reviews page (the `.jdgm-rev` cards the live page injects), then
runs the real pipeline — collect → translate → NLP (Darija engine) → aggregate —
against a throwaway SQLite DB, and finally calls the real dashboard endpoints to
confirm the scraped reviews are classified and surfaced.

On a live machine the only difference is that `_render` actually drives Chromium
against judge.me instead of returning this fixture.

Run:  python scripts/test_judgeme_offline.py
"""
import os
import sys
import tempfile
from pathlib import Path

# isolate a fresh DB + output dir so we never touch the bundled demo DB
_TMP = tempfile.mkdtemp(prefix="trendscout_test_")
os.environ["TRENDSCOUT_OUTPUT"] = _TMP
os.environ["TRENDSCOUT_TODAY"] = "2026-06-29"
os.environ.pop("ANTHROPIC_API_KEY", None)  # force offline engines

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# A realistic slice of a rendered Judge.me store page: bilingual reviews
# (Darija-Arabizi, Darija-Arabic, French, English), the real widget classes.
FIXTURE_HTML = """
<div class="jdgm-rev-widget">
  <div class="jdgm-rev" data-review-id="1">
    <span class="jdgm-rev__rating" data-score="5"></span>
    <b class="jdgm-rev__author">Salma B.</b>
    <a class="jdgm-rev__product-link">Robe Satin Vert</a>
    <time datetime="2026-06-20T10:00:00Z">June 20, 2026</time>
    <div class="jdgm-rev__title">Top</div>
    <div class="jdgm-rev__body">had l'robe zwina bzaf, l'tissu na3im o l'taille mzyana. 3jbatni!</div>
  </div>
  <div class="jdgm-rev" data-review-id="2">
    <span class="jdgm-rev__rating" data-score="2"></span>
    <b class="jdgm-rev__author">Anonyme</b>
    <a class="jdgm-rev__product-link">Veste Cuir</a>
    <time datetime="2026-06-18T09:00:00Z">June 18, 2026</time>
    <div class="jdgm-rev__body">l'livraison t3tlat bzaf o l'qmach rqiq, ghali bzaf. ma3jbnich.</div>
  </div>
  <div class="jdgm-rev" data-review-id="3">
    <span class="jdgm-rev__rating" data-score="4"></span>
    <b class="jdgm-rev__author">Khadija</b>
    <a class="jdgm-rev__product-link">Caftan Moderne</a>
    <time datetime="2026-06-15T09:00:00Z">June 15, 2026</time>
    <div class="jdgm-rev__body">هاد القفطان زوين بزاف و الخام مزيان، التوصيل كان سريع</div>
  </div>
  <div class="jdgm-rev" data-review-id="4">
    <span class="jdgm-rev__rating" data-score="3"></span>
    <b class="jdgm-rev__author">Yasmine</b>
    <a class="jdgm-rev__product-link">Jupe Maxi</a>
    <time datetime="2026-06-12T09:00:00Z">June 12, 2026</time>
    <div class="jdgm-rev__body">La couleur est jolie mais la taille est trop petite et le prix trop cher.</div>
  </div>
  <div class="jdgm-rev" data-review-id="5">
    <span class="jdgm-rev__rating" data-score="5"></span>
    <b class="jdgm-rev__author">Sara</b>
    <a class="jdgm-rev__product-link">Blazer Beige</a>
    <time datetime="2026-06-10T09:00:00Z">June 10, 2026</time>
    <div class="jdgm-rev__body">Beautiful blazer, great quality and fast delivery. Highly recommend!</div>
  </div>
</div>
"""


def main():
    # --- monkeypatch the browser render to return our fixture (no network) ---
    from trendscout.agents.adapters import judgeme
    judgeme.JudgeMeAdapter._render = lambda self: FIXTURE_HTML

    from trendscout.db import init_db
    from trendscout.agents import collector, translator, nlp
    from trendscout.agents import dashboard
    from trendscout.agents.darija_llm import active_engine

    init_db()

    print("Active Darija engine:", active_engine())

    # restrict to just the judge.me source for a clean test
    from trendscout.config import settings
    cfg = settings()
    cfg["sources"] = [s for s in cfg["sources"] if s.get("id") == "maison_reviews"]

    c = collector.collect_all()
    print("collect:", c)
    t = translator.translate_pending()
    print("translate by lang:", t["by_lang"])
    n = nlp.process_pending()
    print("nlp:", n)
    nlp.rebuild_daily_counts()

    # --- inspect what the Darija engine produced on the scraped reviews ---
    from sqlalchemy import select
    from trendscout.db import Document, session
    print("\n--- scraped reviews as classified ---")
    with session() as sess:
        rows = sess.execute(
            select(Document).where(Document.source_id == "maison_reviews")
        ).scalars().all()
        for d in rows:
            print(f"[{d.original_lang:5}] {d.sentiment_label:13} "
                  f"score={d.sentiment:+.2f} engine={d.sentiment_engine}")
            print(f"        {d.original_text[:70]}")

    # --- call the real dashboard endpoints the UI uses ---
    print("\n--- dashboard /api/comments ---")
    comments = dashboard.comments(limit=10)
    for cat, items in comments["categories"].items():
        print(f"  {cat:14} {len(items)} comment(s)")
    print("  aspect_summary:", [(a["aspect"], a["positive"], a["negative"])
                                for a in comments["aspect_summary"]])

    print("\n--- dashboard /api/spotlight ---")
    spot = dashboard.spotlight()
    print("  darija samples shown:", len(spot["samples"]))
    for s in spot["samples"][:3]:
        print(f"    [{s['lang']}] {s['label']} :: {s['original'][:55]}")

    # --- assertions: the path actually worked ---
    total_scraped = c["inserted"]
    shown = sum(len(v) for v in comments["categories"].values())
    assert total_scraped >= 5, f"expected >=5 scraped reviews, got {total_scraped}"
    assert shown >= 4, f"expected scraped reviews to surface on dashboard, got {shown}"
    assert any(a["aspect"] in ("delivery", "price", "sizing", "fabric")
               for a in comments["aspect_summary"]), "aspect rollup did not populate"
    assert len(spot["samples"]) >= 2, "Darija spotlight empty"
    print("\nALL CHECKS PASSED ✔  (scrape → translate → Darija → dashboard)")


if __name__ == "__main__":
    main()

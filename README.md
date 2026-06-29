# TrendScout

Autonomous multi-agent AI system for clothing trend intelligence across
English, French, Arabic, and Moroccan Darija sources.

Pipeline: **Collect → Clean/Dedup → Detect language → Translate to English pivot
→ NLP signals → Daily aggregates → Trend detection (z-score, velocity,
acceleration, lifecycle, confidence) → GenAI narrative → Reports (PDF/HTML/Excel)
+ real-time dashboard + alerts.**

## Quick start (runs fully offline)

```bash
pip install -r requirements.txt

# One full pipeline pass + 28 days of trend-snapshot history.
# The bundled `demo` source generates a deterministic 75-day multilingual
# stream with scripted dynamics (an emerging color, a burst, a decline,
# a seasonal kaftan spike) so every layer has something real to detect.
python -m trendscout pipeline --backfill 28

# Web dashboard -> http://localhost:8000
python -m trendscout dashboard

# Reports land in output/reports/ (HTML, PDF, XLSX)
python -m trendscout report

# Autonomous mode: cron loop per config/settings.yaml
python -m trendscout daemon

# Monitoring: last task runs, statuses, retries
python -m trendscout health
```

## Darija sentiment engine (local model, LLM, or offline rule)

Moroccan Darija reviews are full of sarcasm, negation and Arabic/Arabizi/French
code-switching — where lexicon counting fails. TrendScout routes Darija/Arabic
text through a pluggable engine, configured in `config/settings.yaml` under
`darija:`:

- `engine: rule` — offline construction/lexicon classifier (no key, always works).
- `engine: hf`   — a **real fine-tuned model running locally** (no API key). Default
  is `BenhamdaneNawfal/sentiment-analysis-darija` (DarijaBERT with a trained
  sentiment head). The model's polarity is combined with the rule engine's
  sarcasm/negation nuance and an offline aspect extractor, so the aspect rollup
  ("sizing, delivery, price…") populates without any paid API. Install once:
  `pip install "transformers>=4.40" "torch>=2.2"` (first run downloads the model).
  Swap models with `darija.hf_model` — e.g.
  `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment` for 3-class dialectal Arabic.
- `engine: llm`  — a hosted LLM (Claude / OpenAI / Groq) returns label + confidence +
  **sarcasm** + **aspect-level** judgements. Set the matching key, e.g.
  `export ANTHROPIC_API_KEY=...`.
- `engine: auto` (default) — **prefer the local HF model** when `transformers` is
  installed, else the LLM when a key is present, else the rule engine.
- `engine: hybrid` — cheap rule pass first; only low-confidence / negative cases
  escalate to the local model (or LLM). Cost/latency control at scale.

The active engine is shown in the dashboard banner and the Darija Sentiment Lab.

## Live reviews: Judge.me scraping (real source, enabled by default)

`config/settings.yaml` ships a real source, `maison_reviews`, that scrapes the
public Judge.me store page
`https://judge.me/reviews/stores/maisondemode.ma`. The page is JS-rendered, so the
adapter drives headless Chromium, pages through the reviews ("Load more" / scroll),
and parses each review card resiliently (multiple candidate selectors, all
overridable under `recipe:`). Scraped reviews flow through translation → the Darija
engine → the dashboard's **Comment Intelligence** and **Darija Spotlight** panels.

```bash
pip install playwright && playwright install chromium   # one-time
python -m trendscout pipeline --backfill 28              # collects demo + live reviews
python -m trendscout dashboard                           # see them under Comments / Spotlight
```

The bundled `demo_seed` source stays on too, so you always have a populated demo;
disable it in `settings.yaml` once you rely solely on live sources. Comment panels
use a 365-day lookback (`report.comment_lookback_days`) so older real reviews still
show. If Judge.me changes its markup and reviews stop parsing, set
`recipe.card_selector` / `recipe.body_selector` on the source to the live containers.

## Going live with real sources

1. Edit `config/settings.yaml`: enable the RSS sources, add `static_html`
   recipes (CSS selectors) for e-commerce pages, or add `playwright` sources
   for JS-heavy sites (`pip install playwright && playwright install chromium`).
2. Disable the `demo_seed` source.
3. **Social platforms:** do NOT scrape Instagram/TikTok/Pinterest — it violates
   their ToS. Write an adapter against their official APIs (Meta Graph, TikTok
   Research API, Pinterest API); the adapter contract in
   `trendscout/agents/adapters/base.py` means nothing downstream changes.
4. Optional GenAI mode: `export ANTHROPIC_API_KEY=...` — the Translation Agent
   gains LLM translation for French/Darija and the Report Agent gains
   LLM-written narratives (validated against the snapshot table before use;
   deterministic narrative is the permanent fallback).
5. Optional production DB: `export TRENDSCOUT_DB_URL=postgresql+psycopg://...`

## Layout

```
config/settings.yaml          sources, schedules, trend params, alert rules
taxonomy/*.yaml               garments, colors, fabrics, styles, brands,
                              sentiment lexicon, Darija glossary (all editable)
trendscout/agents/
  orchestrator.py             scheduling, retries, task bookkeeping, backfill
  collector.py + adapters/    rss, static_html, playwright, demo
  translator.py               language detection (incl. Darija/Arabizi heuristics),
                              glossary + optional LLM translation
  nlp.py                      entity/hashtag/keyword extraction, sentiment,
                              daily aggregation
  trends.py                   z-score, velocity, acceleration, lifecycle,
                              confidence, alerts, snapshot history
  genai.py                    evidence packs, deterministic + LLM narratives,
                              claim validator
  reporter.py                 HTML / PDF / Excel rendering
  dashboard.py                FastAPI REST + WebSocket backend
dashboard_static/index.html   single-page dashboard (filters, search, explorer,
                              historical comparison, alerts, live updates)
output/                       raw lake, SQLite DB, generated reports
```

## Production hardening map (what to swap, in order)

| Demo component | Production replacement |
|---|---|
| SQLite | PostgreSQL + TimescaleDB (set `TRENDSCOUT_DB_URL`) |
| APScheduler daemon | Temporal or Prefect (task functions are already isolated) |
| Lexicon NLP matchers | fine-tuned multilingual NER (XLM-R) behind the same `extract_entities()` signature |
| Lexicon sentiment | fine-tuned XLM-R sentiment behind `doc_sentiment()` |
| Glossary translation | NLLB-200 self-hosted + LLM for Darija (hook already in `translator._llm_translate`) |
| Full aggregate rebuild | incremental upserts / Timescale continuous aggregates |
| Single-process agents | one container per agent + Redis Streams bus |
| LIKE search | pgvector semantic search |

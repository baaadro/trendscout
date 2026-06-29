"""Orchestrator Agent.

The only component that schedules work. Provides:
  * run_task()    — retry wrapper + TaskRun bookkeeping (the monitoring substrate)
  * run_pipeline()— one full pass: collect -> translate -> nlp -> aggregate ->
                    trends -> reports
  * backfill()    — recompute trend snapshots for past windows (history rebuild)
  * daemon()      — APScheduler cron loop per settings.yaml (production: swap
                    for Temporal/Prefect; the task functions stay identical)
"""
from __future__ import annotations

import datetime as dt
import time
import traceback
from typing import Callable

from ..config import settings, as_of_date
from ..db import TaskRun, init_db, session
from ..utils.logging import get_logger
from . import collector, nlp, reporter, translator, trends

log = get_logger("agent.orchestrator")

MAX_RETRIES = 2
RETRY_BACKOFF_S = 5


def run_task(name: str, fn: Callable, *args, **kwargs):
    """Execute one agent task with retries and durable bookkeeping."""
    for attempt in range(MAX_RETRIES + 1):
        with session() as sess:
            run = TaskRun(task=name, retries=attempt)
            sess.add(run)
            sess.commit()
            run_id = run.id
        try:
            result = fn(*args, **kwargs)
            with session() as sess:
                run = sess.get(TaskRun, run_id)
                run.status, run.finished_at = "ok", dt.datetime.utcnow()
                run.detail = str(result)[:1000]
                sess.commit()
            return result
        except Exception:
            err = traceback.format_exc()
            with session() as sess:
                run = sess.get(TaskRun, run_id)
                run.status, run.finished_at, run.detail = "failed", dt.datetime.utcnow(), err[:2000]
                sess.commit()
            log.error(f"task {name} attempt {attempt + 1} failed")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_S * (attempt + 1))
            else:
                raise


def run_pipeline(with_reports: bool = True, backfill_days: int = 0) -> dict:
    """One complete end-to-end pass."""
    init_db()
    out = {}
    out["collect"] = run_task("collect", collector.collect_all)
    out["translate"] = run_task("translate", translator.translate_pending)
    out["nlp"] = run_task("nlp", nlp.process_pending)
    out["aggregate"] = run_task("aggregate", nlp.rebuild_daily_counts)
    if backfill_days:
        out["backfill"] = run_task("backfill", backfill, backfill_days)
    out["trends"] = run_task("trends", trends.detect)
    if with_reports:
        out["reports"] = run_task("reports", reporter.generate_all)
    log.info("pipeline complete")
    return out


def backfill(days: int) -> dict:
    """Recompute trend snapshots for each of the past N days (window history),
    enabling historical comparison and trend-evolution views from day one."""
    done = 0
    today = as_of_date()
    for i in range(days, 0, -1):
        trends.detect(window_end=today - dt.timedelta(days=i))
        done += 1
    return {"windows_backfilled": done}


def daemon():
    """Long-running scheduler per settings.yaml cron entries."""
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger

    init_db()
    sched = BlockingScheduler(timezone="UTC")
    crons = settings()["schedules"]
    sched.add_job(lambda: run_task("collect", collector.collect_all),
                  CronTrigger.from_crontab(crons["collect"]), id="collect")
    sched.add_job(lambda: (run_task("translate", translator.translate_pending),
                           run_task("nlp", nlp.process_pending),
                           run_task("aggregate", nlp.rebuild_daily_counts)),
                  CronTrigger.from_crontab(crons["nlp"]), id="nlp")
    sched.add_job(lambda: run_task("trends", trends.detect),
                  CronTrigger.from_crontab(crons["trends"]), id="trends")
    sched.add_job(lambda: run_task("reports", reporter.generate_all),
                  CronTrigger.from_crontab(crons["report_weekly"]), id="report_weekly")
    log.info(f"orchestrator daemon started with schedules: {crons}")
    sched.start()


def health() -> list[dict]:
    """Last run per task — the basis for monitoring dashboards/alerts."""
    from sqlalchemy import desc, select
    with session() as sess:
        rows = sess.execute(select(TaskRun).order_by(desc(TaskRun.id)).limit(30)).scalars().all()
        return [{"task": r.task, "status": r.status, "started": str(r.started_at),
                 "retries": r.retries, "detail": (r.detail or "")[:120]} for r in rows]

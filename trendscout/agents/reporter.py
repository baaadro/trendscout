"""Report Generation Agent.

Builds one canonical report model per window, then renders it three ways:
HTML (Jinja2 + Chart.js), PDF (reportlab), Excel (openpyxl multi-sheet).
"""
from __future__ import annotations

import datetime as dt
from collections import defaultdict

from jinja2 import Environment, FileSystemLoader
from sqlalchemy import func, select

from ..config import REPORTS_DIR, TEMPLATES_DIR, settings
from ..db import EntityDailyCount, Signal, TrendSnapshot, session
from ..utils.logging import get_logger
from .genai import generate_narrative, pretty_name

log = get_logger("agent.reporter")

SECTION_TYPES = [("garment", "Style & Garment Trends"), ("color", "Color Trends"),
                 ("material", "Fabric Trends"), ("style", "Aesthetic Trends"),
                 ("brand", "Brand Mentions"), ("hashtag", "Hashtag Trends")]


def _snap_dict(s: TrendSnapshot) -> dict:
    return {"name": pretty_name(s.canonical), "canonical": s.canonical,
            "type": s.entity_type, "lifecycle": s.lifecycle, "z": s.z_score,
            "velocity": s.velocity_wow, "accel": s.acceleration,
            "mentions": s.mentions_window, "confidence": s.confidence,
            "sentiment": s.sentiment_avg, "breadth": s.breadth_sources,
            "share_now": s.share_now, "share_baseline": s.share_baseline}


def build_report_model(window_end: dt.date | None = None) -> dict:
    top_n = settings()["report"]["top_n"]
    with session() as sess:
        if window_end is None:
            window_end = sess.execute(select(func.max(TrendSnapshot.window_end))).scalar()
        if window_end is None:
            raise RuntimeError("No trend snapshots yet — run the pipeline first.")

        sections = {}
        for etype, label in SECTION_TYPES:
            snaps = sess.execute(
                select(TrendSnapshot)
                .where(TrendSnapshot.window_end == window_end,
                       TrendSnapshot.geo_country == "*",
                       TrendSnapshot.entity_type == etype)
                .order_by(TrendSnapshot.z_score.desc()).limit(top_n)
            ).scalars().all()
            sections[etype] = {"label": label, "rows": [_snap_dict(s) for s in snaps]}

        overall = sorted(
            (r for et in ("garment", "color", "material", "style") for r in sections[et]["rows"]),
            key=lambda r: r["z"], reverse=True)[:top_n]

        # geographic insight: top rising entity per country
        win_start = dt.datetime.combine(window_end - dt.timedelta(days=6), dt.time.min)
        geo_rows = sess.execute(
            select(Signal.geo_country, Signal.canonical, func.count())
            .where(Signal.ts >= win_start, Signal.geo_country != "*",
                   Signal.entity_type.in_(("garment", "color", "style")))
            .group_by(Signal.geo_country, Signal.canonical)
        ).all()
        per_geo: dict = defaultdict(list)
        for g, c, n in geo_rows:
            per_geo[g].append((n, c))
        geo_insights = [{"country": g, "top": [{"name": pretty_name(c), "mentions": n}
                                               for n, c in sorted(v, reverse=True)[:3]]}
                        for g, v in sorted(per_geo.items(), key=lambda kv: -sum(n for n, _ in kv[1]))][:8]

        # 10-week time series for top 6 overall entities (charts)
        chart_entities = [r["canonical"] for r in overall[:6]]
        start = window_end - dt.timedelta(days=69)
        ts_rows = sess.execute(
            select(EntityDailyCount).where(
                EntityDailyCount.geo_country == "*",
                EntityDailyCount.canonical.in_(chart_entities),
                EntityDailyCount.day >= start)
        ).scalars().all()
        series: dict = {c: {} for c in chart_entities}
        for r in ts_rows:
            if r.total_docs_day:
                series[r.canonical][str(r.day)] = round(100 * r.mentions / r.total_docs_day, 2)
        days = [str(start + dt.timedelta(days=i)) for i in range(70)]
        chart = {"labels": days,
                 "datasets": [{"label": pretty_name(c),
                               "data": [series[c].get(d, 0) for d in days]} for c in chart_entities]}

        narrative = generate_narrative(window_end)
        corpus = sess.execute(
            select(func.count()).select_from(EntityDailyCount)
            .where(EntityDailyCount.canonical == None)  # noqa: E711 placeholder
        ).scalar()  # not used; keep model lean
        return {"window_end": str(window_end), "generated_at": dt.datetime.utcnow().isoformat(),
                "overall": overall, "sections": sections, "geo_insights": geo_insights,
                "chart": chart, "narrative": narrative}


def render_html(model: dict) -> str:
    env = Environment(loader=FileSystemLoader(TEMPLATES_DIR), autoescape=True)
    html = env.get_template("report.html.j2").render(r=model)
    path = REPORTS_DIR / f"trendscout_report_{model['window_end']}.html"
    path.write_text(html, encoding="utf-8")
    return str(path)


def render_excel(model: dict) -> str:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill("solid", fgColor="1F2937")

    def sheet(ws, title, rows):
        ws.title = title[:31]
        cols = ["Rank", "Name", "Lifecycle", "Z-score", "Velocity WoW", "Mentions",
                "Sentiment", "Confidence"]
        for j, c in enumerate(cols, 1):
            cell = ws.cell(1, j, c)
            cell.font, cell.fill = header_font, header_fill
        for i, r in enumerate(rows, 2):
            ws.cell(i, 1, i - 1)
            ws.cell(i, 2, r["name"])
            ws.cell(i, 3, r["lifecycle"])
            ws.cell(i, 4, r["z"])
            ws.cell(i, 5, r["velocity"])
            ws.cell(i, 6, r["mentions"])
            ws.cell(i, 7, r["sentiment"])
            ws.cell(i, 8, r["confidence"])
            vel = ws.cell(i, 5)
            vel.fill = PatternFill("solid", fgColor="D1FAE5" if (r["velocity"] or 0) > 0 else "FEE2E2")
        for j in range(1, 9):
            ws.column_dimensions[get_column_letter(j)].width = 16

    sheet(wb.active, "Trend Rankings", model["overall"])
    for etype, _ in SECTION_TYPES:
        sec = model["sections"][etype]
        sheet(wb.create_sheet(), sec["label"], sec["rows"])
    ws = wb.create_sheet("Geographic Insights")
    ws.append(["Country", "Top 1", "Top 2", "Top 3"])
    for c in ws[1]:
        c.font, c.fill = header_font, header_fill
    for g in model["geo_insights"]:
        ws.append([g["country"]] + [f"{t['name']} ({t['mentions']})" for t in g["top"]])
    ws = wb.create_sheet("AI Recommendations")
    ws.append(["Trend", "Horizon (weeks)", "Recommendation", "Confidence"])
    for c in ws[1]:
        c.font, c.fill = header_font, header_fill
    for p in model["narrative"]["predictions"]:
        ws.append([p["trend"], p["horizon_weeks"], p["recommendation"], p["confidence"]])
    path = REPORTS_DIR / f"trendscout_report_{model['window_end']}.xlsx"
    wb.save(path)
    return str(path)


def render_pdf(model: dict) -> str:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    path = REPORTS_DIR / f"trendscout_report_{model['window_end']}.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1x", parent=ss["Title"], textColor=colors.HexColor("#111827"))
    body = ParagraphStyle("bodyx", parent=ss["BodyText"], leading=15)
    flow = [Paragraph("TrendScout — Weekly Fashion Trend Intelligence", h1),
            Paragraph(f"Window ending {model['window_end']} · generated "
                      f"{model['generated_at'][:16]}Z · narrative mode: "
                      f"{model['narrative']['mode']}", ss["Italic"]),
            Spacer(1, 12),
            Paragraph("Executive Summary", ss["Heading2"]),
            Paragraph(model["narrative"]["executive_summary"], body),
            Spacer(1, 10), Paragraph("Top Trends", ss["Heading2"])]
    data = [["#", "Trend", "Type", "Lifecycle", "Z", "Vel WoW", "Conf."]]
    for i, r in enumerate(model["overall"][:12], 1):
        data.append([i, r["name"], r["type"], r["lifecycle"], f"{r['z']:.1f}",
                     f"{(r['velocity'] or 0):+.0%}", f"{r['confidence']:.0f}"])
    table = Table(data, colWidths=[1 * cm, 4.5 * cm, 2.2 * cm, 2.6 * cm, 1.6 * cm, 2.2 * cm, 1.6 * cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111827")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#D1D5DB")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F4F6")])]))
    flow.append(table)
    flow += [Spacer(1, 12), Paragraph("Week-over-Week Comparison", ss["Heading2"]),
             Paragraph(model["narrative"]["comparison"], body),
             Spacer(1, 12), Paragraph("Trend Drivers (hypotheses)", ss["Heading2"])]
    for d in model["narrative"]["drivers"][:6]:
        flow.append(Paragraph(f"<b>{d['trend']}</b> — {d['driver']} "
                              f"<i>(confidence {d['confidence']:.0f})</i>", body))
    flow += [Spacer(1, 12), Paragraph("Outlook & Recommendations", ss["Heading2"])]
    for p in model["narrative"]["predictions"][:8]:
        flow.append(Paragraph(f"<b>{p['trend']}</b> ({p['horizon_weeks']}w, "
                              f"conf {p['confidence']:.0f}): {p['recommendation']}", body))
    doc.build(flow)
    return str(path)


def generate_all(window_end: dt.date | None = None) -> dict:
    model = build_report_model(window_end)
    paths = {"html": render_html(model), "xlsx": render_excel(model), "pdf": render_pdf(model)}
    log.info(f"reports generated: {paths}")
    return paths


# ---------------------------------------------------------------------------
# Feature 5 — Executive visual PDF: charts only, minimal text, for presentation.
# ---------------------------------------------------------------------------
def _fetch_snapshots(window_end=None):
    from sqlalchemy import func, select
    from ..db import TrendSnapshot, session
    with session() as sess:
        if window_end is None:
            window_end = sess.execute(select(func.max(TrendSnapshot.window_end))).scalar()
        rows = sess.execute(
            select(TrendSnapshot).where(TrendSnapshot.window_end == window_end,
                                        TrendSnapshot.geo_country == "*",
                                        TrendSnapshot.entity_type != "keyword")).scalars().all()
    return window_end, [_snap_dict(s) for s in rows]


def generate_executive_pdf(window_end: dt.date | None = None) -> str:
    """Graphs-only executive report (feature 5). Returns the PDF path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    window_end, rows = _fetch_snapshots(window_end)
    if not rows:
        raise RuntimeError("No trend snapshots — run the pipeline first.")

    INK, UP, DOWN, ACC = "#0F172A", "#059669", "#DC2626", "#4F46E5"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#CBD5E1",
                         "axes.grid": True, "grid.color": "#EEF2F7", "figure.dpi": 130})

    def hbar(ax, items, value, title, color, fmt="{:.1f}"):
        items = items[:10][::-1]
        labels = [r["name"] for r in items]
        vals = [(r[value] or 0) for r in items]
        cols = color if isinstance(color, str) else [color(v) for v in vals]
        ax.barh(labels, vals, color=cols)
        ax.set_title(title, fontsize=11, fontweight="bold", color=INK, loc="left")
        for i, v in enumerate(vals):
            ax.text(v, i, " " + fmt.format(v), va="center",
                    ha="left" if v >= 0 else "right", fontsize=8, color=INK)
        ax.spines[["top", "right"]].set_visible(False)

    by_z = sorted(rows, key=lambda r: r["z"], reverse=True)
    growing = sorted([r for r in rows if (r["velocity"] or 0) > 0 and r["lifecycle"] in
                      ("emerging", "rising")], key=lambda r: r["velocity"], reverse=True)
    declining = sorted([r for r in rows if (r["velocity"] or 0) < 0],
                       key=lambda r: r["velocity"])
    least = sorted([r for r in rows if r["lifecycle"] in ("stable", "dormant")],
                   key=lambda r: r["mentions"])
    colors_ = sorted([r for r in rows if r["type"] == "color"], key=lambda r: r["mentions"], reverse=True)
    mats = sorted([r for r in rows if r["type"] == "material"], key=lambda r: r["mentions"], reverse=True)
    brands = sorted([r for r in rows if r["type"] == "brand"], key=lambda r: r["mentions"], reverse=True)

    path = REPORTS_DIR / f"trendscout_executive_{window_end}.pdf"
    with PdfPages(path) as pdf:
        # Cover
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.5, 0.62, "TrendScout", ha="center", fontsize=44, fontweight="bold", color=INK)
        fig.text(0.5, 0.54, "Executive Fashion Trend Report", ha="center", fontsize=18, color=ACC)
        fig.text(0.5, 0.47, f"Week ending {window_end}", ha="center", fontsize=13, color="#475569")
        em = len([r for r in rows if r["lifecycle"] == "emerging"])
        ri = len([r for r in rows if r["lifecycle"] == "rising"])
        de = len(declining)
        fig.text(0.5, 0.34, f"{em} emerging   ·   {ri} rising   ·   {de} declining",
                 ha="center", fontsize=14, color=INK)
        fig.text(0.5, 0.06, "Corpus-share normalized · confidence-weighted · multilingual (EN/FR/AR/Darija)",
                 ha="center", fontsize=9, color="#94A3B8")
        plt.axis("off"); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # Page 1: rankings + momentum
        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27)); fig.subplots_adjust(hspace=0.35, wspace=0.3)
        hbar(axes[0, 0], by_z, "z", "Most Popular Trends (z-score)", ACC)
        hbar(axes[0, 1], growing, "velocity", "Fastest Growing (WoW)", UP, fmt="{:+.0%}")
        hbar(axes[1, 0], declining, "velocity", "Declining Trends (WoW)", DOWN, fmt="{:+.0%}")
        hbar(axes[1, 1], least, "mentions", "Least Active (stable/dormant)", "#94A3B8", fmt="{:.0f}")
        fig.suptitle("Trend Rankings", fontsize=14, fontweight="bold", color=INK, x=0.12, y=0.98)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # Page 2: category analysis
        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27)); fig.subplots_adjust(hspace=0.35, wspace=0.3)
        hbar(axes[0, 0], colors_, "mentions", "Color Analysis (mentions)", ACC, fmt="{:.0f}")
        hbar(axes[0, 1], mats, "mentions", "Material Analysis (mentions)", "#0891B2", fmt="{:.0f}")
        hbar(axes[1, 0], brands, "mentions", "Brand Analysis (mentions)", INK, fmt="{:.0f}")
        # lifecycle distribution donut
        from collections import Counter
        dist = Counter(r["lifecycle"] for r in rows)
        order = ["emerging", "rising", "peaking", "stable", "declining", "dormant"]
        cmap = {"emerging": UP, "rising": "#2563EB", "peaking": "#B45309",
                "stable": "#64748B", "declining": DOWN, "dormant": "#CBD5E1"}
        labels = [k for k in order if dist.get(k)]
        axes[1, 1].pie([dist[k] for k in labels], labels=labels, autopct="%1.0f%%",
                       colors=[cmap[k] for k in labels], wedgeprops=dict(width=0.42),
                       textprops={"fontsize": 8})
        axes[1, 1].set_title("Lifecycle Distribution", fontsize=11, fontweight="bold",
                             color=INK, loc="left")
        fig.suptitle("Category Analysis", fontsize=14, fontweight="bold", color=INK, x=0.13, y=0.98)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

        # Page 3: weekly summary (one tight paragraph, chart-adjacent)
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.08, 0.92, "Weekly Trend Summary", fontsize=14, fontweight="bold", color=INK)
        top_em = ", ".join(r["name"] for r in by_z if r["lifecycle"] == "emerging")[:120] or "none"
        lines = [f"Top emerging: {top_em}.",
                 f"Fastest growing: {', '.join(r['name'] for r in growing[:5]) or 'none'}.",
                 f"Cooling: {', '.join(r['name'] for r in declining[:5]) or 'none'}.",
                 f"Leading colour: {colors_[0]['name'] if colors_ else '—'} · "
                 f"fabric: {mats[0]['name'] if mats else '—'} · brand: {brands[0]['name'] if brands else '—'}."]
        for i, ln in enumerate(lines):
            fig.text(0.08, 0.82 - i * 0.07, ln, fontsize=11, color="#1F2937")
        ax = fig.add_axes([0.08, 0.1, 0.84, 0.42])
        hbar(ax, by_z, "confidence", "Confidence of Top Trends", ACC, fmt="{:.0f}")
        plt.axis("on")
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

    log.info(f"executive PDF generated: {path}")
    return str(path)

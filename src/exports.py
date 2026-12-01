"""Safe exports for evaluation records and summary reports."""

from __future__ import annotations

import html
import json
import re

import pandas as pd

from src.reporting import build_detailed_report, build_summary

FORMULA_PREFIX = re.compile(r"^\s*[=+@\-\t\r]")


def protect_spreadsheet_formulas(frame: pd.DataFrame) -> pd.DataFrame:
    """Prefix risky text cells so spreadsheet programs do not execute formulas."""
    safe = frame.copy()
    for column in safe.columns:
        if pd.api.types.is_object_dtype(safe[column]) or pd.api.types.is_string_dtype(safe[column]):
            safe[column] = safe[column].map(
                lambda value: "'" + value if isinstance(value, str) and FORMULA_PREFIX.match(value) else value
            )
    return safe


def csv_bytes(frame: pd.DataFrame) -> bytes:
    """Return UTF-8 CSV bytes with spreadsheet formula protection."""
    return protect_spreadsheet_formulas(frame).to_csv(index=False).encode("utf-8-sig")


def summary_json_bytes(evaluated: pd.DataFrame) -> bytes:
    """Return a formatted UTF-8 JSON summary."""
    return json.dumps(build_summary(evaluated), indent=2, ensure_ascii=False).encode("utf-8")



def detailed_report_json_bytes(
    evaluated: pd.DataFrame,
    weights: dict[str, float] | None = None,
    adjudications: list[dict[str, object]] | None = None,
) -> bytes:
    """Return the complete evaluation report as formatted UTF-8 JSON."""
    report = build_detailed_report(evaluated, weights, adjudications)
    return json.dumps(report, indent=2, ensure_ascii=False, default=str).encode("utf-8")


def html_report_bytes(
    evaluated: pd.DataFrame,
    weights: dict[str, float] | None = None,
    adjudications: list[dict[str, object]] | None = None,
) -> bytes:
    """Return a self-contained, print-friendly HTML evaluation report."""
    report = build_detailed_report(evaluated, weights, adjudications)
    summary = report["summary"]

    def render_table(records: list[dict[str, object]], empty_message: str) -> str:
        if not records:
            return f'<p class="empty">{html.escape(empty_message)}</p>'
        return pd.DataFrame(records).to_html(
            index=False,
            escape=True,
            border=0,
            classes="report-table",
        )

    cards = [
        ("Review records", summary["review_records"]),
        ("Unique responses", summary["unique_responses"]),
        ("Unique models", summary["unique_models"]),
        ("Mean human score", summary["mean_weighted_score"] if summary["mean_weighted_score"] is not None else "—"),
        ("Records with flags", summary["records_with_flags"]),
    ]
    card_html = "".join(
        f'<div class="metric"><span>{html.escape(str(label))}</span>'
        f'<strong>{html.escape(str(value))}</strong></div>'
        for label, value in cards
    )
    sections = [
        ("Executive summary", render_table([summary], "No summary metrics available.")),
        ("Active rubric weights", render_table(
            [{"dimension": key, "normalised_weight": value} for key, value in report["rubric_weights"].items()],
            "No rubric weights available.",
        )),
        ("Model and version comparison", render_table(report["model_comparison"], "No model comparison data available.")),
        ("Reviewer agreement", render_table(report["reviewer_agreement"], "No matched reviewer ratings available.")),
        ("Reviewer alignment", render_table(report["reviewer_alignment"], "No matched reviewer ratings available.")),
        ("Heuristic review flags", render_table(report["flagged_records"], "No records were flagged.")),
        ("Adjudication log", render_table(report["adjudications"], "No adjudication notes were recorded.")),
    ]
    section_html = "".join(
        f'<section><h2>{html.escape(title)}</h2>{table}</section>'
        for title, table in sections
    )
    interpretation = html.escape(str(report["interpretation"]))
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Evaluation and QA Report</title>
<style>
:root{{--ink:#17243a;--muted:#68778d;--line:#e5eaf1;--canvas:#f5f7fb;--accent:#315b91}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--canvas);color:var(--ink);font:14px/1.6 Inter,Arial,sans-serif}}
main{{max-width:1180px;margin:32px auto;padding:0 22px 48px}}
header{{padding:30px 34px;border-radius:20px;background:linear-gradient(125deg,#17243a,#315b91);color:#fff}}
header .eyebrow{{font-size:10px;font-weight:800;letter-spacing:.16em;text-transform:uppercase;color:#b9cbe1}}
h1{{font-size:30px;line-height:1.15;margin:10px 0}}
header p{{max-width:760px;color:#d8e3ef;margin:8px 0 0}}
.metrics{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin:18px 0}}
.metric,section{{background:#fff;border:1px solid var(--line);border-radius:14px}}
.metric{{padding:15px}}
.metric span{{display:block;color:var(--muted);font-size:10px;font-weight:700}}
.metric strong{{display:block;font-size:22px;margin-top:5px}}
section{{padding:20px;margin:14px 0;overflow:hidden}}
h2{{font-size:17px;margin:0 0 13px}}
.report-table{{width:100%;border-collapse:collapse;font-size:11px;overflow-wrap:anywhere}}
.report-table th{{text-align:left;background:#f1f5fa;color:#526176;font-size:9px;letter-spacing:.04em;text-transform:uppercase}}
.report-table th,.report-table td{{padding:9px 10px;border-bottom:1px solid #e9eef4;vertical-align:top}}
.report-table tr:last-child td{{border-bottom:0}}
.empty{{color:var(--muted);padding:12px;background:#f7f9fc;border-radius:9px}}
.notice{{padding:15px;border-left:3px solid #d8ac58;background:#fff9ec;color:#69552f;border-radius:8px}}
footer{{color:var(--muted);font-size:11px;margin-top:22px}}
@media(max-width:800px){{.metrics{{grid-template-columns:repeat(2,minmax(0,1fr))}}main{{padding:0 12px 30px}}header{{padding:24px}}h1{{font-size:25px}}section{{padding:13px;overflow-x:auto}}}}
@media print{{body{{background:#fff}}main{{max-width:none;margin:0;padding:0}}header{{print-color-adjust:exact;-webkit-print-color-adjust:exact}}section,.metric{{break-inside:avoid;box-shadow:none}}}}
</style>
</head>
<body>
<main>
<header>
<div class="eyebrow">Evaluation Workbench · Human-in-the-loop QA</div>
<h1>AI Evaluation and Quality Assurance Report</h1>
<p>Structured human assessment, descriptive model comparisons and reviewer consistency diagnostics.</p>
</header>
<div class="metrics">{card_html}</div>
{section_html}
<div class="notice">{interpretation}</div>
<footer>Generated from the current Streamlit session. Human ratings and reviewer alignment are descriptive and do not establish factual correctness or certify safety. Export your source records separately if you need the underlying review-level data.</footer>
</main>
</body>
</html>"""
    return document.encode("utf-8")

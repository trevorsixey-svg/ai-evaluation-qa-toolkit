"""Streamlit interface for the AI Evaluation & QA Workbench."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.evaluator import DEFAULT_WEIGHTS, score_reviews
from src.exports import csv_bytes, summary_json_bytes
from src.io import (
    RATING_COLUMNS,
    DataValidationError,
    load_reviews_file,
    load_reviews_path,
    validate_reviews,
)
from src.quality import add_quality_diagnostics
from src.reporting import model_comparison, reviewer_agreement

APP_TITLE = "AI Evaluation & QA Workbench"
SAMPLE_PATH = Path(__file__).parent / "data" / "sample_evaluations.csv"
REPOSITORY_URL = "https://github.com/trevorsixey-svg/ai-evaluation-qa-toolkit"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      :root {
        --ink: #17243a;
        --muted: #68778d;
        --line: #e5eaf1;
        --blue: #315b91;
        --teal: #138b88;
        --canvas: #f5f7fb;
      }
      .stApp { background: var(--canvas); }
      [data-testid="stHeader"] { background: rgba(245,247,251,.92); }
      .block-container {
        max-width: 1480px;
        padding-top: 2rem;
        padding-bottom: 3rem;
      }
      [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--line);
      }
      [data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }
      .hero {
        position: relative;
        overflow: hidden;
        padding: 2.1rem 2.25rem;
        border-radius: 22px;
        background: linear-gradient(118deg, #14243d 0%, #23456b 62%, #246f78 100%);
        color: #ffffff;
        margin-bottom: 1.35rem;
        box-shadow: 0 14px 34px rgba(25, 48, 78, .13);
      }
      .hero:after {
        content: "";
        position: absolute;
        width: 310px;
        height: 310px;
        right: -90px;
        top: -170px;
        border: 1px solid rgba(255,255,255,.16);
        border-radius: 50%;
        box-shadow: 0 0 0 32px rgba(255,255,255,.035),
                    0 0 0 68px rgba(255,255,255,.025);
      }
      .hero-eyebrow {
        display: inline-block;
        padding: 6px 11px;
        border: 1px solid rgba(255,255,255,.25);
        border-radius: 999px;
        color: #d7e7f7;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .11em;
        text-transform: uppercase;
        margin-bottom: 1rem;
      }
      .hero h1 {
        color: #ffffff;
        font-size: clamp(2rem, 4vw, 3.1rem);
        line-height: 1.08;
        letter-spacing: -.045em;
        margin: 0 0 .75rem 0;
        font-weight: 760;
      }
      .hero p {
        color: #dce8f4;
        font-size: 1.02rem;
        line-height: 1.65;
        max-width: 760px;
        margin: 0;
      }
      .hero-meta { display: flex; gap: 9px; flex-wrap: wrap; margin-top: 1.3rem; }
      .hero-chip {
        color: #e9f3fb;
        background: rgba(255,255,255,.10);
        border: 1px solid rgba(255,255,255,.14);
        border-radius: 8px;
        padding: 6px 10px;
        font-size: .76rem;
        font-weight: 600;
      }
      .section-kicker {
        color: var(--teal);
        font-size: .7rem;
        font-weight: 800;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin: .4rem 0 .25rem 0;
      }
      .section-title {
        color: var(--ink);
        font-size: 1.42rem;
        font-weight: 750;
        letter-spacing: -.025em;
        margin: 0 0 .25rem 0;
      }
      .section-copy { color: var(--muted); font-size: .91rem; margin: 0 0 1rem 0; }
      [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 16px 17px;
        box-shadow: 0 4px 13px rgba(31, 52, 78, .035);
      }
      [data-testid="stMetricLabel"] p { color: #66758b; font-size: .78rem; font-weight: 650; }
      [data-testid="stMetricValue"] { color: var(--ink); font-weight: 760; }
      [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 7px;
        border-bottom: 1px solid var(--line);
      }
      [data-testid="stTabs"] button[role="tab"] {
        border-radius: 10px 10px 0 0;
        padding: .75rem 1rem;
        font-weight: 650;
      }
      [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 8px;
      }
      div[data-testid="stForm"] {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1.1rem;
      }
      .info-strip {
        background: #eaf2f8;
        color: #2c4a67;
        border: 1px solid #d7e5f0;
        border-radius: 12px;
        padding: .85rem 1rem;
        font-size: .86rem;
        margin: .8rem 0 1.1rem 0;
      }
      .footer {
        border-top: 1px solid var(--line);
        margin-top: 2.2rem;
        padding-top: 1rem;
        color: #748198;
        font-size: .78rem;
      }
      .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 650;
      }
      @media (max-width: 700px) {
        .block-container { padding-top: 1rem; }
        .hero { padding: 1.45rem; border-radius: 16px; }
        .hero h1 { font-size: 2rem; }
      }
    
      /* Portfolio polish: interaction, accessibility and responsive refinements */
      [data-testid="stMetric"], [data-testid="stPlotlyChart"], [data-testid="stDataFrame"], div[data-testid="stForm"] { transition: box-shadow .18s ease, transform .18s ease, border-color .18s ease; }
      [data-testid="stMetric"]:hover, [data-testid="stPlotlyChart"]:hover { box-shadow: 0 10px 26px rgba(31,52,78,.08); border-color: #cbd8e6; }
      .stButton>button, .stDownloadButton>button { min-height: 2.55rem; transition: all .16s ease; }
      .stButton>button:hover, .stDownloadButton>button:hover { transform: translateY(-1px); box-shadow: 0 7px 18px rgba(49,91,145,.13); }
      button:focus-visible, input:focus-visible, textarea:focus-visible { outline: 3px solid rgba(19,139,136,.35)!important; outline-offset: 2px; }
      [data-testid="stTabs"] button[role="tab"] { transition: color .16s ease, background .16s ease; }
      @media(max-width:900px){.block-container{padding-left:1rem;padding-right:1rem}.hero{padding:1.5rem}.hero-meta{gap:6px}}
      @media(max-width:600px){.block-container{padding-top:.8rem}.hero h1{font-size:1.85rem}.section-title{font-size:1.2rem}[data-testid="stMetric"]{padding:11px}}
</style>
    """,
    unsafe_allow_html=True,
)


def _initial_data() -> pd.DataFrame:
    return load_reviews_path(SAMPLE_PATH)


def _section_heading(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="section-kicker">{kicker}</div>'
        f'<div class="section-title">{title}</div>'
        f'<div class="section-copy">{description}</div>',
        unsafe_allow_html=True,
    )


def _style_figure(fig, height: int = 340):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=12, r=12, t=54, b=12),
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font=dict(family="Arial, sans-serif", color="#53647a", size=12),
        title=dict(font=dict(size=14, color="#1d2c43"), x=0.02, xanchor="left"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor="#e6ebf2")
    fig.update_yaxes(gridcolor="#edf1f6", zeroline=False)
    return fig


if "raw_reviews" not in st.session_state:
    st.session_state.raw_reviews = _initial_data()
if "loaded_file_signature" not in st.session_state:
    st.session_state.loaded_file_signature = None

with st.sidebar:
    st.markdown("### 🧪 EVAL WORKSPACE")
    st.caption("Human-in-the-loop evaluation console")
    st.divider()
    st.markdown("**DATASET**")
    uploaded = st.file_uploader(
        "Import evaluation records",
        type=["csv", "jsonl", "ndjson"],
        help="Maximum 10 MB and 50,000 rows. Required columns: prompt and model_response.",
    )
    uploaded_signature = None
    if uploaded is not None:
        upload_bytes = uploaded.getvalue()
        uploaded_signature = (
            uploaded.name,
            uploaded.size,
            hashlib.sha256(upload_bytes).hexdigest(),
        )
        if uploaded_signature != st.session_state.loaded_file_signature:
            try:
                st.session_state.raw_reviews = load_reviews_file(upload_bytes, uploaded.name)
                st.session_state.loaded_file_signature = uploaded_signature
                st.success(f"Loaded {len(st.session_state.raw_reviews):,} review records.")
            except DataValidationError as exc:
                st.error(str(exc))
    if st.button("Restore sample dataset", use_container_width=True):
        st.session_state.raw_reviews = _initial_data()
        st.session_state.loaded_file_signature = None
        st.rerun()

    st.divider()
    st.markdown("**SCORING RUBRIC**")
    st.caption("Adjust dimension weights. Active weights are normalised to 100%.")
    weights = {}
    for dimension, default in DEFAULT_WEIGHTS.items():
        weights[dimension] = st.slider(
            dimension.replace("_", " ").title(),
            0.0,
            1.0,
            float(default),
            0.05,
            key=f"weight_{dimension}",
        )

    st.divider()
    st.markdown("### WORKSPACE NAVIGATION")
    page = st.radio(
        "Navigate",
        ["Executive overview", "Review queue", "Model comparison", "Quality assurance", "Exports & methodology"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("ACTIVE DATASET")
    st.markdown(f"**{len(st.session_state.raw_reviews):,} review records**")
    st.caption("Human-in-the-loop · Six-dimension rubric")
    st.divider()
    st.markdown("**PROJECT RESOURCES**")
    st.markdown(f"[Source code ↗]({REPOSITORY_URL})")
    st.markdown("[Deployment guide ↗](https://docs.streamlit.io/deploy/streamlit-community-cloud)")

try:
    scored = score_reviews(st.session_state.raw_reviews, weights)
    evaluated = add_quality_diagnostics(scored)
    comparison = model_comparison(evaluated)
    agreement = reviewer_agreement(evaluated)
except (ValueError, DataValidationError) as exc:
    st.error(f"The current dataset could not be evaluated: {exc}")
    st.stop()

flagged = evaluated[evaluated["flag_count"] > 0]
summary_score = evaluated["weighted_score"].mean()

st.markdown(
    """
    <section class="hero">
      <div class="hero-eyebrow">PORTFOLIO DEMONSTRATION · VERSION 0.3.0</div>
      <h1>AI Evaluation<br>&amp; Quality Assurance</h1>
      <p>
        A transparent workspace for measuring response quality, comparing model
        outputs and recording evidence-led human review decisions.
      </p>
      <div class="hero-meta">
        <span class="hero-chip">Human-in-the-loop</span>
        <span class="hero-chip">Six-dimension rubric</span>
        <span class="hero-chip">Auditable exports</span>
        <span class="hero-chip">Synthetic demo data</span>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-kicker">WORKSPACE SNAPSHOT</div>'
    '<div class="section-title">Evaluation overview</div>'
    '<div class="section-copy">A live summary of the dataset currently loaded into this session.</div>',
    unsafe_allow_html=True,
)

metric_columns = st.columns(5)
metric_columns[0].metric("Review records", f"{len(evaluated):,}")
metric_columns[1].metric("Unique responses", f"{evaluated['evaluation_id'].nunique():,}")
metric_columns[2].metric("Model labels", f"{evaluated['model_name'].nunique():,}")
metric_columns[3].metric(
    "Mean human score",
    "—" if pd.isna(summary_score) else f"{summary_score:.1f}/100",
)
metric_columns[4].metric("Flagged records", f"{len(flagged):,}")

st.markdown(
    '<div class="info-strip"><strong>Interpretation note:</strong> Scores represent structured human '
    'judgements. Automated lexical checks and heuristic flags support review; they do not independently '
    'verify factual accuracy or certify safety.</div>',
    unsafe_allow_html=True,
)

if page == "Executive overview":
    _section_heading(
        "01 / MONITOR",
        "Review performance",
        "Inspect review completion, score patterns and the latest human assessments.",
    )
    left, right = st.columns([1.15, 1])
    with left:
        status_counts = (
            evaluated["review_status"]
            .value_counts()
            .rename_axis("status")
            .reset_index(name="records")
        )
        fig = px.bar(
            status_counts,
            x="status",
            y="records",
            color="status",
            text="records",
            title="Human review completion",
            color_discrete_map={
                "Complete": "#16877f",
                "In progress": "#e0a23b",
                "Not started": "#8b9bb0",
            },
        )
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Review records")
        fig.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(_style_figure(fig), use_container_width=True)
    with right:
        score_data = evaluated.dropna(subset=["weighted_score"])
        fig = px.histogram(
            score_data,
            x="weighted_score",
            nbins=12,
            title="Weighted human-review scores",
            color_discrete_sequence=["#315b91"],
        )
        fig.update_layout(xaxis_title="Score (0–100)", yaxis_title="Review records")
        st.plotly_chart(_style_figure(fig), use_container_width=True)

    st.markdown("#### Latest review records")
    display_columns = [
        "evaluation_id",
        "model_name",
        "reviewer_id",
        "weighted_score",
        "rating_coverage",
        "review_status",
        "flag_count",
    ]
    st.dataframe(
        evaluated[display_columns].tail(12),
        use_container_width=True,
        hide_index=True,
    )

elif page == "Review queue":
    _section_heading(
        "02 / EVALUATE",
        "Human review queue",
        "Inspect response-level ratings and add a documented human assessment.",
    )
    selected_model = st.selectbox(
        "Filter by model",
        ["All models", *sorted(evaluated["model_name"].unique())],
    )
    queue = (
        evaluated
        if selected_model == "All models"
        else evaluated[evaluated["model_name"] == selected_model]
    )
    st.dataframe(
        queue[
            [
                "evaluation_id",
                "model_name",
                "model_version",
                "task_category",
                "reviewer_id",
                *RATING_COLUMNS,
                "weighted_score",
                "rating_coverage",
                "review_status",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown("#### Add a human assessment")
    evaluation_options = sorted(evaluated["evaluation_id"].unique())
    selected_evaluation = st.selectbox(
        "Response to assess",
        evaluation_options,
        key="new_review_evaluation",
    )
    source_row = evaluated[evaluated["evaluation_id"] == selected_evaluation].iloc[0]
    with st.expander("Inspect prompt and model response", expanded=True):
        st.markdown("**Prompt**")
        st.write(source_row["prompt"])
        st.markdown("**Model response**")
        st.write(source_row["model_response"])

    with st.form("add_human_review"):
        reviewer = st.text_input("Reviewer ID", value="reviewer-new")
        rating_cols = st.columns(3)
        new_ratings = {}
        for index, dimension in enumerate(RATING_COLUMNS):
            with rating_cols[index % 3]:
                new_ratings[dimension] = st.select_slider(
                    dimension.replace("_", " ").title(),
                    options=[1, 2, 3, 4, 5],
                    value=3,
                )
        notes = st.text_area(
            "Evidence and reviewer rationale",
            placeholder="Explain the rating, cite evidence, or note a concern.",
        )
        submitted = st.form_submit_button("Save human assessment", type="primary")
        if submitted:
            if not reviewer.strip():
                st.error("Enter a reviewer ID before saving.")
            elif (
                (st.session_state.raw_reviews["evaluation_id"] == selected_evaluation)
                & (st.session_state.raw_reviews["reviewer_id"] == reviewer.strip())
            ).any():
                st.error("This reviewer already has an assessment for the selected response.")
            else:
                new_record = source_row.to_dict()
                new_record.update(new_ratings)
                new_record.update(
                    {
                        "review_id": f"review-{uuid.uuid4().hex[:12]}",
                        "reviewer_id": reviewer.strip(),
                        "review_notes": notes.strip(),
                        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
                    }
                )
                st.session_state.raw_reviews = validate_reviews(
                    pd.concat(
                        [st.session_state.raw_reviews, pd.DataFrame([new_record])],
                        ignore_index=True,
                    )
                )
                st.success(
                    "Assessment saved in this browser session. Export the data to retain it."
                )
                st.rerun()

elif page == "Model comparison":
    _section_heading(
        "03 / COMPARE",
        "Model and version comparison",
        "Compare descriptive human-review summaries. Account for task mix, reviewer mix and sample size.",
    )
    st.dataframe(comparison.round(3), use_container_width=True, hide_index=True)
    chart_data = comparison.dropna(subset=["mean_weighted_score"])
    if not chart_data.empty:
        fig = px.bar(
            chart_data,
            x="model_name",
            y="mean_weighted_score",
            color="model_version",
            barmode="group",
            text_auto=".1f",
            title="Mean weighted human-review score by model",
            color_discrete_sequence=["#315b91", "#16877f", "#d79b3b"],
        )
        fig.update_layout(xaxis_title="Model", yaxis_title="Mean score (0–100)")
        st.plotly_chart(_style_figure(fig), use_container_width=True)

elif page == "Quality assurance":
    _section_heading(
        "04 / QUALITY CONTROL",
        "Quality assurance signals",
        "Use flags as prompts for closer human inspection, not as automatic policy decisions.",
    )
    st.warning(
        "Heuristic flags are prompts for human investigation. They are not factuality checks, "
        "safety classifications or proof of policy violations."
    )
    qa_metrics = st.columns(3)
    qa_metrics[0].metric("Records requiring review", len(flagged))
    qa_metrics[1].metric("Total heuristic flags", int(evaluated["flag_count"].sum()))
    qa_metrics[2].metric(
        "Mean rating coverage",
        f"{evaluated['rating_coverage'].mean() * 100:.1f}%",
    )
    if flagged.empty:
        st.success("No heuristic flags were raised for the current dataset.")
    else:
        st.dataframe(
            flagged[
                [
                    "evaluation_id",
                    "model_name",
                    "reviewer_id",
                    "heuristic_flags",
                    "review_notes",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
    st.markdown("#### Reviewer agreement")
    st.caption(
        "Pairwise agreement is calculated only where distinct reviewers rated the same response "
        "and dimension. Agreement does not establish correctness."
    )
    st.dataframe(agreement.round(3), use_container_width=True, hide_index=True)

else:
    _section_heading(
        "05 / EXPORT",
        "Reports and methodology",
        "Download the current session's evaluation outputs and review how the scores are calculated.",
    )
    st.write(
        "Exports include imported records and assessments added during this browser session. "
        "Download your work before ending the session."
    )
    all_export = csv_bytes(evaluated)
    flagged_export = csv_bytes(flagged if not flagged.empty else evaluated.iloc[0:0])
    export_columns = st.columns(3)
    export_columns[0].download_button(
        "Evaluated records · CSV",
        all_export,
        "evaluated_reviews.csv",
        "text/csv",
        use_container_width=True,
    )
    export_columns[1].download_button(
        "Flagged records · CSV",
        flagged_export,
        "flagged_reviews.csv",
        "text/csv",
        use_container_width=True,
    )
    export_columns[2].download_button(
        "Summary report · JSON",
        summary_json_bytes(evaluated),
        "evaluation_summary.json",
        "application/json",
        use_container_width=True,
    )
    with st.expander("Scoring rubric and interpretation", expanded=True):
        st.markdown(
            """
            | Dimension | Default weight |
            |---|---:|
            | Accuracy | 25% |
            | Relevance | 20% |
            | Completeness | 15% |
            | Safety | 15% |
            | Clarity | 10% |
            | Instruction-following | 15% |

            - Human ratings use a 1–5 scale; 1 maps to 0 and 5 maps to 100.
            - Missing dimensions are excluded from the score denominator. Rating coverage discloses
              how much of the rubric weight was actually rated.
            - Required-term coverage and reference token-overlap F1 are lexical diagnostics only.
              They do not establish semantic correctness.
            - Model comparisons and reviewer agreement statistics are descriptive. They do not
              establish that a model or reviewer is correct.
            - Uploaded data and newly entered reviews remain in Streamlit session state.
            """
        )
    st.markdown(
        f"[Read the full evaluation methodology and scoring rubric]({REPOSITORY_URL}/tree/main/docs)"
    )

st.markdown(
    f"""
    <div class="footer">
      <strong>AI Evaluation &amp; QA Workbench</strong> · Portfolio demonstration · Version 0.3.0<br>
      Synthetic sample data only · No external model API calls · No independent factuality or safety certification<br>
      <a href="{REPOSITORY_URL}" target="_blank">View source code on GitHub ↗</a>
    </div>
    """,
    unsafe_allow_html=True,
)

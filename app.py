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

st.set_page_config(page_title=APP_TITLE, page_icon="🧪", layout="wide")
st.title("🧪 AI Evaluation & QA Workbench")
st.caption("A transparent, human-centred workspace for reviewing AI-generated responses and documenting quality decisions.")


def _initial_data() -> pd.DataFrame:
    return load_reviews_path(SAMPLE_PATH)


if "raw_reviews" not in st.session_state:
    st.session_state.raw_reviews = _initial_data()
if "loaded_file_signature" not in st.session_state:
    st.session_state.loaded_file_signature = None

with st.sidebar:
    st.header("Workspace controls")
    uploaded = st.file_uploader("Import evaluation records", type=["csv", "jsonl", "ndjson"], help="Maximum 10 MB and 50,000 rows. Required columns: prompt and model_response.")
    uploaded_signature = None
    if uploaded is not None:
        upload_bytes = uploaded.getvalue()
        uploaded_signature = (uploaded.name, uploaded.size, hashlib.sha256(upload_bytes).hexdigest())
        if uploaded_signature != st.session_state.loaded_file_signature:
            try:
                st.session_state.raw_reviews = load_reviews_file(upload_bytes, uploaded.name)
                st.session_state.loaded_file_signature = uploaded_signature
                st.success(f"Loaded {len(st.session_state.raw_reviews):,} review records.")
            except DataValidationError as exc:
                st.error(str(exc))
    if st.button("Restore included sample dataset", use_container_width=True):
        st.session_state.raw_reviews = _initial_data()
        st.session_state.loaded_file_signature = uploaded_signature
        st.rerun()

    st.divider()
    st.subheader("Rubric weights")
    st.caption("Weights are normalised automatically. A zero weight excludes a dimension from the overall score.")
    weights = {}
    for dimension, default in DEFAULT_WEIGHTS.items():
        weights[dimension] = st.slider(
            dimension.replace("_", " ").title(), 0.0, 1.0, float(default), 0.05,
            key=f"weight_{dimension}",
        )

try:
    scored = score_reviews(st.session_state.raw_reviews, weights)
    evaluated = add_quality_diagnostics(scored)
    comparison = model_comparison(evaluated)
    agreement = reviewer_agreement(evaluated)
except (ValueError, DataValidationError) as exc:
    st.error(f"The current dataset could not be evaluated: {exc}")
    st.stop()

metric_columns = st.columns(5)
summary_score = evaluated["weighted_score"].mean()
metric_columns[0].metric("Review records", f"{len(evaluated):,}")
metric_columns[1].metric("Unique responses", f"{evaluated['evaluation_id'].nunique():,}")
metric_columns[2].metric("Models", f"{evaluated['model_name'].nunique():,}")
metric_columns[3].metric("Mean human score", "—" if pd.isna(summary_score) else f"{summary_score:.1f}/100")
metric_columns[4].metric("Flagged records", f"{int((evaluated['flag_count'] > 0).sum()):,}")

overview_tab, reviews_tab, comparison_tab, qa_tab, exports_tab = st.tabs([
    "Overview", "Review queue", "Model comparison", "Quality assurance", "Exports & methodology"
])

with overview_tab:
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Review status")
        status_counts = evaluated["review_status"].value_counts().rename_axis("status").reset_index(name="records")
        fig = px.bar(status_counts, x="status", y="records", color="status", text="records", title="Human review completion")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Review records")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Score distribution")
        fig = px.histogram(evaluated.dropna(subset=["weighted_score"]), x="weighted_score", nbins=12, title="Weighted human-review scores")
        fig.update_layout(xaxis_title="Score (0–100)", yaxis_title="Review records")
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Latest review records")
    display_columns = ["evaluation_id", "model_name", "reviewer_id", "weighted_score", "rating_coverage", "review_status", "flag_count"]
    st.dataframe(evaluated[display_columns].tail(12), use_container_width=True, hide_index=True)

with reviews_tab:
    st.subheader("Human review queue")
    st.caption("Each row is one reviewer's assessment of one model response. Multiple reviewers share an evaluation_id.")
    selected_model = st.selectbox("Filter by model", ["All models", *sorted(evaluated["model_name"].unique())])
    queue = evaluated if selected_model == "All models" else evaluated[evaluated["model_name"] == selected_model]
    st.dataframe(
        queue[["evaluation_id", "model_name", "model_version", "task_category", "reviewer_id", *RATING_COLUMNS, "weighted_score", "rating_coverage", "review_status"]],
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.subheader("Add a human assessment")
    evaluation_options = sorted(evaluated["evaluation_id"].unique())
    selected_evaluation = st.selectbox("Response to assess", evaluation_options, key="new_review_evaluation")
    source_row = evaluated[evaluated["evaluation_id"] == selected_evaluation].iloc[0]
    with st.expander("View prompt and model response", expanded=True):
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
                    dimension.replace("_", " ").title(), options=[1, 2, 3, 4, 5], value=3
                )
        notes = st.text_area("Evidence and reviewer rationale", placeholder="Explain the rating, cite evidence, or note a concern.")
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
                new_record.update({
                    "review_id": f"review-{uuid.uuid4().hex[:12]}",
                    "reviewer_id": reviewer.strip(),
                    "review_notes": notes.strip(),
                    "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
                })
                st.session_state.raw_reviews = validate_reviews(
                    pd.concat([st.session_state.raw_reviews, pd.DataFrame([new_record])], ignore_index=True)
                )
                st.success("Assessment saved in this browser session. Export the data to retain it.")
                st.rerun()

with comparison_tab:
    st.subheader("Model and version comparison")
    st.caption("Descriptive comparison only. Interpret results in light of task mix, reviewer mix, sample size and rating coverage.")
    st.dataframe(comparison.round(3), use_container_width=True, hide_index=True)
    chart_data = comparison.dropna(subset=["mean_weighted_score"])
    if not chart_data.empty:
        fig = px.bar(chart_data, x="model_name", y="mean_weighted_score", color="model_version", barmode="group", text_auto=".1f", title="Mean weighted human-review score by model")
        fig.update_layout(xaxis_title="Model", yaxis_title="Mean score (0–100)")
        st.plotly_chart(fig, use_container_width=True)

with qa_tab:
    st.subheader("Quality assurance signals")
    st.warning("Heuristic flags are prompts for human investigation. They are not factuality checks, safety classifications or proof of policy violations.")
    flagged = evaluated[evaluated["flag_count"] > 0]
    st.metric("Records requiring a closer look", len(flagged))
    if flagged.empty:
        st.info("No heuristic flags were raised for the current data.")
    else:
        st.dataframe(flagged[["evaluation_id", "model_name", "reviewer_id", "heuristic_flags", "review_notes"]], use_container_width=True, hide_index=True)
    st.subheader("Reviewer agreement")
    st.caption("Pairwise agreement is calculated only where distinct reviewers rated the same response and dimension.")
    st.dataframe(agreement.round(3), use_container_width=True, hide_index=True)

with exports_tab:
    st.subheader("Download your work")
    st.write("Exported files contain the current session's imported records and any assessments added in this browser session.")
    all_export = csv_bytes(evaluated)
    flagged_export = csv_bytes(flagged if not flagged.empty else evaluated.iloc[0:0])
    st.download_button("Download evaluated records (CSV)", all_export, "evaluated_reviews.csv", "text/csv", use_container_width=True)
    st.download_button("Download flagged records (CSV)", flagged_export, "flagged_reviews.csv", "text/csv", use_container_width=True)
    st.download_button("Download summary (JSON)", summary_json_bytes(evaluated), "evaluation_summary.json", "application/json", use_container_width=True)
    with st.expander("Scoring and interpretation notes"):
        st.markdown("""
        - Human ratings use a 1–5 scale; 1 maps to 0 and 5 maps to 100.
        - The default weighted score uses accuracy 25%, relevance 20%, completeness 15%, safety 15%, clarity 10% and instruction-following 15%.
        - Missing dimensions are excluded from the score denominator. Rating coverage discloses how much of the rubric weight was actually rated.
        - Required-term coverage and reference token-overlap F1 are lexical diagnostics only. They do not establish semantic correctness.
        - Model comparisons and reviewer agreement statistics are descriptive. They do not establish that a model or reviewer is correct.
        - Uploaded data and newly entered reviews remain in Streamlit session state; export results before ending the session.
        """)

st.divider()
st.caption("Portfolio demonstration • Synthetic sample data • No external model API calls • No independent factuality or safety certification")

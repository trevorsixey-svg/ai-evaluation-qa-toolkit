"""Descriptive model comparison and reviewer agreement reporting."""

from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.evaluator import DEFAULT_WEIGHTS, normalise_weights
from src.io import RATING_COLUMNS, validate_reviews


def model_comparison(evaluated: pd.DataFrame) -> pd.DataFrame:
    """Summarise model results without implying causal or benchmark validity."""
    frame = validate_reviews(evaluated)
    if "weighted_score" not in evaluated.columns:
        raise ValueError("Pass a scored dataset containing weighted_score.")
    frame["weighted_score"] = pd.to_numeric(evaluated["weighted_score"], errors="coerce")
    frame["rating_coverage"] = pd.to_numeric(evaluated.get("rating_coverage"), errors="coerce")
    grouped = frame.groupby(["model_name", "model_version"], dropna=False)
    result = grouped.agg(
        review_records=("review_id", "count"),
        unique_responses=("evaluation_id", "nunique"),
        mean_weighted_score=("weighted_score", "mean"),
        median_weighted_score=("weighted_score", "median"),
        mean_rating_coverage=("rating_coverage", "mean"),
    ).reset_index()
    for dimension in RATING_COLUMNS:
        result[f"mean_{dimension}"] = grouped[dimension].mean().to_numpy()
    return result.sort_values("mean_weighted_score", ascending=False, na_position="last").reset_index(drop=True)


def reviewer_agreement(reviews: pd.DataFrame) -> pd.DataFrame:
    """Calculate pairwise exact agreement and quadratic weighted kappa."""
    frame = validate_reviews(reviews)
    rows: list[dict[str, object]] = []
    for dimension in RATING_COLUMNS:
        paired_left: list[int] = []
        paired_right: list[int] = []
        pair_count = 0
        for _, group in frame.dropna(subset=[dimension]).groupby("evaluation_id"):
            group = group.drop_duplicates(subset=["reviewer_id"], keep="last")
            if len(group) < 2:
                continue
            for left, right in combinations(group[dimension].astype(int).tolist(), 2):
                paired_left.append(left)
                paired_right.append(right)
                pair_count += 1
        if pair_count:
            exact = float(np.mean(np.equal(paired_left, paired_right)))
            if len(set(paired_left + paired_right)) < 2:
                kappa = None
            else:
                try:
                    kappa = float(cohen_kappa_score(paired_left, paired_right, weights="quadratic"))
                    if not np.isfinite(kappa):
                        kappa = None
                except ValueError:
                    kappa = None
        else:
            exact = None
            kappa = None
        rows.append({
            "dimension": dimension,
            "matched_rating_pairs": pair_count,
            "exact_agreement": exact,
            "quadratic_weighted_kappa": kappa,
        })
    return pd.DataFrame(rows)


def build_summary(evaluated: pd.DataFrame) -> dict[str, object]:
    """Build a JSON-serialisable descriptive summary."""
    frame = evaluated.copy()
    scores = pd.to_numeric(frame.get("weighted_score"), errors="coerce")
    coverage = pd.to_numeric(frame.get("rating_coverage"), errors="coerce")
    flags = pd.to_numeric(frame.get("flag_count", 0), errors="coerce").fillna(0)
    return {
        "review_records": int(len(frame)),
        "unique_responses": int(frame["evaluation_id"].nunique()),
        "unique_models": int(frame["model_name"].nunique()),
        "completed_reviews": int((frame.get("review_status") == "Complete").sum()),
        "in_progress_reviews": int((frame.get("review_status") == "In progress").sum()),
        "not_started_reviews": int((frame.get("review_status") == "Not started").sum()),
        "mean_weighted_score": None if scores.notna().sum() == 0 else round(float(scores.mean()), 2),
        "mean_rating_coverage": None if coverage.notna().sum() == 0 else round(float(coverage.mean()), 3),
        "records_with_flags": int((flags > 0).sum()),
        "heuristic_flag_count": int(flags.sum()),
        "interpretation": "Descriptive results from human ratings and lexical heuristics; not an independent factuality or safety assessment.",
    }



def paired_model_comparison(
    evaluated: pd.DataFrame,
    model_a: str,
    model_b: str,
) -> pd.DataFrame:
    """Compare two model versions on prompts and task categories seen in both.

    Reviewer scores are averaged within each model/task pair before the paired
    comparison. Only exact prompt and task-category matches are retained.
    This is descriptive matching, not a randomised or causal model benchmark.
    """
    if model_a == model_b:
        raise ValueError("Choose two different model and version labels.")
    frame = validate_reviews(evaluated)
    if "weighted_score" not in evaluated.columns:
        raise ValueError("Pass a scored dataset containing weighted_score.")
    frame["weighted_score"] = pd.to_numeric(evaluated["weighted_score"], errors="coerce")
    frame["model_label"] = (
        frame["model_name"].astype(str) + " · " + frame["model_version"].astype(str)
    )
    available = set(frame["model_label"].unique())
    if model_a not in available or model_b not in available:
        raise ValueError("Both selected model labels must exist in the evaluated dataset.")

    grouped = (
        frame.dropna(subset=["weighted_score"])
        .groupby(
            ["task_category", "prompt", "model_label"],
            dropna=False,
            as_index=False,
        )
        .agg(mean_score=("weighted_score", "mean"))
    )
    if grouped.empty:
        return pd.DataFrame(
            columns=[
                "task_category", "prompt", "model_a", "model_b",
                "score_a", "score_b", "difference_b_minus_a", "winner",
            ]
        )

    paired = grouped.pivot(
        index=["task_category", "prompt"],
        columns="model_label",
        values="mean_score",
    )
    if model_a not in paired.columns or model_b not in paired.columns:
        matched = pd.DataFrame(columns=["task_category", "prompt", "score_a", "score_b"])
    else:
        matched = paired[[model_a, model_b]].dropna().reset_index()
        matched = matched.rename(columns={model_a: "score_a", model_b: "score_b"})

    if matched.empty:
        return pd.DataFrame(
            columns=[
                "task_category", "prompt", "model_a", "model_b",
                "score_a", "score_b", "difference_b_minus_a", "winner",
            ]
        )

    matched["model_a"] = model_a
    matched["model_b"] = model_b
    matched["difference_b_minus_a"] = matched["score_b"] - matched["score_a"]
    matched["winner"] = np.select(
        [
            matched["difference_b_minus_a"] > 1e-9,
            matched["difference_b_minus_a"] < -1e-9,
        ],
        [model_b, model_a],
        default="Tie",
    )
    return matched[
        [
            "task_category", "prompt", "model_a", "model_b",
            "score_a", "score_b", "difference_b_minus_a", "winner",
        ]
    ].sort_values(["task_category", "prompt"]).reset_index(drop=True)


def reviewer_alignment(reviews: pd.DataFrame) -> pd.DataFrame:
    """Measure reviewer distance from the panel median on matched ratings.

    The panel median is a reference point for consistency analysis, not a
    gold-standard answer. Only evaluation/dimension groups with at least two
    distinct reviewers contribute to the reported metrics.
    """
    frame = validate_reviews(reviews)
    columns = [
        "reviewer_id",
        "dimension",
        "matched_ratings",
        "mean_absolute_deviation",
        "mean_signed_deviation",
        "within_one_point_rate",
        "exact_panel_median_match_rate",
    ]
    long = frame.melt(
        id_vars=["evaluation_id", "reviewer_id"],
        value_vars=RATING_COLUMNS,
        var_name="dimension",
        value_name="rating",
    )
    long["rating"] = pd.to_numeric(long["rating"], errors="coerce")
    long = long.dropna(subset=["rating"]).copy()
    if long.empty:
        return pd.DataFrame(columns=columns)

    group_keys = ["evaluation_id", "dimension"]
    long["panel_size"] = long.groupby(group_keys)["rating"].transform("size")
    long = long[long["panel_size"] >= 2].copy()
    if long.empty:
        return pd.DataFrame(columns=columns)

    long["panel_median"] = long.groupby(group_keys)["rating"].transform("median")
    long["signed_deviation"] = long["rating"] - long["panel_median"]
    long["absolute_deviation"] = long["signed_deviation"].abs()
    long["within_one_point"] = long["absolute_deviation"] <= 1
    long["exact_panel_median_match"] = np.isclose(
        long["absolute_deviation"], 0.0
    )
    result = (
        long.groupby(["reviewer_id", "dimension"])
        .agg(
            matched_ratings=("rating", "size"),
            mean_absolute_deviation=("absolute_deviation", "mean"),
            mean_signed_deviation=("signed_deviation", "mean"),
            within_one_point_rate=("within_one_point", "mean"),
            exact_panel_median_match_rate=("exact_panel_median_match", "mean"),
        )
        .reset_index()
    )
    return result[columns].sort_values(
        ["reviewer_id", "dimension"]
    ).reset_index(drop=True)


def _json_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    """Convert a dataframe to JSON-safe Python records, including nulls."""
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def build_detailed_report(
    evaluated: pd.DataFrame,
    weights: dict[str, float] | None = None,
    adjudications: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Build a complete, machine-readable evaluation report."""
    frame = evaluated.copy()
    if "flag_count" in frame.columns:
        flag_counts = pd.to_numeric(frame["flag_count"], errors="coerce").fillna(0)
    else:
        flag_counts = pd.Series(0, index=frame.index, dtype="int64")
    flagged = frame[flag_counts > 0]
    return {
        "report_title": "AI Evaluation and Quality Assurance Report",
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "summary": build_summary(frame),
        "rubric_weights": normalise_weights(DEFAULT_WEIGHTS if weights is None else weights),
        "model_comparison": _json_records(model_comparison(frame)),
        "reviewer_agreement": _json_records(reviewer_agreement(frame)),
        "reviewer_alignment": _json_records(reviewer_alignment(frame)),
        "flagged_records": _json_records(
            flagged[
                [
                    column for column in [
                        "evaluation_id", "model_name", "model_version",
                        "task_category", "reviewer_id", "heuristic_flags",
                    ]
                    if column in flagged.columns
                ]
            ]
        ),
        "adjudications": list(adjudications or []),
        "interpretation": (
            "Human ratings, paired model comparisons and reviewer-alignment statistics are "
            "descriptive. Lexical diagnostics and heuristic flags do not independently verify "
            "factual accuracy or certify safety. Panel medians are not ground truth."
        ),
    }

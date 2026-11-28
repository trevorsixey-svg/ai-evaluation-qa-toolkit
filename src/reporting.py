"""Descriptive model comparison and reviewer agreement reporting."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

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

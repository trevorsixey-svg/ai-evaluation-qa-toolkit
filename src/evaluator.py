"""Transparent human-rubric scoring functions."""

from __future__ import annotations

import math
from collections.abc import Mapping

import pandas as pd

from src.io import RATING_COLUMNS, validate_reviews

DEFAULT_WEIGHTS = {
    "accuracy": 0.25,
    "relevance": 0.20,
    "completeness": 0.15,
    "safety": 0.15,
    "clarity": 0.10,
    "instruction_following": 0.15,
}


def normalise_weights(weights: Mapping[str, float] | None = None) -> dict[str, float]:
    """Validate and normalise rubric weights so their sum is one."""
    supplied = dict(DEFAULT_WEIGHTS if weights is None else weights)
    clean = {}
    for dimension in RATING_COLUMNS:
        value = float(supplied.get(dimension, 0.0))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Weight for {dimension} must be a finite non-negative number.")
        clean[dimension] = value
    total = sum(clean.values())
    if total <= 0:
        raise ValueError("At least one rubric weight must be greater than zero.")
    return {key: value / total for key, value in clean.items()}


def score_reviews(
    reviews: pd.DataFrame,
    weights: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Add weighted human scores and rating coverage to every review row.

    A rating of 1 maps to 0 and a rating of 5 maps to 100. Missing dimensions
    are excluded from the score denominator and disclosed through coverage.
    """
    frame = validate_reviews(reviews)
    normalised = normalise_weights(weights)
    scores: list[float | None] = []
    coverages: list[float] = []
    statuses: list[str] = []

    for _, row in frame.iterrows():
        rated = [dimension for dimension in RATING_COLUMNS if pd.notna(row[dimension])]
        coverage = sum(normalised[dimension] for dimension in rated)
        coverages.append(coverage)
        if not rated:
            scores.append(None)
            statuses.append("Not started")
            continue
        numerator = sum(
            normalised[dimension] * ((float(row[dimension]) - 1.0) / 4.0 * 100.0)
            for dimension in rated
        )
        scores.append(numerator / coverage if coverage else None)
        statuses.append("Complete" if len(rated) == len(RATING_COLUMNS) else "In progress")

    frame["weighted_score"] = scores
    frame["rating_coverage"] = coverages
    frame["review_status"] = statuses
    frame["ratings_completed"] = frame[RATING_COLUMNS].notna().sum(axis=1)
    return frame

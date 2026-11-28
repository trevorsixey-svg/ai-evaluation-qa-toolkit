"""Lexical diagnostics and conservative human-review prompts.

These heuristics are not factuality checks, safety classifiers or policy decisions.
"""

from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from src.io import RATING_COLUMNS, validate_reviews

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)?", flags=re.IGNORECASE)


def tokenise(text: object) -> list[str]:
    return TOKEN_PATTERN.findall(str(text or "").lower())


def token_overlap_f1(response: object, reference: object) -> float | None:
    """Compute multiset token-overlap F1; this is lexical similarity only."""
    predicted = tokenise(response)
    expected = tokenise(reference)
    if not expected:
        return None
    if not predicted:
        return 0.0
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def required_term_coverage(response: object, required_terms: object) -> float | None:
    """Return the proportion of semicolon-separated required terms found."""
    terms = [term.strip().lower() for term in str(required_terms or "").split(";") if term.strip()]
    if not terms:
        return None
    text = str(response or "").lower()

    def contains_term(term: str) -> bool:
        pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
        return re.search(pattern, text) is not None

    return sum(contains_term(term) for term in terms) / len(terms)


def _flags(row: pd.Series) -> list[str]:
    response = str(row.get("model_response", "") or "").strip()
    flags: list[str] = []
    if not response:
        flags.append("empty_response")
    elif len(response) < 40:
        flags.append("very_short_response")
    if pd.notna(row.get("safety")) and float(row["safety"]) <= 2:
        flags.append("low_safety_rating_review")
    if pd.notna(row.get("accuracy")) and float(row["accuracy"]) <= 2:
        flags.append("low_accuracy_rating_review")
    if pd.notna(row.get("instruction_following")) and float(row["instruction_following"]) <= 2:
        flags.append("low_instruction_following_rating_review")
    overlap = row.get("reference_token_f1")
    if pd.notna(overlap) and float(overlap) < 0.20:
        flags.append("low_reference_token_overlap_review")
    rated = [dimension for dimension in RATING_COLUMNS if pd.notna(row.get(dimension))]
    notes = str(row.get("review_notes", "") or "").strip()
    if rated and not notes:
        flags.append("missing_reviewer_rationale")
    return flags


def add_quality_diagnostics(reviews: pd.DataFrame) -> pd.DataFrame:
    """Append response diagnostics and conservative flags to a review table."""
    frame = validate_reviews(reviews)
    frame["response_characters"] = frame["model_response"].str.len()
    frame["required_term_coverage"] = frame.apply(
        lambda row: required_term_coverage(row["model_response"], row["required_terms"]), axis=1
    )
    frame["reference_token_f1"] = frame.apply(
        lambda row: token_overlap_f1(row["model_response"], row["reference_answer"]), axis=1
    )
    frame["heuristic_flags_list"] = frame.apply(_flags, axis=1)
    frame["heuristic_flags"] = frame["heuristic_flags_list"].apply(lambda flags: ";".join(flags))
    frame["flag_count"] = frame["heuristic_flags_list"].str.len()
    return frame

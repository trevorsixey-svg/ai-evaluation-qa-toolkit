import pandas as pd
import pytest

from src.evaluator import score_reviews
from src.exports import csv_bytes, protect_spreadsheet_formulas
from src.io import RATING_COLUMNS, validate_reviews
from src.quality import add_quality_diagnostics, required_term_coverage, token_overlap_f1
from src.reporting import build_summary, model_comparison, reviewer_agreement


def sample_reviews():
    records = []
    for reviewer, accuracy in [("r1", 5), ("r2", 4)]:
        record = {
            "evaluation_id": "E1",
            "review_id": f"{reviewer}-E1",
            "prompt": "Explain a safe example.",
            "model_response": "A safe example explains the key idea clearly and gives useful context.",
            "model_name": "Model-X",
            "model_version": "1",
            "reviewer_id": reviewer,
            "review_notes": "Checked against the task.",
        }
        record.update({dimension: accuracy for dimension in RATING_COLUMNS})
        records.append(record)
    return validate_reviews(pd.DataFrame(records))


def test_required_term_coverage():
    assert required_term_coverage("sunlight and water", "sunlight;water;oxygen") == pytest.approx(2 / 3)
    assert required_term_coverage("anything", "") is None


def test_token_overlap_f1():
    assert token_overlap_f1("the red car", "the red car") == pytest.approx(1.0)
    assert token_overlap_f1("blue car", "red car") == pytest.approx(0.5)
    assert token_overlap_f1("anything", "") is None


def test_quality_diagnostics_adds_flags_and_metrics():
    result = add_quality_diagnostics(score_reviews(sample_reviews()))
    assert "reference_token_f1" in result.columns
    assert "heuristic_flags" in result.columns
    assert result["response_characters"].min() > 0


def test_model_comparison_reports_review_and_response_counts():
    evaluated = add_quality_diagnostics(score_reviews(sample_reviews()))
    result = model_comparison(evaluated)
    assert result.loc[0, "review_records"] == 2
    assert result.loc[0, "unique_responses"] == 1
    assert result.loc[0, "mean_weighted_score"] > 0


def test_reviewer_agreement_counts_matched_pairs():
    result = reviewer_agreement(sample_reviews())
    accuracy = result[result["dimension"] == "accuracy"].iloc[0]
    assert accuracy["matched_rating_pairs"] == 1
    assert accuracy["exact_agreement"] == 0.0


def test_formula_injection_is_neutralised_for_text_fields():
    frame = pd.DataFrame({"notes": ["=1+1", "normal text", "  @SUM(A1:A2)"], "score": [5, 4, 3]})
    safe = protect_spreadsheet_formulas(frame)
    assert safe.loc[0, "notes"] == "'=1+1"
    assert safe.loc[1, "notes"] == "normal text"
    assert safe.loc[2, "notes"].startswith("'")
    assert safe["score"].tolist() == [5, 4, 3]
    assert b"'=1+1" in csv_bytes(frame)


def test_summary_reports_counts_and_disclaimer():
    evaluated = add_quality_diagnostics(score_reviews(sample_reviews()))
    summary = build_summary(evaluated)
    assert summary["review_records"] == 2
    assert summary["unique_responses"] == 1
    assert "not an independent" in summary["interpretation"]

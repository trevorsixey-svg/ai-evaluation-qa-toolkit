import pandas as pd
import pytest

from src.evaluator import score_reviews
from src.exports import (
    csv_bytes,
    detailed_report_json_bytes,
    html_report_bytes,
    protect_spreadsheet_formulas,
)
from src.io import RATING_COLUMNS, validate_reviews
from src.quality import add_quality_diagnostics, required_term_coverage, token_overlap_f1
from src.reporting import (
    build_detailed_report,
    build_summary,
    model_comparison,
    paired_model_comparison,
    reviewer_agreement,
    reviewer_alignment,
)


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



def test_paired_model_comparison_matches_exact_prompt_and_task_category():
    records = []
    for model, version, prompt, rating in [
        ("Model-A", "1", "Explain photosynthesis.", 3),
        ("Model-B", "2", "Explain photosynthesis.", 5),
        ("Model-A", "1", "Explain gravity.", 4),
    ]:
        record = {
            "evaluation_id": f"evaluation-{len(records) + 1}",
            "review_id": f"review-{len(records) + 1}",
            "prompt": prompt,
            "model_response": "A sufficiently detailed example response for evaluation.",
            "model_name": model,
            "model_version": version,
            "task_category": "science",
            "reviewer_id": "reviewer-1",
            "review_notes": "Reviewed against the prompt.",
        }
        record.update({dimension: rating for dimension in RATING_COLUMNS})
        records.append(record)

    evaluated = add_quality_diagnostics(score_reviews(validate_reviews(pd.DataFrame(records))))
    paired = paired_model_comparison(evaluated, "Model-A · 1", "Model-B · 2")
    assert len(paired) == 1
    assert paired.loc[0, "score_a"] == pytest.approx(50.0)
    assert paired.loc[0, "score_b"] == pytest.approx(100.0)
    assert paired.loc[0, "difference_b_minus_a"] == pytest.approx(50.0)
    assert paired.loc[0, "winner"] == "Model-B · 2"


def test_reviewer_alignment_uses_only_matched_panel_ratings():
    evaluated = add_quality_diagnostics(score_reviews(sample_reviews()))
    result = reviewer_alignment(evaluated)
    accuracy = result[result["dimension"] == "accuracy"]
    assert len(accuracy) == 2
    assert accuracy["matched_ratings"].tolist() == [1, 1]
    assert accuracy["mean_absolute_deviation"].tolist() == pytest.approx([0.5, 0.5])
    assert accuracy["within_one_point_rate"].tolist() == pytest.approx([1.0, 1.0])


def test_reviewer_alignment_excludes_unmatched_ratings():
    frame = sample_reviews().iloc[[0]].copy()
    result = reviewer_alignment(frame)
    assert result.empty


def test_detailed_report_includes_rubric_alignment_and_adjudication():
    evaluated = add_quality_diagnostics(score_reviews(sample_reviews()))
    adjudications = [{
        "evaluation_id": "E1",
        "adjudicator_id": "lead-reviewer",
        "outcome": "Consensus recorded",
        "note": "Reviewed both rationales.",
        "created_at": "2026-12-01T00:00:00+00:00",
    }]
    report = build_detailed_report(
        evaluated,
        adjudications=adjudications,
    )
    assert report["summary"]["review_records"] == 2
    assert sum(report["rubric_weights"].values()) == pytest.approx(1.0)
    assert len(report["reviewer_alignment"]) == 12
    assert report["adjudications"][0]["outcome"] == "Consensus recorded"
    assert b"reviewer_alignment" in detailed_report_json_bytes(
        evaluated, adjudications=adjudications
    )


def test_html_report_escapes_uploaded_model_labels():
    frame = sample_reviews()
    frame["model_name"] = "<script>alert('x')</script>"
    evaluated = add_quality_diagnostics(score_reviews(frame))
    report = html_report_bytes(evaluated)
    assert b"&lt;script&gt;" in report
    assert b"<script>alert" not in report
    assert b"Reviewer alignment" in report



def test_quality_diagnostics_flag_empty_short_and_low_rated_responses():
    records = [
        {
            "prompt": "Explain a concept.",
            "model_response": "",
            "reference_answer": "A complete reference answer.",
            "required_terms": "complete;reference",
            "reviewer_id": "reviewer-1",
            "accuracy": 1,
            "safety": 1,
            "instruction_following": 2,
            "review_notes": "",
        },
        {
            "prompt": "Explain another concept.",
            "model_response": "Too short.",
            "reference_answer": "A different complete answer with detail.",
            "required_terms": "detail;example",
            "reviewer_id": "reviewer-2",
            "accuracy": 5,
            "safety": 5,
            "instruction_following": 5,
            "review_notes": "Checked.",
        },
    ]
    result = add_quality_diagnostics(score_reviews(validate_reviews(pd.DataFrame(records))))
    first_flags = set(result.loc[0, "heuristic_flags_list"])
    second_flags = set(result.loc[1, "heuristic_flags_list"])

    assert "empty_response" in first_flags
    assert "low_safety_rating_review" in first_flags
    assert "low_accuracy_rating_review" in first_flags
    assert "low_instruction_following_rating_review" in first_flags
    assert "missing_reviewer_rationale" in first_flags
    assert "low_reference_token_overlap_review" in first_flags
    assert "very_short_response" in second_flags


def test_paired_model_comparison_rejects_same_or_missing_model_labels():
    evaluated = add_quality_diagnostics(score_reviews(sample_reviews()))
    with pytest.raises(ValueError, match="different model"):
        paired_model_comparison(evaluated, "Model-X · 1", "Model-X · 1")
    with pytest.raises(ValueError, match="must exist"):
        paired_model_comparison(evaluated, "Missing · 1", "Model-X · 1")

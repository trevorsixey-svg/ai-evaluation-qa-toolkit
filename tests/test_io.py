import json

import pandas as pd
import pytest

from src.io import DataValidationError, load_reviews_file, validate_reviews


def base_frame():
    return pd.DataFrame({"prompt": ["Question"], "model_response": ["Answer"]})


def test_validation_adds_stable_defaults_and_ids():
    result = validate_reviews(base_frame())
    assert result.loc[0, "evaluation_id"] == "evaluation-00001"
    assert result.loc[0, "model_name"] == "Unspecified model"
    assert result.loc[0, "reviewer_id"] == "unassigned"
    assert pd.isna(result.loc[0, "accuracy"])


def test_validation_normalises_common_aliases():
    frame = pd.DataFrame({"Prompt": ["Q"], "Response": ["A"], "Model": ["Test"], "Reviewer": ["R1"]})
    result = validate_reviews(frame)
    assert result.loc[0, "model_response"] == "A"
    assert result.loc[0, "model_name"] == "Test"
    assert result.loc[0, "reviewer_id"] == "R1"


def test_validation_rejects_missing_required_columns():
    with pytest.raises(DataValidationError, match="Missing required"):
        validate_reviews(pd.DataFrame({"prompt": ["Q"]}))


@pytest.mark.parametrize("rating", [0, 6, 2.5, "excellent"])
def test_validation_rejects_invalid_ratings(rating):
    frame = base_frame()
    frame["accuracy"] = [rating]
    with pytest.raises(DataValidationError, match="accuracy"):
        validate_reviews(frame)


def test_validation_rejects_duplicate_review_ids():
    frame = pd.DataFrame({
        "prompt": ["Q1", "Q2"],
        "model_response": ["A1", "A2"],
        "review_id": ["same", "same"],
    })
    with pytest.raises(DataValidationError, match="unique"):
        validate_reviews(frame)


def test_validation_rejects_duplicate_columns_after_normalisation():
    frame = pd.DataFrame([["Q", "A", "B"]], columns=["prompt", "model_response", "Model Response"])
    with pytest.raises(DataValidationError, match="duplicated"):
        validate_reviews(frame)


def test_csv_upload_loads():
    payload = b"prompt,model_response\nQ,A\n"
    result = load_reviews_file(payload, "reviews.csv")
    assert len(result) == 1
    assert result.loc[0, "model_response"] == "A"


def test_jsonl_upload_loads():
    payload = (json.dumps({"prompt": "Q", "model_response": "A"}) + "\n").encode()
    result = load_reviews_file(payload, "reviews.jsonl")
    assert result.loc[0, "prompt"] == "Q"


def test_upload_rejects_empty_and_oversized_files():
    with pytest.raises(DataValidationError, match="empty"):
        load_reviews_file(b"", "reviews.csv")
    with pytest.raises(DataValidationError, match="exceeds"):
        load_reviews_file(b"prompt,model_response\nQ,A\n", "reviews.csv", max_bytes=5)


def test_upload_rejects_unsupported_extension():
    with pytest.raises(DataValidationError, match="Unsupported"):
        load_reviews_file(b"abc", "reviews.xlsx")


def test_validation_rejects_duplicate_reviewer_for_same_evaluation():
    frame = pd.DataFrame({
        "evaluation_id": ["E1", "E1"],
        "review_id": ["R1", "R2"],
        "prompt": ["Q", "Q"],
        "model_response": ["A", "A"],
        "reviewer_id": ["reviewer-1", "reviewer-1"],
    })
    with pytest.raises(DataValidationError, match="one assessment per evaluation_id"):
        validate_reviews(frame)

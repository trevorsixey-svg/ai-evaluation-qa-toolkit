import numpy as np
import pandas as pd
import pytest

from src.evaluator import DEFAULT_WEIGHTS, normalise_weights, score_reviews


def frame_with_ratings(**ratings):
    data = {"prompt": ["Q"], "model_response": ["A"]}
    data.update({key: [value] for key, value in ratings.items()})
    return pd.DataFrame(data)


def test_default_weights_sum_to_one():
    assert sum(normalise_weights().values()) == pytest.approx(1.0)


def test_normalised_weights_keep_relative_proportions():
    weights = normalise_weights({"accuracy": 2, "relevance": 2})
    assert weights["accuracy"] == pytest.approx(0.5)
    assert weights["relevance"] == pytest.approx(0.5)


def test_zero_total_weight_is_rejected():
    with pytest.raises(ValueError, match="greater than zero"):
        normalise_weights({dimension: 0 for dimension in DEFAULT_WEIGHTS})


def test_negative_weight_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        normalise_weights({"accuracy": -1})


def test_all_minimum_ratings_map_to_zero():
    result = score_reviews(frame_with_ratings(**{dimension: 1 for dimension in DEFAULT_WEIGHTS}))
    assert result.loc[0, "weighted_score"] == pytest.approx(0.0)
    assert result.loc[0, "rating_coverage"] == pytest.approx(1.0)
    assert result.loc[0, "review_status"] == "Complete"


def test_all_maximum_ratings_map_to_one_hundred():
    result = score_reviews(frame_with_ratings(**{dimension: 5 for dimension in DEFAULT_WEIGHTS}))
    assert result.loc[0, "weighted_score"] == pytest.approx(100.0)


def test_partial_score_is_renormalised_and_coverage_disclosed():
    result = score_reviews(frame_with_ratings(accuracy=5))
    assert result.loc[0, "weighted_score"] == pytest.approx(100.0)
    assert result.loc[0, "rating_coverage"] == pytest.approx(0.25)
    assert result.loc[0, "review_status"] == "In progress"


def test_unrated_record_has_no_score():
    result = score_reviews(frame_with_ratings())
    assert pd.isna(result.loc[0, "weighted_score"])
    assert result.loc[0, "review_status"] == "Not started"



def test_non_finite_weight_is_rejected():
    with pytest.raises(ValueError, match="finite non-negative"):
        normalise_weights({"accuracy": np.nan})


def test_score_without_positive_weight_on_rated_dimensions_is_not_reported():
    result = score_reviews(
        frame_with_ratings(accuracy=5),
        weights={"relevance": 1.0},
    )
    assert pd.isna(result.loc[0, "weighted_score"])
    assert result.loc[0, "rating_coverage"] == 0.0
    assert result.loc[0, "review_status"] == "In progress"

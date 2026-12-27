import numpy as np
import pytest

pytest.importorskip("catboost")
pytest.importorskip("xgboost")

from tune_fraud import rank_blend, review_count_for_target


def test_blend_ignores_strictly_increasing_score_transforms():
    scores = {"a": np.array([2., 1., 3.]), "b": np.array([4., 5., 4.])}
    weights = {"a": 0.7, "b": 0.3}
    expected = rank_blend(scores, weights)
    scores["a"] = np.exp(scores["a"])
    scores["b"] = scores["b"] + 10
    assert rank_blend(scores, weights) == pytest.approx(expected)


def test_review_target_keeps_fixed_score_tie_order():
    labels = np.array([0, 1, 1, 0, 1])
    scores = np.array([0.95, 0.90, 0.90, 0.70, 0.10])
    crossing = review_count_for_target(labels, scores, 2 / 3)
    assert crossing["k"] == 3
    assert crossing["hits"] == 2
    assert crossing["false_alerts"] == 1
    assert crossing["recall"] == pytest.approx(2 / 3)

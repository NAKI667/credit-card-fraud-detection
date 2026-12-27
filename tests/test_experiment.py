import numpy as np
import pandas as pd
import pytest

from fraud_experiment import FEATURES, prepare, rank_at_k, time_boundaries


def test_split_keeps_equal_timestamps_together():
    times = pd.Series(np.repeat(np.arange(20), 3))
    edges = time_boundaries(times)
    assert len(edges) == 8
    assert all(times.iloc[edge - 1] < times.iloc[edge] for edge in edges[1:-1])


def test_identical_predictors_with_conflicting_targets_are_rejected():
    template = dict.fromkeys(FEATURES, 0)
    valid = pd.DataFrame([
        {"Time": 10, **template, "Class": 1},
        {"Time": 3, **template, "Class": 0},
        {"Time": 3, **template, "Class": 0},
    ])
    assert prepare(valid)["Time"].tolist() == [3, 10]
    valid.loc[2, "Class"] = 1
    with pytest.raises(ValueError, match="çelişkili"):
        prepare(valid)


def test_top_k_ties_are_stable_and_expose_sensitivity():
    labels = np.array([1, 0, 1, 0, 1])
    scores = np.array([0.9, 0.8, 0.8, 0.8, 0.7])
    result = rank_at_k(labels, scores, 3)
    assert result["hits"] == 2
    assert result["false_alerts"] == 1
    assert result["missed_frauds"] == 1
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["boundary_tie_size"] == 3
    assert result["boundary_tie_slots"] == 2
    assert result["hits_min_with_ties"] == 1
    assert result["hits_max_with_ties"] == 2
    assert result["hits_expected_with_random_ties"] == pytest.approx(1 + 2 / 3)

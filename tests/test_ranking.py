import numpy as np
import pytest

pytest.importorskip("catboost")
pytest.importorskip("xgboost")

import rank_fraud
from residual_fraud import reserved_queue


def test_chronological_batch_offset_never_breaks_same_time():
    times = np.array([1, 2, 3, 3, 3, 4, 5, 5, 6])
    edges = rank_fraud.chronological_batches(times, 3)
    assert edges.tolist() == [0, 2, 6, 9]
    assert all(times[index - 1] < times[index] for index in edges[1:-1])


def test_history_features_call_only_past_references(monkeypatch):
    markers = np.arange(56_001)
    base = markers[:, None]
    labels = (markers % 5 == 0).astype(int)
    calls = []

    def history_probe(past, past_labels, check, jobs):
        assert past[-1, 0] < check[0, 0]
        assert np.array_equal(past_labels, labels[:len(past)])
        calls.append((len(past), len(check)))
        return np.full((len(check), 1), len(past))

    monkeypatch.setattr(rank_fraud, "distance_columns", history_probe)
    offset, design = rank_fraud.history_training_features(base, labels, markers, jobs=1)
    assert offset == 28_000
    assert calls == [(28_000, 28_000), (56_000, 1)]
    assert design[-1].tolist() == [56_000, 56_000]


def test_neighbor_graph_excludes_self_at_any_tie_position():
    score = np.array([0.9, 0.1])
    distances = np.array([[0.2, 0.0], [0.0, 0.2]])
    neighbors = np.array([[1, 0], [1, 0]])
    _, support = rank_fraud.neighbor_support(score, (distances, neighbors))
    assert support == pytest.approx([1 / 1.2, 1 / 1.2])


def test_reserved_queue_reuses_overlap_without_exceeding_budget():
    primary = np.array([8., 7., 6., 5., 4., 3.])
    secondary = np.array([9., 0., 2., 3., 8., 7.])
    ranking_score = reserved_queue(primary, secondary, reserve=2, budget=4)
    ranking = np.argsort(-ranking_score, kind="stable")
    assert ranking.tolist() == [0, 1, 4, 5, 2, 3]
    assert len(set(ranking[:4])) == 4

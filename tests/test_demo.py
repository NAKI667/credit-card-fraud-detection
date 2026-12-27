import json

import numpy as np
import pandas as pd
import pytest

from demo import render, transactions
from fraud_experiment import FEATURES, rank_at_k
from holdout import train


def test_export_matches_experiment_ranking():
    html = render().decode()
    rows = json.loads(html.split("const items=")[1].split(";")[0])
    assert rows == transactions()
    assert len(rows) == len({r["id"] for r in rows}) == 30
    assert all(sum(r["factors"]) == r["score"] for r in rows)
    assert all(r["factors"][0] == min(30, r["price"] // 300) for r in rows)
    assert all(r["factors"][2] == 6 * (r["attempts"] - 1) for r in rows)
    assert [r["time"] for r in rows if r["score"] == 92] == ["18:32", "21:37"]
    assert [sum(r["score"] >= k for r in rows) for k in [0, 75, 92, 100]] == [30, 7, 4, 0]
    chronological = sorted(rows, key=lambda r: r["time"])
    scores = np.array([r["score"] for r in chronological])
    for i, r in enumerate(chronological):
        labels = np.eye(len(rows), dtype=int)[i]
        assert rank_at_k(labels, scores, 3)["hits"] == int(r["i"] < 3)


def sample(start):
    return pd.DataFrame([{**dict.fromkeys(FEATURES, 0), "Amount": i + 1,
                          "Time": start + i, "Class": i % 2} for i in range(16)])


def test_seen_final_and_overlapping_windows_rejected(tmp_path):
    ledger = tmp_path / "periods.db"
    with pytest.raises(ValueError):
        train(sample(0), observed_until=14)
    frozen = train(sample(0), observed_until=31, budget=3)
    # Historical final was inspected even though it wasn't used to fit the model.
    for start in [0, 16, 31]:
        with pytest.raises(ValueError, match="görülen"):
            frozen.evaluate_once(sample(start), ledger)
    assert not ledger.exists()
    assert frozen.evaluate_once(sample(32), ledger)["k"] == 3
    other = train(sample(0), observed_until=31, budget=2)
    for start in [32, 40, 47]:
        with pytest.raises(ValueError, match="çakışıyor"):
            other.evaluate_once(sample(start), ledger)
    assert other.evaluate_once(sample(48), ledger)["k"] == 2


def test_failed_prediction_still_reserves_window(tmp_path, monkeypatch):
    frozen = train(sample(0), observed_until=15, budget=2)
    ledger = tmp_path / "periods.db"

    def fail_prediction(features):
        assert "Class" not in features
        raise RuntimeError("scoring failed")

    monkeypatch.setattr(frozen.model, "predict_proba", fail_prediction)
    with pytest.raises(RuntimeError):
        frozen.evaluate_once(sample(16), ledger)
    with pytest.raises(ValueError, match="çakışıyor"):
        frozen.evaluate_once(sample(16), ledger)

"""Train on development data only. Reserve a later window before scoring it."""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from fraud_experiment import FEATURES, make_models, prepare, rank_at_k


@dataclass(frozen=True)
class FrozenExperiment:
    model: object
    observed_until: float
    budget: int

    def evaluate_once(self, future, ledger=Path(".qa/holdout.sqlite3")):
        """Use one durable ledger per timeline, shared across model versions."""
        frame = prepare(future)
        start, end = float(frame.Time.iloc[0]), float(frame.Time.iloc[-1])
        if start <= self.observed_until:
            raise ValueError("Daha önce görülen dönem final ölçümünde kullanılamaz.")
        if len(frame) < self.budget:
            raise ValueError("Alarm bütçesi işlem sayısını aşıyor.")

        # Reserve before prediction. A failed scoring attempt cannot silently retry.
        path = Path(ledger)
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS periods (start REAL, end REAL)")
                if db.execute("SELECT 1 FROM periods WHERE start <= ? AND end >= ?",
                              (end, start)).fetchone():
                    raise ValueError("Ölçüm dönemi önceki bir ölçümle çakışıyor.")
                db.execute("INSERT INTO periods VALUES (?, ?)", (start, end))
        finally:
            db.close()

        scores = self.model.predict_proba(frame[FEATURES])[:, 1]
        return rank_at_k(frame["Class"].to_numpy(), scores, self.budget)


def train(development, *, observed_until, budget=100):
    """Include previously inspected test periods in the observation cutoff."""
    import math

    frame = prepare(development)
    if not math.isfinite(observed_until) or observed_until < frame.Time.max():
        raise ValueError("Gözlem sınırı tüm eğitim dönemini kapsamalı.")
    if type(budget) is not int or budget < 1:
        raise ValueError("Alarm bütçesi pozitif bir tam sayı olmalı.")
    model = make_models(jobs=1)["logistic"]
    model.fit(frame[FEATURES], frame["Class"])
    return FrozenExperiment(model, float(observed_until), budget)

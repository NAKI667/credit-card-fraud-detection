"""Common ordering for the experiment and the offline review queue."""

import numpy as np


def risk_order(scores):
    """Input must be chronological. Equal scores retain their original order."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("İşlem skorları sonlu ve tek boyutlu olmalıdır.")
    return np.argsort(-values, kind="stable")

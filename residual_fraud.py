"""Learn a second alert queue from cases missed in chronological training backtests."""

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
import xgboost as xgb

from fraud_experiment import (
    BUDGET, CSV_SHA256, SEED, evaluate, prepare, rank_at_k, sha256, split_summary,
    time_boundaries,
)
from rank_fraud import (
    CONTROLS, LAST_WINNER, aggregate, chronological_batches, distance_columns,
    get_features, percentiles,
)
from tune_fraud import CAPACITIES, TARGET, fit_candidates, review_count_for_target, write_json


PRIMARY = (LAST_WINNER, "history_primary")
SECONDARY = ("linear", "boost", "similarity")
RESERVED = (5, 15)
ALLOCATIONS = {
    f"{first}_{other}_q{quota}": (first, other, quota)
    for first, other, quota in product(PRIMARY, SECONDARY, RESERVED)
}
CANDIDATES = [*CONTROLS, "history_primary", *ALLOCATIONS]


def primary_model(features, labels, device, jobs):
    positives = int(labels.sum())
    model = xgb.XGBClassifier(
        n_estimators=160, max_depth=3, learning_rate=0.06, reg_lambda=6,
        subsample=0.9, colsample_bytree=0.85, n_jobs=jobs, device=device,
        tree_method="hist", random_state=SEED,
        scale_pos_weight=float(np.sqrt((len(labels) - positives) / positives)),
    )
    return model.fit(features, labels)


def residual_features(past, past_y, check, baseline, jobs):
    distances = distance_columns(past, past_y, check, jobs)
    rank = percentiles(baseline)
    return np.column_stack((check, distances, rank))


def historical_residuals(features, labels, times, device, jobs):
    """Build features and missed-case labels from held-forward portions of training."""
    blocks = chronological_batches(times, 28_000)
    training_features = []
    training_labels = []
    recorded = []
    for start, end in zip(blocks[1:-1], blocks[2:]):
        previous = features[:start]
        previous_y = labels[:start]
        current = features[start:end]
        y = labels[start:end]
        primary = primary_model(previous, previous_y, device, jobs)
        risk = primary.predict_proba(current)[:, 1]
        capacity = min(len(y), max(1, round(BUDGET * len(y) / 28_000)))
        missed = np.ones(len(y), dtype=bool)
        missed[np.argsort(-risk, kind="stable")[:capacity]] = False
        design = residual_features(previous, previous_y, current, risk, jobs)
        training_features.append(design[missed])
        training_labels.append(y[missed])
        recorded.append({"rows": len(y), "frauds": int(y.sum()), "capacity": capacity,
                         "missed_frauds": int(y[missed].sum())})
    return np.concatenate(training_features), np.concatenate(training_labels), recorded


def reserved_queue(primary, secondary, reserve, budget=BUDGET):
    """Place the ordinary approvals first, then spend the fixed reserved capacity."""
    if not 0 <= reserve <= budget <= len(primary) or len(primary) != len(secondary):
        raise ValueError("Kuyruk bütçesi ve skor dizileri eşleşmiyor.")
    best = np.argsort(-primary, kind="stable")
    alt = np.argsort(-secondary, kind="stable")
    used = np.zeros(len(primary), dtype=bool)
    first = best[:budget - reserve]
    used[first] = True
    second = alt[~used[alt]][:reserve]
    used[second] = True
    ordered = np.concatenate((first, second, best[~used[best]]))
    score = np.empty(len(ordered), dtype=float)
    score[ordered] = np.arange(len(ordered), 0, -1, dtype=float)
    return score


def fit_residual(train, check, names, device, jobs):
    keys = set(names)
    for name in names:
        if name in ALLOCATIONS:
            keys.add(ALLOCATIONS[name][0])
    controls = [key for key in CONTROLS if key in keys]
    scored = fit_candidates(train, check, controls, device, jobs) if controls else {}
    requested = {name: ALLOCATIONS[name] for name in names if name in ALLOCATIONS}
    if not requested and "history_primary" not in keys:
        return scored, []

    features = get_features(train)
    check_features = get_features(check)
    labels = train["Class"].to_numpy()
    baseline = primary_model(features, labels, device, jobs)
    scores = baseline.predict_proba(check_features)[:, 1]
    scored["history_primary"] = scores
    if not requested:
        return {key: scored[key] for key in names}, []

    secondary_types = {config[1] for config in requested.values()}
    design = residual_features(features, labels, check_features, scores, jobs)
    pos_6, pos_10 = design[:, -7], design[:, -4]
    neg_6, neg_10 = design[:, -5], design[:, -2]
    secondary = {"similarity": 0.75 * (neg_6 + neg_10) - pos_6 - pos_10}
    recorded = []
    if secondary_types.intersection(("linear", "boost")):
        history, y, recorded = historical_residuals(
            features, labels, train["Time"].to_numpy(), device, jobs,
        )
        if not y.any():
            raise ValueError("İkinci model için geçmişte kaçırılmış pozitif vaka yok.")
        if "linear" in secondary_types:
            linear = make_pipeline(
                RobustScaler(), LogisticRegression(C=0.15, max_iter=900, class_weight="balanced"),
            )
            linear.fit(history, y)
            secondary["linear"] = linear.decision_function(design)
        if "boost" in secondary_types:
            ratio = (len(y) - int(y.sum())) / int(y.sum())
            boost = xgb.XGBClassifier(
                n_estimators=140, max_depth=2, learning_rate=0.05,
                reg_lambda=10, min_child_weight=3, random_state=SEED,
                tree_method="hist", n_jobs=jobs, device=device, scale_pos_weight=float(np.sqrt(ratio)),
            )
            boost.fit(history, y)
            secondary["boost"] = boost.predict_proba(design)[:, 1]

    for name, (first, method, reserve) in requested.items():
        scored[name] = reserved_queue(scored[first], secondary[method], reserve)
    return {key: scored[key] for key in names}, recorded


def script_hashes():
    script = Path(__file__).resolve()
    names = ("residual_fraud.py", "rank_fraud.py", "tune_fraud.py", "fraud_experiment.py")
    return {name: sha256(script.with_name(name)) for name in names}


def run_validation(data, edges, output, device, jobs):
    folds = []
    for number in range(1, 6):
        start = time.perf_counter()
        train = data.iloc[:edges[number]]
        check = data.iloc[edges[number]:edges[number + 1]]
        scores, history = fit_residual(train, check.drop(columns="Class"), CANDIDATES, device, jobs)
        labels = check["Class"].to_numpy()
        previous = aggregate(folds, CANDIDATES)[0]["candidate"] if folds else None
        metrics = {key: evaluate(labels, score) for key, score in scores.items()}
        folds.append({"fold": number, "block": split_summary(check), "training_backtests": history,
                      "metrics": metrics, "selected_using_prior_folds": previous,
                      "prior_selector_test": metrics[previous] if previous else None})
        write_json(output / "validation-progress.json", {"folds": folds})
        print(f"İkinci kuyruk {number}/5 · {len(CANDIDATES)} aday · "
              f"{time.perf_counter() - start:.1f} sn", flush=True)
    ranked = aggregate(folds, CANDIDATES)
    chosen = ranked[0]["candidate"]
    write_json(output / "selection.json", {
        "dataset_sha256": CSV_SHA256, "code_sha256": script_hashes(), "device": device,
        "xgboost_version": xgb.__version__, "jobs": jobs, "budget": BUDGET,
        "selection_rule": "macro recall@100, then macro average precision",
        "chosen": chosen, "ranked": ranked, "folds": folds,
    })
    (output / "validation-progress.json").unlink(missing_ok=True)
    print(f"Kilitli seçim: {chosen}, doğrulama Recall@100 {ranked[0]['macro_recall_at_100']:.4f}",
          flush=True)


def run_comparison(data, edges, output, device, jobs):
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    if (selection["dataset_sha256"], selection["code_sha256"], selection["device"],
            selection["xgboost_version"], selection["jobs"], selection["budget"]) != (
            CSV_SHA256, script_hashes(), device, xgb.__version__, jobs, BUDGET):
        raise ValueError("Son blok kilitli yazılım ve ayarlarla değerlendirilmelidir.")
    chosen = selection["chosen"]
    if chosen != selection["ranked"][0]["candidate"]:
        raise ValueError("Seçilen aday ve doğrulama sırası eşleşmiyor.")
    train = data.iloc[:edges[-2]]
    check = data.iloc[edges[-2]:]
    requested = list(dict.fromkeys((*CONTROLS, chosen)))
    scores, history = fit_residual(train, check.drop(columns="Class"), requested, device, jobs)
    labels = check["Class"].to_numpy()
    results = {
        "previously_observed_holdout": True, "holdout": split_summary(check), "chosen": chosen,
        "training_backtests": history,
        "test": {key: evaluate(labels, score) for key, score in scores.items()},
        "capacity": {key: [rank_at_k(labels, score, k) for k in CAPACITIES]
                     for key, score in scores.items()},
        "observed_reviews_for_target": {key: review_count_for_target(labels, score, TARGET)
                                        for key, score in scores.items()},
    }
    write_json(output / "comparison.json", results)
    for key, metric in results["test"].items():
        print(f"{key} · {metric['hits']}/{int(labels.sum())} · AP {metric['average_precision']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "compare"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/residual"))
    args = parser.parse_args()
    if sha256(args.data) != CSV_SHA256:
        raise ValueError("CSV dosyası sabitlenmiş veriyle eşleşmiyor.")
    data = prepare(pd.read_csv(args.data))
    edges = time_boundaries(data["Time"])
    stage = run_validation if args.stage == "select" else run_comparison
    stage(data, edges, args.output, args.device, args.jobs)


if __name__ == "__main__":
    main()

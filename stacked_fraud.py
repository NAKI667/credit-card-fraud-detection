"""Evaluate forward-only nonnegative stacking of out-of-time fraud scores."""

import argparse
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from fraud_experiment import (
    BUDGET, CSV_SHA256, evaluate, prepare, sha256, split_summary, time_boundaries,
)
from rank_fraud import fit_ranking, fuse_ranks
from sampled_fraud import aggregate, density_inputs, density_score, save, tree_scores
from tune_fraud import review_count_for_target


PRIOR = "raw_map_plus_control"
SIGNATURE = "forest_signature"
DENSITY = "density_16_c4_tree25"
BASE_MODELS = (PRIOR, SIGNATURE, "uniform", DENSITY)
NEAR_QUEUE = 4 * BUDGET
PENALTY = 0.02
CANDIDATES = ("stack_all", "stack_queue", "stack_queue_plus_prior")


def base_scores(train, check, jobs):
    """Train each level-one model on rows that precede the scoring batch."""
    scores = fit_ranking(train, check, [PRIOR, SIGNATURE], "cpu", jobs)
    # The selected density blend already trains ExtraTrees once. Request its two
    # components here using the same fixed fit functions without a second run.
    tree = tree_scores(train, check, jobs, ["uniform"])["uniform"]
    density = density_score(*density_inputs(train, check), 16, 4)
    scores["uniform"] = tree
    scores[DENSITY] = 0.25 * rankdata(tree) + 0.75 * rankdata(density)
    return scores


def rank_features(scores):
    ranks = np.column_stack([rankdata(-scores[key], method="average") for key in BASE_MODELS])
    return np.log((len(ranks) + 1) / ranks), ranks


def labeled_block(clean, start, end, jobs):
    train = clean.iloc[:start]
    check = clean.iloc[start:end]
    scores = base_scores(train, check.drop(columns="Class"), jobs)
    features, ranks = rank_features(scores)
    return {
        "scores": scores,
        "features": features,
        "ranks": ranks,
        "labels": check["Class"].to_numpy(),
        "summary": split_summary(check),
    }


def fit_stack(previous, focus_queue):
    """Balance both classes inside every past forward-scored block."""
    pieces = []
    for block in previous:
        labels = block["labels"]
        eligible = (block["ranks"].min(axis=1) <= NEAR_QUEUE) | (labels == 1)
        selected = eligible if focus_queue else np.ones(len(labels), dtype=bool)
        x, y = block["features"][selected], labels[selected]
        counts = np.bincount(y.astype(np.int64), minlength=2)
        if np.any(counts == 0):
            raise ValueError("Each stack fit block must contain both classes.")
        weights = (0.5 / len(previous)) / counts[y]
        pieces.append((x, y, weights))
    x, labels, weights = map(np.concatenate, zip(*pieces))

    def objective(params):
        intercept = params[0]
        coefs = params[1:]
        linear = intercept + x @ coefs
        value = weights @ (np.logaddexp(0.0, linear) - labels * linear)
        value += 0.5 * PENALTY * (coefs @ coefs)
        residual = weights * (expit(linear) - labels)
        gradient = np.r_[residual.sum(), x.T @ residual + PENALTY * coefs]
        return value, gradient

    result = minimize(
        objective, np.zeros(x.shape[1] + 1), method="L-BFGS-B", jac=True,
        bounds=[(None, None)] + [(0.0, None)] * x.shape[1],
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Stack fit failed: {result.message}")
    return result.x[1:]


def predict(block, previous, candidates):
    scores = {}
    weights = {}
    if "stack_all" in candidates:
        weights["stack_all"] = fit_stack(previous, focus_queue=False)
        scores["stack_all"] = block["features"] @ weights["stack_all"]
    if {"stack_queue", "stack_queue_plus_prior"}.intersection(candidates):
        weights["stack_queue"] = fit_stack(previous, focus_queue=True)
        scores["stack_queue"] = block["features"] @ weights["stack_queue"]
        scores["stack_queue_plus_prior"] = fuse_ranks([scores["stack_queue"], block["scores"][PRIOR]])
    return {key: scores[key] for key in candidates}, {
        key: dict(zip(BASE_MODELS, value.tolist())) for key, value in weights.items()
    }


def stage_validation(clean, edges, output, jobs):
    times = clean["Time"]
    early_rows = np.array([len(times) * 2 // 10, len(times) * 3 // 10], dtype=int)
    warmup, midpoint = map(int, times.searchsorted(times.iloc[early_rows]))
    history_bounds = (warmup, midpoint, edges[1])
    history = []
    for start, end in zip(history_bounds[:-1], history_bounds[1:]):
        mark = time.perf_counter()
        history.append(labeled_block(clean, start, end, jobs))
        print(f"Inner block {len(history)}/2: {time.perf_counter() - mark:.1f}s", flush=True)
    inner_summaries = [block["summary"] for block in history]
    folds = []
    for number in range(1, 6):
        mark = time.perf_counter()
        block = labeled_block(clean, edges[number], edges[number + 1], jobs)
        stacked, weights = predict(block, history, CANDIDATES)
        scores = {**block["scores"], **stacked}
        folds.append({
            "fold": number,
            "validation": block["summary"],
            "meta_train_blocks": len(history),
            "weights": weights,
            "metrics": {key: evaluate(block["labels"], values) for key, values in scores.items()},
        })
        history.append(block)
        print(f"Outer fold {number}/5: {time.perf_counter() - mark:.1f}s", flush=True)
    ranked = aggregate(folds, CANDIDATES)
    selected = ranked[0]["candidate"]
    source_dir = Path(__file__).resolve().parent
    selection = {
        "data_sha256": CSV_SHA256,
        "implementation_sha256": {
            name: sha256(source_dir / name) for name in (
                "stacked_fraud.py", "fraud_experiment.py", "rank_fraud.py",
                "tune_fraud.py", "sampled_fraud.py",
            )
        },
        "device": "cpu",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "budget": BUDGET,
        "queue_focus": NEAR_QUEUE,
        "penalty": PENALTY,
        "selection_rule": "macro Recall@100 then macro Average Precision",
        "initial_meta_blocks": inner_summaries,
        "base_models": list(BASE_MODELS),
        "ranked": ranked,
        "controls": aggregate(folds, BASE_MODELS),
        "selected_candidate": selected,
        "folds": folds,
    }
    save(output / "selection.json", selection)
    print(f"Locked: {selected}, recall {ranked[0]['recall_mean']:.6f}", flush=True)
    return history, selected


def compare_known_block(clean, edges, history, selected, output, jobs):
    final = labeled_block(clean, edges[-2], edges[-1], jobs)
    scores, weights = predict(final, history, [selected])
    scores.update(final["scores"])
    labels = final["labels"]
    comparison = {
        "selection_sha256": sha256(output / "selection.json"),
        "block_role": "previously measured; comparison only",
        "selected_candidate": selected,
        "test": final["summary"],
        "weights": weights,
        "metrics": {
            key: {
                **evaluate(labels, values),
                "retrospective_capacity_for_90_percent": review_count_for_target(labels, values, 0.90),
            }
            for key, values in scores.items()
        },
    }
    save(output / "comparison.json", comparison)
    result = comparison["metrics"][selected]
    print(f"Known final block: {result['hits']} of {final['summary']['frauds']} captured "
          f"at {BUDGET}, AP {result['average_precision']:.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/stacking"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if sha256(args.data) != CSV_SHA256:
        raise ValueError("Expected the pinned dataset")
    clean = prepare(pd.read_csv(args.data))
    edges = time_boundaries(clean["Time"])
    history, selected = stage_validation(clean, edges, args.output, args.jobs)
    compare_known_block(clean, edges, history, selected, args.output, args.jobs)


if __name__ == "__main__":
    main()

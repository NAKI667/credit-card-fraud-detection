"""Compare two bounded CPU fraud experiments on the existing chronological folds."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.special import gammaln, logsumexp
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler

from fraud_experiment import (
    BUDGET, CSV_SHA256, FEATURES, SEED, evaluate, prepare, rank_at_k, sha256,
    split_summary, time_boundaries,
)


BAG_COUNT = 3
NEGATIVE_RATIO = 24
HARD_FRACTIONS = (0.25, 0.5)
TREE_CANDIDATES = ("uniform", "hard_25", "hard_50", "blend_25", "blend_50")
BUDGETS = (100, 200, 500, 1000, 2000)


def fit_bag(features, labels, indices, jobs, seed):
    estimator = ExtraTreesClassifier(
        n_estimators=72,
        max_depth=18,
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=jobs,
        random_state=seed,
    )
    return estimator.fit(features[indices], labels[indices])


def uniform_bags(features, labels, positives, negatives, check, jobs, rng):
    """Build score for each training negative from bags that omitted it."""
    negatives_per_bag = min(len(positives) * NEGATIVE_RATIO, len(negatives) // BAG_COUNT)
    negative_samples = rng.permutation(len(negatives))[:BAG_COUNT * negatives_per_bag]
    bags = negative_samples.reshape(BAG_COUNT, negatives_per_bag)
    out_of_bag_sum = np.zeros(len(negatives))
    out_of_bag_count = np.zeros(len(negatives), dtype=int)
    check_scores = np.zeros(len(check))
    for number, sample in enumerate(bags):
        model = fit_bag(features, labels, np.r_[positives, negatives[sample]], jobs, SEED + number)
        eligible = np.ones(len(negatives), dtype=bool)
        eligible[sample] = False
        out_of_bag_sum[eligible] += model.predict_proba(features[negatives[eligible]])[:, 1]
        out_of_bag_count[eligible] += 1
        check_scores += model.predict_proba(check)[:, 1]
    hard_order = negatives[np.argsort(-(out_of_bag_sum / out_of_bag_count), kind="stable")]
    return check_scores / BAG_COUNT, hard_order, negatives_per_bag


def hard_negative_bags(features, labels, positives, check, jobs, rng, hard_order,
                       negatives_per_bag, fraction):
    hard_count = round(fraction * negatives_per_bag)
    hard_pool = hard_order[:hard_count * 3]
    background_pool = hard_order[hard_count * 3:]
    check_scores = np.zeros(len(check))
    for number in range(BAG_COUNT):
        hard = rng.choice(hard_pool, hard_count, replace=False)
        background = rng.choice(background_pool, negatives_per_bag - hard_count, replace=False)
        indices = np.r_[positives, hard, background]
        model = fit_bag(features, labels, indices, jobs, SEED + 100 + number)
        check_scores += model.predict_proba(check)[:, 1]
    return check_scores / BAG_COUNT


def tree_scores(train, check, jobs, candidates):
    features = train[FEATURES].to_numpy(dtype=np.float32)
    check = check[FEATURES].to_numpy(dtype=np.float32)
    labels = train["Class"].to_numpy()
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    rng = np.random.default_rng(SEED)
    uniform, hard_order, negatives_per_bag = uniform_bags(
        features, labels, positives, negatives, check, jobs, rng
    )
    scores = {"uniform": uniform}
    for fraction in HARD_FRACTIONS:
        pct = round(fraction * 100)
        hard_name, blend_name = f"hard_{pct}", f"blend_{pct}"
        if hard_name in candidates or blend_name in candidates:
            hard_rng = np.random.default_rng(SEED + pct)
            hard = hard_negative_bags(features, labels, positives, check, jobs, hard_rng,
                                      hard_order, negatives_per_bag, fraction)
            scores[hard_name] = hard
            scores[blend_name] = (rankdata(hard) + rankdata(uniform)) / 2
    return {key: scores[key] for key in candidates}


DENSITY_CONFIGS = (
    (6, 2, 0.0), (10, 4, 0.0), (10, 4, 0.25),
    (10, 4, 0.5), (16, 4, 0.0), (16, 4, 0.25),
)
DENSITY_CANDIDATES = tuple(
    f"density_{width}_c{components}_tree{int(weight * 100)}"
    for width, components, weight in DENSITY_CONFIGS
)


def component_log_density(model, x, df=4):
    """Use Student-t rather than Gaussian tails around learned components."""
    columns = []
    dim = x.shape[1]
    normalizing = gammaln((df + dim) / 2) - gammaln(df / 2) - (dim / 2) * np.log(df * np.pi)
    for center, whitening, weight in zip(model.means_, model.precisions_cholesky_, model.weights_):
        distance_sq = np.square((x - center) @ whitening).sum(axis=1)
        log_det = np.log(np.diag(whitening)).sum()
        columns.append(np.log(weight) + normalizing + log_det
                       - ((df + dim) / 2) * np.log1p(distance_sq / df))
    return logsumexp(np.column_stack(columns), axis=1)


def density_inputs(train, check):
    x = train[FEATURES].to_numpy(dtype=float, copy=True)
    x[:, -1] = np.log1p(x[:, -1])
    score = check[FEATURES].to_numpy(dtype=float, copy=True)
    score[:, -1] = np.log1p(score[:, -1])
    y = train["Class"].to_numpy()
    neg = np.flatnonzero(y == 0)
    neg = np.random.default_rng(SEED).choice(neg, min(12_000, len(neg)), replace=False)
    positive = x[y == 1]
    negative = x[neg]
    sampled = np.concatenate((positive, negative))
    targets = np.arange(len(sampled)) < len(positive)
    strengths = [
        max(average_precision_score(targets, column), average_precision_score(targets, -column))
        for column in sampled.T
    ]
    ordered = np.argsort(-np.asarray(strengths), kind="stable")
    return negative, positive, score, ordered


def density_score(negative, positive, score, order, width, components):
    indices = order[:width]
    selected = negative[:, indices]
    scaler = RobustScaler(quantile_range=(5, 95)).fit(selected)
    neg = scaler.transform(selected)
    pos = scaler.transform(positive[:, indices])
    check = scaler.transform(score[:, indices])
    negative_model = GaussianMixture(
        n_components=components * 2, reg_covar=0.0005, max_iter=100, random_state=SEED
    ).fit(neg)
    positive_model = GaussianMixture(
        n_components=components, reg_covar=0.0005, max_iter=100, random_state=SEED
    ).fit(pos)
    return component_log_density(positive_model, check) - component_log_density(negative_model, check)


def mixture_scores(train, check, jobs, candidates):
    inputs = density_inputs(train, check)
    cache = {}
    tree = None
    output = {}
    for key, (width, components, weight) in zip(DENSITY_CANDIDATES, DENSITY_CONFIGS):
        if key not in candidates:
            continue
        dims = (width, components)
        if dims not in cache:
            cache[dims] = density_score(*inputs, width, components)
        density = cache[dims]
        if weight == 0:
            output[key] = density
        else:
            if tree is None:
                tree = rankdata(tree_scores(train, check, jobs, ["uniform"])["uniform"])
            output[key] = weight * tree + (1 - weight) * rankdata(density)
    return output


def aggregate(folds, candidates):
    ranked = []
    for key in candidates:
        metrics = [fold["metrics"][key] for fold in folds]
        ranked.append({
            "candidate": key,
            "recall_mean": float(np.mean([value["recall"] for value in metrics])),
            "average_precision_mean": float(np.mean([value["average_precision"] for value in metrics])),
            "fold_hits": [value["hits"] for value in metrics],
        })
    return sorted(ranked, key=lambda row: (-row["recall_mean"], -row["average_precision_mean"]))


def save(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def select(clean, edges, output, jobs, family, score, candidates):
    folds = []
    for number in range(1, 6):
        start = time.perf_counter()
        train = clean.iloc[:edges[number]]
        check = clean.iloc[edges[number]:edges[number + 1]]
        scores = score(train, check.drop(columns="Class"), jobs, candidates)
        labels = check["Class"].to_numpy()
        folds.append({
            "fold": number,
            "validation": split_summary(check),
            "metrics": {key: evaluate(labels, value) for key, value in scores.items()},
        })
        print(f"Fold {number}/5: {time.perf_counter() - start:.1f}s", flush=True)
    ranked = aggregate(folds, candidates)
    chosen = ranked[0]
    selection = {
        "data_sha256": CSV_SHA256,
        "implementation_sha256": {
            "experiment": sha256(Path(__file__)),
            "base": sha256(Path(__file__).with_name("fraud_experiment.py")),
        },
        "family": family,
        "device": "cpu",
        "budget": BUDGET,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "selection_rule": "mean chronological Recall@100 then mean Average Precision",
        "selected_candidate": chosen["candidate"],
        "ranked": ranked,
        "folds": folds,
    }
    save(output / "selection.json", selection)
    print(f"Locked: {chosen['candidate']}, recall {chosen['recall_mean']:.6f}", flush=True)
    return chosen["candidate"]


def compare_known_block(clean, edges, output, jobs, score, selected):
    check = clean.iloc[edges[-2]:]
    labels = check["Class"].to_numpy()
    train = clean.iloc[:edges[-2]]
    scores = score(train, check.drop(columns="Class"), jobs, [selected])[selected]
    ranking = np.argsort(-scores, kind="stable")
    positions = np.flatnonzero(labels[ranking])
    target_hit = int(np.ceil(0.90 * len(positions)))
    target_capacity = int(positions[target_hit - 1]) + 1
    test = {
        "data_sha256": CSV_SHA256,
        "selected_candidate": selected,
        "selection_sha256": sha256(output / "selection.json"),
        "block_role": "previously measured; comparison only",
        "test": split_summary(check),
        "metrics": evaluate(labels, scores),
        "review_capacity_sensitivity": [rank_at_k(labels, scores, k) for k in BUDGETS],
        "retrospective_capacity_for_90_percent": rank_at_k(labels, scores, target_capacity),
    }
    save(output / "comparison.json", test)
    print(f"Known final block: {test['metrics']['hits']} of {test['test']['frauds']} captured "
          f"at {BUDGET}; {target_capacity} alerts to reach 90 percent", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("trees", "density"))
    parser.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if sha256(args.data) != CSV_SHA256:
        raise ValueError("Expected the pinned dataset")
    clean = prepare(pd.read_csv(args.data))
    edges = time_boundaries(clean["Time"])
    family = {
        "trees": (tree_scores, TREE_CANDIDATES),
        "density": (mixture_scores, DENSITY_CANDIDATES),
    }
    score, candidates = family[args.family]
    chosen = select(clean, edges, args.output, args.jobs, args.family, score, candidates)
    compare_known_block(clean, edges, args.output, args.jobs, score, chosen)


if __name__ == "__main__":
    main()

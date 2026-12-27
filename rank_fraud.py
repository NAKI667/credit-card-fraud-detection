"""Compare queue-aware fraud rankers with chronological evaluation."""

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import RobustScaler
import xgboost as xgb

from fraud_experiment import (
    BUDGET, CSV_SHA256, FEATURES, SEED, evaluate, prepare, rank_at_k, sha256,
    split_summary, time_boundaries,
)
from tune_fraud import (
    BASELINE, CAPACITIES, TARGET, fit_candidates, review_count_for_target, write_json,
)


LAST_WINNER = "forest_signature"
CONTROLS = (BASELINE, LAST_WINNER)
RANKERS = {
    f"{feature}_{objective}_{group // 1000}k_d{depth}": {
        "features": feature, "objective": f"rank:{objective}",
        "group_size": group, "depth": depth,
    }
    for feature, objective, group, depth in product(
        ("raw", "history"), ("map", "ndcg"), (14_000, 28_000), (3, 5)
    )
}
KNN_CONFIG = {
    "history_nearest": (1, 0.0), "history_dense": (1, 0.75), "history_stable": (3, 0.75),
}
RANK_FUSIONS = {
    "raw_map_plus_control": ("raw_map_28k_d3", LAST_WINNER),
    "raw_ndcg_plus_control": ("raw_ndcg_28k_d5", LAST_WINNER),
    "history_map_plus_control": ("history_map_28k_d3", LAST_WINNER),
    "history_ndcg_plus_control": ("history_ndcg_28k_d5", LAST_WINNER),
    "history_examples_plus_control": ("history_dense", LAST_WINNER),
    "three_rankers_fusion": ("raw_map_28k_d3", "history_map_28k_d3", LAST_WINNER),
}
BATCH_CONFIG = {
    "queue_neighbors_mild": (LAST_WINNER, 0.15),
    "queue_neighbors_strong": (LAST_WINNER, 0.35),
    "history_neighbors": ("history_map_28k_d3", 0.25),
}
CANDIDATES = [*CONTROLS, *RANKERS, *KNN_CONFIG, *RANK_FUSIONS, *BATCH_CONFIG]


def chronological_batches(times, size):
    """Return row boundaries without dividing one timestamp between batches."""
    starts = np.arange(size, len(times), size)
    left = np.searchsorted(times, times[starts], side="left")
    return np.unique(np.r_[0, left, len(times)])


def get_features(frame):
    array = frame[FEATURES].to_numpy(dtype=np.float32, copy=True)
    array[:, -1] = np.log1p(array[:, -1])
    return array


def distance_columns(past, labels, check, jobs):
    """Get distances to prior cases only; use only past labels and past statistics."""
    positive = past[labels == 1]
    negative = past[labels == 0]
    if len(positive) < 3 or len(negative) < 12:
        raise ValueError("Komşuluk puanı için geçmiş etiket sayısı yetersiz.")
    rng = np.random.default_rng(SEED)
    sampled_negative = negative[rng.choice(len(negative), min(16_000, len(negative)), replace=False)]
    sample = np.concatenate((positive, sampled_negative))
    sample_labels = np.arange(len(sample)) < len(positive)
    strengths = np.array([
        max(average_precision_score(sample_labels, col),
            average_precision_score(sample_labels, -col))
        for col in sample.T
    ])
    ordered_features = np.argsort(-strengths, kind="stable")
    output = []
    for width in (6, 10):
        columns = ordered_features[:width]
        scaler = RobustScaler().fit(sampled_negative[:, columns])
        fit_pos = scaler.transform(positive[:, columns])
        fit_neg = scaler.transform(sampled_negative[:, columns])
        future = scaler.transform(check[:, columns])
        pos_dist = cKDTree(fit_pos).query(future, k=3, workers=jobs)[0]
        neg_dist = cKDTree(fit_neg).query(future, k=12, workers=jobs)[0][:, -1]
        output.extend([np.log1p(pos_dist[:, 0]), np.log1p(pos_dist[:, 2]), np.log1p(neg_dist)])
    return np.column_stack(output).astype(np.float32)


def history_training_features(base, labels, times, jobs):
    """Generate forward-only features for every scored training block."""
    edges = chronological_batches(times, 28_000)
    warmup = int(edges[1])
    blocks = [
        distance_columns(base[:start], labels[:start], base[start:end], jobs)
        for start, end in zip(edges[1:-1], edges[2:])
    ]
    if not blocks:
        raise ValueError("Geçmiş özellikleri oluşturmak için sıcak başlangıç gerekli.")
    return warmup, np.column_stack((base[warmup:], np.concatenate(blocks)))


def percentiles(scores):
    return rankdata(scores, method="average") / len(scores)


def fuse_ranks(scores):
    """Give more weight to evidence close to the front of any queue."""
    return np.sum([1.0 / (40 + rankdata(-value, method="average")) for value in scores], axis=0)


def batch_graph(train, check, jobs):
    """Find nearest points in the completed scoring block, using input features only."""
    scaler = RobustScaler().fit(train)
    # PCA has 28 components. Use the first ten dimensions for this local graph.
    processed = scaler.transform(check)[:, :10]
    return cKDTree(processed).query(processed, k=7, workers=jobs)


def neighbor_support(score, graph):
    distances, neighbors = graph
    current_rank = percentiles(score)
    high = current_rank >= 1 - 300 / len(score)
    other = neighbors != np.arange(len(score))[:, None]
    contributions = (high[neighbors] & other) / (1 + distances)
    return current_rank, contributions.max(axis=1)


def ranker_matrices(base_train, train_labels, times, base_check, size, jobs):
    batches = chronological_batches(times, size)
    rng = np.random.default_rng(SEED)
    sampled_groups = []
    for start, end in zip(batches[:-1], batches[1:]):
        labels = train_labels[start:end]
        positive = np.flatnonzero(labels == 1)
        negative = np.flatnonzero(labels == 0)
        # Groups without both classes cannot contribute ranking pairs.
        if len(positive) and len(negative):
            sample = rng.choice(negative, min(6_000, len(negative)), replace=False)
            sampled_groups.append(np.sort(np.r_[positive, sample]) + start)
    if not sampled_groups:
        raise ValueError("Eğitimde karşılaştırılabilir sıralama grubu bulunamadı.")
    indices = np.concatenate(sampled_groups)
    qid = np.repeat(np.arange(len(sampled_groups), dtype=np.uint32),
                    [len(group) for group in sampled_groups])
    train = xgb.QuantileDMatrix(base_train[indices], label=train_labels[indices],
                                qid=qid, nthread=jobs)
    check = xgb.QuantileDMatrix(base_check, ref=train, nthread=jobs)
    return train, check


def fit_ranking(train, check, names, device, jobs):
    needed = set(names)
    for name in names:
        needed.update(RANK_FUSIONS.get(name, ()))
        if name in BATCH_CONFIG:
            needed.add(BATCH_CONFIG[name][0])
    controls = [key for key in CONTROLS if key in needed]
    scored = fit_candidates(train, check, controls, device, jobs) if controls else {}

    base_train = get_features(train)
    train_labels = train["Class"].to_numpy()
    times = train["Time"].to_numpy()
    base_check = get_features(check)
    uses_history = any(name.startswith("history_") for name in needed)
    views = {"raw": (base_train, train_labels, times, base_check)}
    if uses_history:
        check_distance = distance_columns(base_train, train_labels, base_check, jobs)
        need_ranker_history = any(name in RANKERS and RANKERS[name]["features"] == "history"
                                  for name in needed)
        if need_ranker_history:
            warmup, extended = history_training_features(base_train, train_labels, times, jobs)
            views["history"] = (extended, train_labels[warmup:], times[warmup:],
                                np.column_stack((base_check, check_distance)))
        for name, (neighbor, ratio) in KNN_CONFIG.items():
            if name in needed:
                offset = 0 if neighbor == 1 else 1
                scored[name] = (ratio * (check_distance[:, 2] + check_distance[:, 5])
                                - check_distance[:, offset] - check_distance[:, offset + 3])

    cache = {}
    for key, config in RANKERS.items():
        if key not in needed:
            continue
        feature = config["features"]
        group = config["group_size"]
        if (feature, group) not in cache:
            cache[feature, group] = ranker_matrices(*views[feature], group, jobs)
        xgb_train, xgb_check = cache[feature, group]
        model = xgb.train({
            "objective": config["objective"], "device": device, "tree_method": "hist",
            "max_depth": config["depth"], "eta": 0.045, "lambda": 6, "min_child_weight": 1,
            "subsample": 0.9, "colsample_bytree": 0.85, "seed": SEED, "nthread": jobs,
            "lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": 100,
        }, xgb_train, num_boost_round=180)
        accelerator = json.loads(model.save_config())["learner"]["generic_param"]["device"]
        if device == "cuda" and not accelerator.startswith("cuda"):
            raise RuntimeError("Sıralama modelinde CUDA beklenirken CPU kullanıldı.")
        scored[key] = model.predict(xgb_check)

    for name, keys in RANK_FUSIONS.items():
        if name in needed:
            scored[name] = fuse_ranks([scored[key] for key in keys])
    graph = batch_graph(base_train, base_check, jobs) if needed.intersection(BATCH_CONFIG) else None
    for name, (key, weight) in BATCH_CONFIG.items():
        if name in needed:
            current, neighbor = neighbor_support(scored[key], graph)
            scored[name] = current + weight * neighbor
    return {key: scored[key] for key in names}


def aggregate(folds, candidates):
    return sorted([{
        "candidate": key,
        "macro_recall_at_100": float(np.mean([f["metrics"][key]["recall"] for f in folds])),
        "macro_ap": float(np.mean([f["metrics"][key]["average_precision"] for f in folds])),
        "hits": [f["metrics"][key]["hits"] for f in folds],
    } for key in candidates], key=lambda x: (-x["macro_recall_at_100"], -x["macro_ap"]))


def code_lock():
    return {name: sha256(Path(__file__).resolve().with_name(name))
            for name in ("rank_fraud.py", "fraud_experiment.py", "tune_fraud.py")}


def select(data, edges, output, device, jobs):
    folds = []
    for number in range(1, 6):
        start = time.perf_counter()
        train = data.iloc[:edges[number]]
        check = data.iloc[edges[number]:edges[number + 1]]
        scores = fit_ranking(train, check.drop(columns="Class"), CANDIDATES, device, jobs)
        labels = check["Class"].to_numpy()
        previous = aggregate(folds, CANDIDATES)[0]["candidate"] if folds else None
        missed = np.ones(len(check), dtype=bool)
        missed[np.argsort(-scores[LAST_WINNER], kind="stable")[:BUDGET]] = False
        missed_positions = np.flatnonzero((labels == 1) & missed)
        results = {key: evaluate(labels, score) for key, score in scores.items()}
        folds.append({
            "fold": number, "block": split_summary(check), "metrics": results,
            "selected_using_prior_folds": previous,
            "prior_selector_test": results[previous] if previous else None,
            "miss_analysis": {
                "misses_from_prior_model_at_100": len(missed_positions),
                "next_900_alerts_contain": rank_at_k(labels, scores[LAST_WINNER], 1_000)["hits"]
                - results[LAST_WINNER]["hits"],
                "other_prespecified_methods_recover_at_100": int(np.logical_or.reduce([
                    np.isin(missed_positions, np.argsort(-score, kind="stable")[:BUDGET])
                    for key, score in scores.items() if key not in CONTROLS
                ]).sum()),
            },
        })
        write_json(output / "validation-progress.json", {"folds": folds})
        print(f"Doğrulama {number}/5 · {len(CANDIDATES)} yöntem · "
              f"{time.perf_counter() - start:.1f} sn", flush=True)
    ranked = aggregate(folds, CANDIDATES)
    chosen = ranked[0]["candidate"]
    write_json(output / "selection.json", {
        "dataset_sha256": CSV_SHA256, "code_sha256": code_lock(), "device": device,
        "xgboost_version": xgb.__version__, "jobs": jobs, "budget": BUDGET,
        "selection_rule": "macro recall@100, then macro average precision",
        "chosen": chosen, "ranked": ranked, "folds": folds,
    })
    (output / "validation-progress.json").unlink(missing_ok=True)
    print(f"Kilitli seçim: {chosen}, doğrulama Recall@100 {ranked[0]['macro_recall_at_100']:.4f}",
          flush=True)


def compare(data, edges, output, device, jobs):
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    if (selection["dataset_sha256"], selection["code_sha256"], selection["device"],
            selection["xgboost_version"], selection["jobs"], selection["budget"]) != (
            CSV_SHA256, code_lock(), device, xgb.__version__, jobs, BUDGET):
        raise ValueError("Son blok, kilitli yazılım ve eğitim ayarlarıyla değerlendirilmelidir.")
    chosen = selection["chosen"]
    if chosen != selection["ranked"][0]["candidate"]:
        raise ValueError("Seçilen aday ve doğrulama sırası eşleşmiyor.")
    train = data.iloc[:edges[-2]]
    check = data.iloc[edges[-2]:]
    candidates = list(dict.fromkeys((*CONTROLS, chosen)))
    scores = fit_ranking(train, check.drop(columns="Class"), candidates, device, jobs)
    labels = check["Class"].to_numpy()
    results = {
        "previously_observed_holdout": True, "holdout": split_summary(check), "chosen": chosen,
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
    parser.add_argument("--output", type=Path, default=Path("results/ranking"))
    args = parser.parse_args()
    if sha256(args.data) != CSV_SHA256:
        raise ValueError("CSV dosyası sabitlenmiş veriyle eşleşmiyor.")
    data = prepare(pd.read_csv(args.data))
    edges = time_boundaries(data["Time"])
    stage = select if args.stage == "select" else compare
    stage(data, edges, args.output, args.device, args.jobs)


if __name__ == "__main__":
    main()

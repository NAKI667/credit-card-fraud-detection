"""Select fraud models on chronological validation and compare the frozen winner."""

import argparse
from itertools import product
import json
from pathlib import Path
import time
from warnings import catch_warnings, filterwarnings

import catboost
from catboost import CatBoostClassifier
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb

from fraud_experiment import (
    BUDGET, CSV_SHA256, FEATURES, SEED, evaluate, make_models, prepare,
    rank_at_k, sha256, split_summary, time_boundaries,
)

TARGET = 0.90
CAPACITIES = (25, 50, BUDGET, 150, 200, 300, 500, 1_000, 2_000)
BASELINE = "forest"
SEARCH_SCHEMA = 1

# Every configuration and every blend is fixed before candidate holdout scoring.
BOOST_GRID = [
    (f"xgb_d{depth}_{weight}_r{rounds}", "xgb", {
        "depth": depth, "weight": weight, "rounds": rounds, "variant": "base",
    })
    for depth, weight, rounds in product((3, 5, 7), ("none", "sqrt", "full"), (300, 600))
]
CANDIDATES = [
    ("forest", "classic", {"name": "forest"}),
    ("logistic", "classic", {"name": "logistic"}),
    ("tree", "classic", {"name": "tree"}),
    *BOOST_GRID,
    ("xgb_logamount", "xgb", {"depth": 5, "weight": "sqrt", "rounds": 500, "variant": "amount"}),
    ("xgb_clock", "xgb", {"depth": 5, "weight": "sqrt", "rounds": 500, "variant": "clock"}),
    *[
        (f"cat_d{depth}_{weight}", "cat", {"depth": depth, "weight": weight})
        for depth, weight in product((4, 6), ("none", "sqrt", "full"))
    ],
    ("balanced_tree_2x", "balanced_tree", {"negative_ratio": 2}),
    ("balanced_tree_8x", "balanced_tree", {"negative_ratio": 8}),
    ("rbf_svm", "svm", {}),
    ("anomaly", "anomaly", {}),
    ("signature_all", "signature", {"dimensions": 29, "ratio": False}),
    ("signature_6", "signature", {"dimensions": 6, "ratio": False}),
    ("signature_density_6", "signature", {"dimensions": 6, "ratio": True}),
    ("signature_density_10", "signature", {"dimensions": 10, "ratio": True}),
]
BLENDS = {
    "boost_pair": {"xgb_d5_sqrt_r600": 0.5, "cat_d6_sqrt": 0.5},
    "boost_forest": {"xgb_d5_sqrt_r600": 0.65, "forest": 0.35},
    "boost_linear": {"xgb_d5_sqrt_r600": 0.75, "logistic": 0.25},
    "boost_diverse": {"xgb_d5_sqrt_r600": 0.50, "cat_d6_sqrt": 0.20,
                      "balanced_tree_8x": 0.20, "rbf_svm": 0.10},
    "boost_anomaly": {"xgb_d5_sqrt_r600": 0.85, "anomaly": 0.15},
    "boost_signature": {"xgb_d5_sqrt_r600": 0.70, "signature_all": 0.30},
    "boost_density": {"xgb_d5_sqrt_r600": 0.65, "signature_density_6": 0.35},
    "forest_signature": {"forest": 0.65, "signature_density_10": 0.35},
    "balanced_signature": {"balanced_tree_2x": 0.75, "signature_6": 0.25},
}


def feature_view(frame, variant):
    view = frame[FEATURES].to_numpy(dtype=np.float32)
    if variant == "amount":
        amount = view[:, -1]
        return np.column_stack((view[:, :-1], np.log1p(amount), amount == 0))
    if variant == "clock":
        angle = (frame["Time"].to_numpy() % 86_400) * (2 * np.pi / 86_400)
        return np.column_stack((view, np.sin(angle), np.cos(angle))).astype(np.float32)
    return view


def weight_factor(labels, mode):
    count = len(labels)
    positives = int(labels.sum())
    ratio = (count - positives) / positives
    return {"none": 1.0, "sqrt": np.sqrt(ratio), "full": ratio}[mode]


def make_xgb_predictors(train, check, device, jobs):
    matrices = {}
    for variant in ("base", "amount", "clock"):
        train_matrix = xgb.QuantileDMatrix(
            feature_view(train, variant), label=train["Class"], nthread=jobs,
        )
        check_matrix = xgb.QuantileDMatrix(
            feature_view(check, variant), ref=train_matrix, nthread=jobs,
        )
        matrices[variant] = (train_matrix, check_matrix)

    def predict(params):
        train_matrix, check_matrix = matrices[params["variant"]]
        learner = xgb.train({
            "objective": "binary:logistic", "tree_method": "hist", "device": device,
            "nthread": jobs, "seed": SEED, "max_depth": params["depth"],
            "min_child_weight": 2, "eta": 0.04, "subsample": 0.85,
            "colsample_bytree": 0.85, "lambda": 4,
            "scale_pos_weight": float(weight_factor(train["Class"], params["weight"])),
        }, train_matrix, num_boost_round=params["rounds"])
        actual_device = json.loads(learner.save_config())["learner"]["generic_param"]["device"]
        if device == "cuda" and not actual_device.startswith("cuda"):
            raise RuntimeError("XGBoost GPU beklenirken CPU'ya döndü.")
        return learner.predict(check_matrix)

    return predict


def balanced_tree_scores(x_train, labels, x_check, negative_ratio):
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    count = min(len(negative), len(positive) * negative_ratio)
    rng = np.random.default_rng(SEED)
    average = np.zeros(len(x_check))
    for seed in rng.integers(0, 2**31 - 1, size=96):
        sampled = np.concatenate((rng.choice(positive, len(positive), replace=True),
                                  rng.choice(negative, count, replace=False)))
        tree = DecisionTreeClassifier(
            max_depth=9, min_samples_leaf=4, max_features="sqrt", random_state=int(seed),
        )
        tree.fit(x_train[sampled], labels[sampled])
        average += tree.predict_proba(x_check)[:, 1]
    return average / 96


def signature_scores(x_train, labels, x_check, params, jobs):
    """Rank by similarity to labeled transactions strictly before the scored block."""
    rng = np.random.default_rng(SEED)
    positive = x_train[labels == 1]
    negative = x_train[labels == 0]
    sampled_negative = negative[rng.choice(len(negative), min(len(negative), 20_000), replace=False)]
    dimensions = params["dimensions"]
    feature_indices = np.arange(x_train.shape[1])
    if dimensions < len(feature_indices):
        sampled = np.concatenate((positive, sampled_negative))
        sampled_labels = np.arange(len(sampled)) < len(positive)
        strengths = [max(average_precision_score(sampled_labels, sampled[:, index]),
                         average_precision_score(sampled_labels, -sampled[:, index]))
                     for index in feature_indices]
        feature_indices = np.argsort(-np.asarray(strengths), kind="stable")[:dimensions]

    scaler = RobustScaler().fit(sampled_negative[:, feature_indices])
    past_pos = scaler.transform(positive[:, feature_indices])
    check = scaler.transform(x_check[:, feature_indices])
    distance_pos = cKDTree(past_pos).query(check, k=3, workers=jobs)[0][:, -1]
    if not params["ratio"]:
        return -distance_pos
    past_neg = scaler.transform(sampled_negative[:, feature_indices])
    distance_neg = cKDTree(past_neg).query(check, k=12, workers=jobs)[0][:, -1]
    return np.log(distance_neg + 0.1) - np.log(distance_pos + 0.1)


def rank_blend(columns, weights):
    size = len(next(iter(columns.values())))
    scores = np.zeros(size)
    for key, weight in weights.items():
        scores += weight * rankdata(columns[key], method="average") / size
    return scores


def fit_candidates(train, check, names, device, jobs):
    required = set(names)
    for name in names:
        required.update(BLENDS.get(name, {}))
    x_train = feature_view(train, "base")
    x_check = feature_view(check, "base")
    y_train = train["Class"].to_numpy()
    scored = {}
    classic = make_models(jobs)
    xgb_predict = None
    for key, family, params in CANDIDATES:
        if key not in required:
            continue
        if family == "classic":
            estimator = classic[params["name"]]
            estimator.fit(train[FEATURES], y_train)
            scores = estimator.predict_proba(check[FEATURES])[:, 1]
        elif family == "xgb":
            if xgb_predict is None:
                xgb_predict = make_xgb_predictors(train, check, device, jobs)
            scores = xgb_predict(params)
        elif family == "cat":
            estimator = CatBoostClassifier(
                iterations=500, depth=params["depth"], learning_rate=0.04,
                l2_leaf_reg=6, random_seed=SEED, thread_count=jobs, verbose=False,
                allow_writing_files=False, task_type="GPU" if device == "cuda" else "CPU",
                class_weights=[1, float(weight_factor(y_train, params["weight"]))],
            )
            estimator.fit(x_train, y_train)
            scores = estimator.predict_proba(x_check)[:, 1]
        elif family == "balanced_tree":
            scores = balanced_tree_scores(x_train, y_train, x_check, params["negative_ratio"])
        elif family == "svm":
            rng = np.random.default_rng(SEED)
            pos = np.flatnonzero(y_train == 1)
            neg = np.flatnonzero(y_train == 0)
            subset = np.concatenate((pos, rng.choice(neg, min(len(neg), 10 * len(pos)),
                                                      replace=False)))
            estimator = make_pipeline(RobustScaler(), SVC(C=2, gamma="scale", class_weight="balanced"))
            estimator.fit(np.log1p(np.abs(x_train[subset])) * np.sign(x_train[subset]), y_train[subset])
            scores = estimator.decision_function(np.log1p(np.abs(x_check)) * np.sign(x_check))
        elif family == "anomaly":
            estimator = IsolationForest(n_estimators=128, max_samples=2_048, n_jobs=jobs,
                                        random_state=SEED)
            estimator.fit(x_train[y_train == 0])
            scores = -estimator.score_samples(x_check)
        elif family == "signature":
            scores = signature_scores(x_train, y_train, x_check, params, jobs)
        else:
            raise ValueError(f"Bilinmeyen model ailesi: {family}")
        scored[key] = scores
    for name in names:
        if name in BLENDS:
            scored[name] = rank_blend(scored, BLENDS[name])
    return {name: scored[name] for name in names}


def review_count_for_target(labels, scores, recall_target):
    """Return the earliest queue size that reaches the given observed recall."""
    required = int(np.ceil(recall_target * labels.sum()))
    if not 0 < required <= labels.sum():
        raise ValueError("Hedef pozitif bir yakalama oranı olmalıdır.")
    ranking = np.argsort(-scores, kind="stable")
    hit_positions = np.flatnonzero(labels[ranking] == 1)
    return rank_at_k(labels, scores, int(hit_positions[required - 1]) + 1)


def config_for(key):
    if key in BLENDS:
        return {"family": "rank_blend", "members": BLENDS[key]}
    for name, family, params in CANDIDATES:
        if name == key:
            return {"family": family, **params}
    raise ValueError(f"Bilinmeyen aday: {key}")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def select_model(clean, edges, output, device, jobs, resume=False):
    candidates = [key for key, _, _ in CANDIDATES] + list(BLENDS)
    previous_folds = []
    if resume:
        previous = read_selection(output, device, allow_unlocked=True)
        previous_folds = previous["folds"]
        if len(previous_folds) != 5 or any(
            item["configuration"] != config_for(item["name"]) for item in previous["ranked"]
        ):
            raise ValueError("Önceki doğrulama aday ayarları mevcut çalışmayla eşleşmiyor.")
    folds = []
    for number in range(1, 6):
        start = time.perf_counter()
        train = clean.iloc[:edges[number]]
        valid = clean.iloc[edges[number]:edges[number + 1]]
        labels = valid["Class"].to_numpy()
        summary = split_summary(valid)
        existing = {}
        if previous_folds:
            previous_fold = previous_folds[number - 1]
            if previous_fold["fold"] != number or previous_fold["validation"] != summary:
                raise ValueError("Önceki katın zaman sınırları veya işlem sayısı değişti.")
            existing = previous_fold["metrics"]
        missing = [key for key in candidates if key not in existing]
        scores = fit_candidates(train, valid, missing, device, jobs) if missing else {}
        folds.append({"fold": number, "validation": summary, "metrics": {
            **existing, **{key: evaluate(labels, score) for key, score in scores.items()},
        }})
        # Persist completed folds for diagnostic review, without accessing the final block.
        write_json(output / "validation-progress.json", {"completed_folds": folds})
        print(f"Doğrulama {number}/5 · {len(candidates)} aday · {time.perf_counter() - start:.1f} sn",
              flush=True)
    ranked = []
    for candidate in candidates:
        values = [fold["metrics"][candidate] for fold in folds]
        ranked.append({
            "name": candidate, "configuration": config_for(candidate),
            "recall_mean": float(np.mean([value["recall"] for value in values])),
            "average_precision_mean": float(np.mean([value["average_precision"] for value in values])),
            "precision_mean": float(np.mean([value["precision"] for value in values])),
            "recall_min": min(value["recall"] for value in values),
            "fold_hits": [value["hits"] for value in values],
        })
    ranked.sort(key=lambda item: (-item["recall_mean"], -item["average_precision_mean"]))
    selection = {
        "schema": SEARCH_SCHEMA, "source_sha256": CSV_SHA256, "device": device,
        "review_budget": BUDGET, "target_recall": TARGET,
        "selection_rule": "macro Recall@100 then macro Average Precision",
        "selected_model": ranked[0]["name"], "ranked": ranked, "folds": folds,
        "implementation_lock": implementation_lock(),
    }
    write_json(output / "selection.json", selection)
    (output / "validation-progress.json").unlink(missing_ok=True)
    print(f"Seçim kilitlendi: {ranked[0]['name']} · CV recall {ranked[0]['recall_mean']:.4f}")


def calibrate_capacity(clean, edges, output, device, jobs):
    selection = read_selection(output, device)
    selected = selection["selected_model"]
    budgets = [k for k in CAPACITIES if k >= BUDGET]
    trials = {k: [] for k in budgets}
    fold_counts = []
    for number in range(1, 6):
        train = clean.iloc[:edges[number]]
        valid = clean.iloc[edges[number]:edges[number + 1]]
        labels = valid["Class"].to_numpy()
        scores = fit_candidates(train, valid, [selected], device, jobs)[selected]
        fold_counts.append(int(labels.sum()))
        for k in budgets:
            trials[k].append(rank_at_k(labels, scores, k)["hits"])
    capacity_table = [{
        "k": k, "fold_hits": trials[k],
        "recall_mean": float(np.mean(np.asarray(trials[k]) / fold_counts)),
    } for k in budgets]
    chosen = next((trial["k"] for trial in capacity_table if trial["recall_mean"] >= TARGET), None)
    selection["capacity_policy"] = {
        "rule": "lowest listed k at or above the fixed budget with macro validation recall >= target",
        "selected_budget": chosen, "fraud_counts": fold_counts, "trials": capacity_table,
    }
    write_json(output / "selection.json", selection)
    print(f"Doğrulamadan belirlenen ikincil bütçe: {chosen}", flush=True)


def implementation_lock():
    root = Path(__file__).resolve().parent
    return {
        "model_code_sha256": sha256(Path(__file__)),
        "baseline_code_sha256": sha256(root / "fraud_experiment.py"),
        "xgboost": xgb.__version__, "catboost": catboost.__version__, "sklearn": sklearn.__version__,
    }


def read_selection(output, device, allow_unlocked=False):
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    if any((selection["schema"] != SEARCH_SCHEMA, selection["source_sha256"] != CSV_SHA256,
            selection["device"] != device, selection["review_budget"] != BUDGET)):
        raise ValueError("Çalışma, kilitli seçimdeki veri ve cihaz ayarlarıyla eşleşmeli.")
    if not allow_unlocked and selection.get("implementation_lock") != implementation_lock():
        raise ValueError("Model uygulaması veya kütüphane sürümü değişmiş. Seçimi tekrar çalıştırın.")
    return selection


def compare_models(clean, edges, output, device, jobs):
    selection = read_selection(output, device)
    selected = selection["selected_model"]
    if selected != selection["ranked"][0]["name"]:
        raise ValueError("Kilitli aday ilk sıradaki adayla eşleşmiyor.")
    train = clean.iloc[:edges[-2]]
    check = clean.iloc[edges[-2]:]
    labels = check["Class"].to_numpy()
    if "capacity_policy" not in selection:
        raise ValueError("Son bloktan önce doğrulama kapasitesini belirleyin.")
    secondary_k = selection["capacity_policy"]["selected_budget"]
    compared = list(dict.fromkeys((BASELINE, selected)))
    scored = fit_candidates(train, check, compared, device, jobs)
    capacities = {key: [rank_at_k(labels, score, k) for k in CAPACITIES]
                  for key, score in scored.items()}
    comparison = {
        "selected_model": selected, "baseline_model": BASELINE, "review_budget": BUDGET,
        "target_recall": TARGET, "required_hits": int(np.ceil(TARGET * labels.sum())),
        "test_summary": split_summary(check), "known_holdout": True,
        "test_metrics": {key: evaluate(labels, score) for key, score in scored.items()},
        "validation_selected_budget": secondary_k,
        "validation_budget_test_metrics": {
            key: rank_at_k(labels, score, secondary_k) for key, score in scored.items()
        } if secondary_k is not None else {},
        "capacity_sensitivity": capacities,
        "minimum_reviews_for_target_observed": {
            key: review_count_for_target(labels, score, TARGET) for key, score in scored.items()
        },
    }
    write_json(output / "comparison.json", comparison)
    plot_sensitivity(output, capacities, labels.sum(), selected)
    for key, metric in comparison["test_metrics"].items():
        print(f"{key}: {metric['hits']}/{int(labels.sum())} · Recall@100 {metric['recall']:.4f} · "
              f"{metric['false_alerts']} yanlış alarm · AP {metric['average_precision']:.4f}")


def plot_sensitivity(output, capacities, total_frauds, selected):
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for key, metrics in capacities.items():
        label = "Seçilen model" if key == selected else "Önceki Random Forest"
        ax.plot(CAPACITIES, [metric["hits"] for metric in metrics], marker="o", label=label)
    ax.axhline(np.ceil(TARGET * total_frauds), color="#007c74", linestyle="--", label="%90 hedefi")
    ax.axvline(BUDGET, color="#684c20", linestyle=":", label="İlk 100 alarm")
    ax.set(xscale="log", xlabel="İncelenen işlem sayısı", ylabel="Yakalanan dolandırıcılık",
           title="Bilinen son zaman bloğunda inceleme kapasitesi")
    ax.set_xticks(CAPACITIES, labels=[str(k) for k in CAPACITIES])
    ax.set_ylim(0, int(total_frauds) + 1)
    ax.grid(axis="y", alpha=0.23)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(output / "capacity-comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "calibrate", "compare"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/optimization"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--resume-validation", action="store_true",
                        help="Mevcut aynı kat sonuçlarını koruyup yalnız yeni adayları değerlendir.")
    options = parser.parse_args()
    if options.stage != "select" and options.resume_validation:
        parser.error("--resume-validation yalnız select ile kullanılabilir.")
    if sha256(options.data) != CSV_SHA256:
        raise ValueError("CSV dosyası sabitlenmiş kaynakla eşleşmiyor.")
    clean = prepare(pd.read_csv(options.data))
    edges = time_boundaries(clean["Time"])
    with catch_warnings():
        # XGBoost can dispatch CPU-built matrices to its verified CUDA learner.
        filterwarnings("ignore", message=".*Falling back to prediction using DMatrix.*")
        if options.stage == "select":
            select_model(clean, edges, options.output, options.device, options.jobs,
                         resume=options.resume_validation)
        elif options.stage == "calibrate":
            calibrate_capacity(clean, edges, options.output, options.device, options.jobs)
        else:
            compare_models(clean, edges, options.output, options.device, options.jobs)


if __name__ == "__main__":
    main()

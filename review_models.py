"""Compare fixed neural-network and rank-fusion challengers on five validation blocks."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed, parallel_config
from scipy.stats import rankdata
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from fraud_experiment import (
    BUDGET, CSV_SHA256, FEATURES, SEED, evaluate, make_models, prepare, sha256,
    split_summary, time_boundaries, train_and_score,
)


def mlp_replica(train_x, train_y, check_x, seed):
    model = MLPClassifier(hidden_layer_sizes=(32,), activation="tanh", solver="lbfgs",
                          alpha=1.0, max_iter=200, tol=1e-4, random_state=seed)
    with threadpool_limits(limits=1):
        model.fit(train_x, train_y)
        return model.predict_proba(check_x)[:, 1], model.n_iter_


def mlp_scores(train, check, jobs):
    train_x = train[FEATURES].to_numpy(dtype=float, copy=True)
    check_x = check[FEATURES].to_numpy(dtype=float, copy=True)
    amount = FEATURES.index("Amount")
    train_x[:, amount] = np.log1p(train_x[:, amount])
    check_x[:, amount] = np.log1p(check_x[:, amount])
    scaler = StandardScaler()
    train_x = scaler.fit_transform(train_x)
    check_x = scaler.transform(check_x)
    y = train["Class"].to_numpy()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        fits = Parallel(n_jobs=jobs)(
            delayed(mlp_replica)(train_x, y, check_x, seed) for seed in range(SEED, SEED + 5)
        )
    return np.mean([scores for scores, _ in fits], axis=0), [int(n) for _, n in fits]


def reciprocal_scores(forest, logistic):
    # A closed batch is ranked without its labels. Equal scores share the mean rank.
    return (1 / (BUDGET + rankdata(-forest)) + 1 / (BUDGET + rankdata(-logistic)))


def run_review(data_path, output, jobs):
    if sha256(data_path) != CSV_SHA256:
        raise ValueError("Veri özeti beklenen sürümle eşleşmiyor.")
    clean = prepare(pd.read_csv(data_path))
    edges = time_boundaries(clean["Time"])
    folds = []
    for fold in range(1, 6):
        train = clean.iloc[:edges[fold]]
        check = clean.iloc[edges[fold]:edges[fold + 1]]
        x = check[FEATURES]
        models = make_models(jobs)
        start = time.perf_counter()
        scores = {key: train_and_score(models[key], train, x) for key in ("forest", "logistic")}
        # Within a block the mean rank and the mean rank percentile give the same order.
        scores["mean_rank"] = (rankdata(scores["forest"]) + rankdata(scores["logistic"])) / 2
        scores["reciprocal"] = reciprocal_scores(scores["forest"], scores["logistic"])
        scores["mlp"], iterations = mlp_scores(train, x, jobs)
        metrics = {key: evaluate(check["Class"].to_numpy(), s) for key, s in scores.items()}
        folds.append({"fold": fold, "validation": split_summary(check), "metrics": metrics,
                      "mlp_iterations": iterations})
        print(f"Kat {fold}/5: {time.perf_counter() - start:.1f} sn", flush=True)
    means = {key: {metric: float(np.mean([f["metrics"][key][metric] for f in folds]))
                   for metric in ("recall", "average_precision", "precision")}
             for key in folds[0]["metrics"]}
    result = {"data_sha256": CSV_SHA256, "budget": BUDGET, "sklearn": sklearn.__version__,
              "selection_rule": "macro Recall@100, then macro AP; final block excluded",
              "folds": folds, "validation_macro_mean": means}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    cli.add_argument("--output", type=Path, default=Path("results/model-review.json"))
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    run_review(args.data, args.output, args.jobs)

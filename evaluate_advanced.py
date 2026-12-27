"""Freeze the stronger validation result, stress label delay, and compare on the known block."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from fraud_experiment import BUDGET, CSV_SHA256, evaluate, prepare, sha256, split_summary, time_boundaries
from rank_fraud import CONTROLS, aggregate, code_lock, compare, fit_ranking
from residual_fraud import fit_residual, run_comparison, script_hashes
from tune_fraud import write_json


LABEL_DELAY_SECONDS = 3_600


def read_trials(root):
    trials = {}
    for family, lock in (("ranking", code_lock), ("residual", script_hashes)):
        path = root / family / "selection.json"
        trial = json.loads(path.read_text(encoding="utf-8"))
        if (trial["dataset_sha256"], trial["code_sha256"], trial["budget"],
                trial["xgboost_version"]) != (CSV_SHA256, lock(), BUDGET, xgb.__version__):
            raise ValueError(f"Doğrulama kaydı çalışma ortamıyla eşleşmiyor: {path}")
        if trial["ranked"][0]["candidate"] != trial["chosen"] or len(trial["folds"]) != 5:
            raise ValueError(f"Eksik model seçimi: {path}")
        trials[family] = trial
    return trials


def joint_validation(trials):
    merged = []
    for rank, residual in zip(trials["ranking"]["folds"], trials["residual"]["folds"]):
        if rank["fold"] != residual["fold"] or rank["block"] != residual["block"]:
            raise ValueError("İki deney aynı kronolojik doğrulama bloklarını kullanmalıdır.")
        for key in CONTROLS:
            if rank["metrics"][key] != residual["metrics"][key]:
                raise ValueError(f"Ortak kontrol metriği eşleşmiyor: {key}")
        metrics = {**rank["metrics"], **residual["metrics"]}
        previous = aggregate(merged, list(metrics))[0]["candidate"] if merged else None
        merged.append({
            "fold": rank["fold"], "block": rank["block"], "metrics": metrics,
            "selected_using_previous_folds": previous,
            "previous_selection_metrics": metrics[previous] if previous else None,
        })
    return merged


def stress_delay(data, edges, chosen, family, device, jobs):
    names = list(dict.fromkeys((*CONTROLS, chosen)))
    folds = []
    for number in range(1, 6):
        check = data.iloc[edges[number]:edges[number + 1]]
        cutoff = check["Time"].iloc[0] - LABEL_DELAY_SECONDS
        prefix = data.iloc[:edges[number]]
        cutoff_row = prefix["Time"].searchsorted(cutoff, side="right")
        delayed = prefix.iloc[:cutoff_row]
        if family == "ranking":
            scores = fit_ranking(delayed, check.drop(columns="Class"), names, device, jobs)
        else:
            scores, _ = fit_residual(delayed, check.drop(columns="Class"), names, device, jobs)
        labels = check["Class"].to_numpy()
        folds.append({
            "fold": number, "training_rows_removed": len(prefix) - len(delayed),
            "training_end": float(delayed["Time"].iloc[-1]), "block": split_summary(check),
            "metrics": {key: evaluate(labels, score) for key, score in scores.items()},
        })
        print(f"Bir saat gecikme · doğrulama {number}/5", flush=True)
    return {"seconds": LABEL_DELAY_SECONDS, "folds": folds, "ranked": aggregate(folds, names)}


def run(data, edges, root):
    trials = read_trials(root)
    folds = joint_validation(trials)
    ranked = aggregate(folds, list(folds[0]["metrics"]))
    winner = ranked[0]["candidate"]
    family = next(key for key, trial in trials.items() if trial["chosen"] == winner)
    trial = trials[family]
    study_path = root / "advanced-study.json"
    record = {
        "candidate_count": len(ranked), "new_candidate_count": len(ranked) - len(CONTROLS),
        "family": family, "selected": winner, "budget": BUDGET, "ranked": ranked,
        "prior_fold_choices": [
            {"fold": fold["fold"], "model": fold["selected_using_previous_folds"],
             "hits": fold["previous_selection_metrics"]["hits"],
             "frauds": fold["block"]["frauds"],
             "recall": fold["previous_selection_metrics"]["recall"]}
            for fold in folds if fold["previous_selection_metrics"]
        ],
    }
    record["prior_fold_selection_mean_recall"] = float(np.mean([
        fold["recall"] for fold in record["prior_fold_choices"]
    ]))
    write_json(study_path, record)
    print(f"Ortak seçim kilitlendi: {winner}, Recall@100 {ranked[0]['macro_recall_at_100']:.4f}",
          flush=True)
    device, jobs = trial["device"], trial["jobs"]
    record["development_label_delay_stress"] = stress_delay(data, edges, winner, family, device, jobs)
    write_json(study_path, record)

    testing = compare if family == "ranking" else run_comparison
    testing(data, edges, root / family, device, jobs)
    record["known_holdout_comparison"] = f"{family}/comparison.json"
    write_json(study_path, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    if sha256(args.data) != CSV_SHA256:
        raise ValueError("CSV dosyası sabitlenmiş veriyle eşleşmiyor.")
    data = prepare(pd.read_csv(args.data))
    run(data, time_boundaries(data["Time"]), args.results)


if __name__ == "__main__":
    main()

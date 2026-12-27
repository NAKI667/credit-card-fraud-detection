"""Zaman sıralı deney çıktısına başlangıç penceresi EDA ve test tanıları ekler."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from fraud_experiment import (
    BUDGET,
    CSV_SHA256,
    FEATURES,
    LABELS,
    evaluate,
    fetch_csv,
    make_models,
    prepare,
    run,
    sha256,
    time_boundaries,
    train_and_score,
)


def profile_initial_training(train, output):
    """Sonraki bloklara bakmadan yalnızca ilk eğitim penceresini özetler; uç değerleri silmez."""
    features = train[["Time", *FEATURES]]
    summary = features.describe().T
    iqr = summary["75%"] - summary["25%"]
    low = summary["25%"] - 1.5 * iqr
    high = summary["75%"] + 1.5 * iqr
    summary["iqr_outliers"] = (features.lt(low) | features.gt(high)).sum()
    summary["dtype"] = features.dtypes.astype(str)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.edgecolor": "#D1D5DB",
        "axes.linewidth": 0.9,
        "axes.labelcolor": "#374151",
        "xtick.color": "#4B5563",
        "ytick.color": "#4B5563",
        "text.color": "#1F2937",
    })
    counts = train["Class"].value_counts().reindex([0, 1], fill_value=0)
    fig, (labels_ax, amount_ax) = plt.subplots(
        1, 2, figsize=(9.2, 4.0), facecolor="#FFFFFF", layout="constrained",
        gridspec_kw={"width_ratios": [1.0, 1.35]},
    )
    for ax in (labels_ax, amount_ax):
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)

    bars = labels_ax.bar(["Meşru", "Dolandırıcılık"], counts, width=0.52,
                         color=["#CBD5E1", "#6D28D9"], edgecolor="none")
    labels_ax.set_title("Sınıf dağılımı", fontsize=12, fontweight="bold",
                        color="#1F2937", loc="left", pad=10)
    labels_ax.set(ylabel="İşlem sayısı (log ölçek)", yscale="log")
    labels_ax.bar_label(bars, labels=[f"{n:,}".replace(",", ".") for n in counts],
                        padding=5, fontsize=10.5, fontweight="bold", color="#1F2937")
    labels_ax.set_ylim(100, 4.5 * counts.max())

    # log(1 + Amount) yalnızca görselleştirme ölçeğidir; model girdisi ham tutulur.
    log_amount = np.log1p(train["Amount"])
    median_log = float(np.log1p(summary.loc["Amount", "50%"]))
    amount_ax.hist(log_amount, bins=34, color="#6D28D9", alpha=0.82,
                   edgecolor="#FFFFFF", linewidth=0.4)
    amount_ax.axvline(median_log, color="#4C1D95", linestyle="--", linewidth=1.3)
    amount_ax.text(median_log + 0.18, amount_ax.get_ylim()[1] * 0.90,
                   f"Medyan: {summary.loc['Amount', '50%']:.2f}".replace(".", ","),
                   fontsize=9.8, fontweight="bold", color="#4C1D95")
    amount_ax.set_title("İşlem tutarı dağılımı", fontsize=12, fontweight="bold",
                        color="#1F2937", loc="left", pad=10)
    amount_ax.set(xlabel="log(1 + Amount)", ylabel="İşlem sayısı")
    fig.savefig(output / "eda.png", dpi=220, facecolor="#FFFFFF")
    plt.close(fig)

    amount = summary.loc["Amount"]
    return {
        "rows": len(train),
        "frauds": int(counts[1]),
        "missing_cells": int(train.isna().sum().sum()),
        "amount": {
            "min": float(amount["min"]),
            "median": float(amount["50%"]),
            "max": float(amount["max"]),
            "iqr_outliers": int(amount["iqr_outliers"]),
        },
        "variables": summary.to_dict(orient="index"),
    }


def draw_diagnostics(output, labels, scores, metrics, selected):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.edgecolor": "#D1D5DB",
        "axes.linewidth": 0.9,
        "axes.labelcolor": "#374151",
        "xtick.color": "#4B5563",
        "ytick.color": "#4B5563",
        "text.color": "#1F2937",
    })
    best = metrics[selected]
    cells = [
        [(best["true_negatives"], "Doğru dışlama", "#F3F4F6", "#1F2937", "#4B5563"),
         (best["false_alerts"], "Yanlış alarm", "#FFFFFF", "#374151", "#4B5563")],
        [(best["missed_frauds"], "Kaçırılan", "#FFFFFF", "#4C1D95", "#4B5563"),
         (best["hits"], "Doğru alarm", "#EDE9FE", "#6D28D9", "#4C1D95")],
    ]
    fig, ax = plt.subplots(figsize=(5.6, 4.1), facecolor="#FFFFFF", layout="constrained")
    ax.set_facecolor("#FFFFFF")
    for r in range(2):
        for c in range(2):
            value, caption, fill, num_color, cap_color = cells[r][c]
            y = 1 - r
            edge = "#C4B5FD" if (r, c) == (1, 1) else "#E5E7EB"
            lw = 1.6 if (r, c) == (1, 1) else 1.0
            rect = plt.Rectangle((c, y), 1, 1, facecolor=fill, edgecolor=edge, linewidth=lw)
            ax.add_patch(rect)
            formatted = f"{value:,}".replace(",", ".")
            ax.text(c + 0.5, y + 0.57, formatted, ha="center", va="center",
                    fontsize=20, fontweight="bold", color=num_color)
            ax.text(c + 0.5, y + 0.30, caption, ha="center", va="center",
                    fontsize=10.5, color=cap_color)
    ax.set_xlim(-0.02, 2.02)
    ax.set_ylim(-0.02, 2.02)
    ax.set_xticks([0.5, 1.5], ["Alarm yok", "Alarm var"], fontsize=10.8, fontweight="bold", color="#1F2937")
    ax.set_yticks([0.5, 1.5], ["Dolandırıcılık", "Meşru"], fontsize=10.8, fontweight="bold", color="#1F2937")
    ax.tick_params(length=0, pad=8)
    ax.set_xlabel("Model kararı", fontsize=10.8, labelpad=10, color="#374151")
    ax.set_ylabel("Gerçek sınıf", fontsize=10.8, labelpad=10, color="#374151")
    ax.set_title(f"{LABELS[selected]} · İlk {BUDGET} alarm", fontsize=12.5,
                 fontweight="bold", color="#1F2937", loc="left", pad=12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(output / "confusion-matrix.png", dpi=220, facecolor="#FFFFFF")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.1), facecolor="#FFFFFF", layout="constrained")
    ax.set_facecolor("#FFFFFF")
    for model, predictions in scores.items():
        fpr, tpr, _ = roc_curve(labels, predictions)
        auc = f"{metrics[model]['roc_auc']:.3f}".replace(".", ",")
        is_best = model == selected
        color = "#6D28D9" if is_best else "#64748B"
        ax.plot(fpr, tpr, label=f"{LABELS[model]} (AUC {auc})", color=color,
                linewidth=2.3 if is_best else 1.5, zorder=4 if is_best else 3)
        if is_best:
            ax.fill_between(fpr, tpr, color="#EDE9FE", alpha=0.35, zorder=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#9CA3AF", linewidth=1.1,
            zorder=1, label="Rastgele sıralama")
    ax.set_title("ROC eğrisi", fontsize=12.5, fontweight="bold",
                 color="#1F2937", loc="left", pad=12)
    ax.set(xlabel="Yanlış pozitif oranı (FPR)", ylabel="Doğru pozitif oranı (TPR)",
           xlim=(-0.01, 1.01), ylim=(-0.02, 1.04))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#E5E7EB", linewidth=0.7)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF",
              edgecolor="#E5E7EB", framealpha=0.95, fontsize=9.8)
    fig.savefig(output / "roc.png", dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def run_diagnostics(data_path, output, jobs, on_eda=None):
    """Temel deneye ilk pencere EDA ve sabit kapasiteli test tanıları ekler."""
    if sha256(data_path) != CSV_SHA256:
        raise ValueError(f"Analiz için sabitlenmiş Kaggle CSV sürümü gerekli: {data_path}")

    clean = prepare(pd.read_csv(data_path))
    edges = time_boundaries(clean["Time"])
    output.mkdir(parents=True, exist_ok=True)
    initial_eda = profile_initial_training(clean.iloc[:edges[1]], output)
    if on_eda is not None:
        on_eda(initial_eda)

    results = run(data_path, output, jobs)
    selected = results["selected_model"]
    train, test = clean.iloc[:edges[-2]], clean.iloc[edges[-2]:]
    labels = test["Class"].to_numpy()

    # Yalnızca seçilen model yeniden skorlanır; ana deney sonuçlarıyla birebir uyum doğrulanır.
    predictions = train_and_score(make_models(jobs)[selected], train, test)
    scores = {"amount": test["Amount"].to_numpy(), selected: predictions}
    metrics = results["test_metrics"]
    for model, values in scores.items():
        measured = evaluate(labels, values)
        if measured["hits"] != metrics[model]["hits"] or not np.isclose(
            measured["average_precision"], metrics[model]["average_precision"]
        ):
            raise RuntimeError(f"Yeniden hesaplanan test skorları eşleşmedi: {model}")
        metrics[model].update(alarm_diagnostics(labels, values, measured))

    results["dataset"]["initial_train_eda"] = initial_eda
    results["test"]["all_negative_accuracy"] = float(1 - labels.mean())
    draw_diagnostics(output, labels, scores, metrics, selected)
    (output / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return results


def alarm_diagnostics(labels, scores, measured):
    tp, fp, fn = (measured[key] for key in ("hits", "false_alerts", "missed_frauds"))
    tn = len(labels) - tp - fp - fn
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "true_negatives": tn,
        "accuracy": (tp + tn) / len(labels),
        "f1": 2 * tp / (2 * tp + fp + fn),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--download", action="store_true", help="Eksik veriyi yayımlayıcıdan indir.")
    options = parser.parse_args()
    if options.download:
        fetch_csv(options.data)
    run_diagnostics(options.data, options.output, options.jobs)


if __name__ == "__main__":
    main()

"""Zaman sıralı işlem dolandırıcılığı sıralama deneyi."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import sklearn
from ranking import risk_order
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SOURCE = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud"
CSV_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
INPUT_COLUMNS = ["Time", *FEATURES, "Class"]
IDENTITY_COLUMNS = ["Time", *FEATURES]
BUDGET = 100
BUDGETS = [25, 50, BUDGET, 200, 400]
SEED = 42
LABELS = {
    "amount": "Tutar kuralı",
    "logistic": "Lojistik regresyon",
    "tree": "Karar ağacı",
    "forest": "Random Forest",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_csv(destination):
    """Yayımlayıcıdan veri setini indirir ve taşımadan önce SHA-256 ile doğrular."""
    if destination.exists():
        if sha256(destination) != CSV_SHA256:
            raise ValueError(f"SHA-256 uyuşmuyor: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as work:
        zip_path = Path(work) / "source.zip"
        csv_path = Path(work) / "creditcard.csv"
        request = Request(DOWNLOAD, headers={"User-Agent": "CreditCardFraudRanking/1.0"})
        with urlopen(request, timeout=90) as response, zip_path.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        with ZipFile(zip_path) as archive, csv_path.open("wb") as output:
            with archive.open("creditcard.csv") as source:
                shutil.copyfileobj(source, output)
        if sha256(csv_path) != CSV_SHA256:
            raise ValueError("İndirilen CSV beklenen veri sürümüyle eşleşmiyor.")
        os.replace(csv_path, destination)


def prepare(raw):
    if set(raw.columns) != set(INPUT_COLUMNS) or len(raw.columns) != len(INPUT_COLUMNS):
        raise ValueError("Beklenen Time, V1–V28, Amount ve Class sütunları bulunamadı.")
    if not np.isfinite(raw[INPUT_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Eksik veya sonlu olmayan değer bulundu.")
    if set(raw["Class"].unique()) != {0, 1}:
        raise ValueError("Class sütununda 0 ve 1 etiketleri bulunmalıdır.")
    if (raw[["Time", "Amount"]] < 0).any().any():
        raise ValueError("Time ve Amount negatif olamaz.")
    ordered = raw.sort_values("Time", kind="stable")
    duplicate_mask = ordered.duplicated(IDENTITY_COLUMNS, keep=False)
    duplicate_rows = ordered.loc[duplicate_mask]
    if len(duplicate_rows):
        # Aynı özelliklerde çelişkili sınıf etiketi varsa süreci durdur.
        conflicting = duplicate_rows.groupby(IDENTITY_COLUMNS, sort=False)["Class"].nunique()
        if conflicting.gt(1).any():
            raise ValueError("Aynı işlem özellikleri için çelişkili Class etiketleri bulundu.")
    # Time kimlik sütunlarında olduğundan tekilleştirme yalnızca aynı zaman damgasındaki tekrarları siler.
    clean = ordered.drop_duplicates(IDENTITY_COLUMNS).reset_index(drop=True)
    return clean


def time_boundaries(ordered_times):
    """Yaklaşık %40 ilk eğitim, beş %10 doğrulama bloğu ve son %10 test ayrımı."""
    row_count = len(ordered_times)
    indices = [row_count * tenth // 10 for tenth in range(4, 10)]
    # searchsorted aynı zaman damgasındaki işlemleri tek blokta tutarak sınır sızıntısını önler.
    boundaries = [0, *ordered_times.searchsorted(ordered_times.iloc[indices]), row_count]
    if np.any(np.diff(boundaries) <= 0):
        raise ValueError("Zaman sınırları boş bir veri bölümü oluşturdu.")
    return [int(index) for index in boundaries]


def make_models(jobs):
    # StandardScaler yalnızca eğitim katında öğrenilir; tüm modellerde SEED sabitlenir.
    return {
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1_000, random_state=SEED),
        ),
        "tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=20, class_weight="balanced", random_state=SEED,
        ),
        "forest": RandomForestClassifier(
            n_estimators=64, max_depth=10, min_samples_leaf=4,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=jobs,
        ),
    }


def split_summary(frame):
    return {
        "rows": len(frame),
        "frauds": int(frame["Class"].sum()),
        "start_seconds": float(frame["Time"].iloc[0]),
        "end_seconds": float(frame["Time"].iloc[-1]),
    }


def rank_at_k(labels, scores, k):
    if k <= 0 or k > len(labels):
        raise ValueError("Alarm kapasitesi 1 ile işlem sayısı arasında olmalıdır.")
    if not np.isfinite(scores).all():
        raise ValueError("İşlem skorları sonlu olmalıdır.")

    # Kayıtlar zaman sıralıdır; kararlı sıralama eşit skorda önce gelen işleme öncelik verir.
    ranking = risk_order(scores)
    cutoff = scores[ranking[k - 1]]
    top_hits = int(labels[ranking[:k]].sum())
    above = scores > cutoff
    tied = scores == cutoff
    tie_size = int(tied.sum())
    open_slots = int(k - above.sum())
    tied_hits = int(labels[tied].sum())
    above_hits = int(labels[above].sum())
    minimum = above_hits + max(0, open_slots - (tie_size - tied_hits))
    maximum = above_hits + min(tied_hits, open_slots)
    total_frauds = int(labels.sum())

    return {
        "k": k,
        "hits": top_hits,
        "false_alerts": k - top_hits,
        "missed_frauds": total_frauds - top_hits,
        "precision": top_hits / k,
        "recall": top_hits / total_frauds,
        "boundary_tie_size": tie_size,
        "boundary_tie_slots": open_slots,
        "hits_min_with_ties": minimum,
        "hits_max_with_ties": maximum,
        "hits_expected_with_random_ties": above_hits + open_slots * tied_hits / tie_size,
    }


def evaluate(labels, scores):
    if len(np.unique(labels)) != 2:
        raise ValueError("Değerlendirme bloğunda iki sınıf da bulunmalıdır.")
    return {"average_precision": float(average_precision_score(labels, scores)),
            **rank_at_k(labels, scores, BUDGET)}


def train_and_score(model, train, check):
    model.fit(train[FEATURES], train["Class"])
    return model.predict_proba(check[FEATURES])[:, 1]


def draw_figures(output, labels, scores, capacities, selected):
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
    violet, deep, lavender, slate, grid = "#6D28D9", "#4C1D95", "#EDE9FE", "#64748B", "#E5E7EB"

    fig, ax = plt.subplots(figsize=(6.8, 4.1), facecolor="#FFFFFF", layout="constrained")
    ax.set_facecolor("#FFFFFF")
    for model, predictions in scores.items():
        precision, recall, _ = precision_recall_curve(labels, predictions)
        ap = average_precision_score(labels, predictions)
        is_best = model == selected
        color = violet if is_best else slate
        lw = 2.3 if is_best else 1.5
        zorder = 4 if is_best else 3
        ax.step(recall, precision, where="post", color=color, linewidth=lw, zorder=zorder,
                label=f"{LABELS[model]} (AP {ap:.3f})".replace(".", ","))
        if is_best:
            ax.fill_between(recall, precision, step="post", color=lavender, alpha=0.55, zorder=2)
    ax.axhline(labels.mean(), color="#9CA3AF", linestyle="--", linewidth=1.1, zorder=1,
               label="Testteki dolandırıcılık oranı")
    ax.set_title("Precision–Recall eğrisi", fontsize=12.5, fontweight="bold",
                 color="#1F2937", loc="left", pad=12)
    ax.set(xlabel="Yakalama oranı (Recall)", ylabel="Alarm isabeti (Precision)",
           xlim=(-0.01, 1.01), ylim=(-0.02, 1.05))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color=grid, linewidth=0.7)
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.08), frameon=True,
              facecolor="#FFFFFF", edgecolor="#E5E7EB", framealpha=0.95, fontsize=9.8)
    fig.savefig(output / "precision-recall.png", dpi=220, facecolor="#FFFFFF")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.0), facecolor="#FFFFFF", layout="constrained")
    ax.set_facecolor("#FFFFFF")
    total_frauds = int(labels.sum())
    for model, cases in capacities.items():
        is_best = model == selected
        color = violet if is_best else slate
        hits = [case["hits"] for case in cases]
        ax.plot(BUDGETS, hits, marker="o", markersize=6.5 if is_best else 5.5,
                color=color, linewidth=2.3 if is_best else 1.5,
                zorder=4 if is_best else 3, label=LABELS[model])
        if is_best:
            ax.annotate(f"{hits[2]}/{total_frauds} vaka", xy=(BUDGET, hits[2]),
                        xytext=(BUDGET + 28, hits[2] + 2.2),
                        fontsize=10, fontweight="bold", color=deep,
                        arrowprops={"arrowstyle": "-", "color": "#C4B5FD", "lw": 1.1})
    ax.axvline(BUDGET, color=deep, linestyle="--", linewidth=1.2, alpha=0.85,
               zorder=2, label="Ana kapasite (100)")
    ax.set_title("İnceleme kapasitesine göre yakalanan vaka", fontsize=12.5, fontweight="bold",
                 color="#1F2937", loc="left", pad=12)
    ax.set(xlabel="İncelemeye alınan işlem sayısı", ylabel="Yakalanan dolandırıcılık",
           xticks=BUDGETS, xlim=(10, 418), ylim=(-1.2, total_frauds + 1.5))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=grid, linewidth=0.7)
    ax.legend(loc="center right", frameon=True, facecolor="#FFFFFF",
              edgecolor="#E5E7EB", framealpha=0.95, fontsize=9.8)
    fig.savefig(output / "alert-capacity.png", dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def run(data_path, output, jobs):
    digest = sha256(data_path)
    if digest != CSV_SHA256:
        raise ValueError(f"Analiz için sabitlenmiş Kaggle CSV sürümü gerekli: {data_path}")
    raw = pd.read_csv(data_path)
    clean = prepare(raw)
    edges = time_boundaries(clean["Time"])
    folds = []
    for fold in range(1, 6):
        train = clean.iloc[:edges[fold]]
        validation = clean.iloc[edges[fold]:edges[fold + 1]]
        y = validation["Class"].to_numpy()
        models = make_models(jobs)
        metrics = {"amount": evaluate(y, validation["Amount"].to_numpy())}
        for key, model in models.items():
            metrics[key] = evaluate(y, train_and_score(model, train, validation))
        folds.append({"fold": fold, "train": split_summary(train),
                      "validation": split_summary(validation), "metrics": metrics})
        print(f"Doğrulama {fold}/5 tamamlandı.", flush=True)

    means = {
        model: {
            metric: float(np.mean([fold["metrics"][model][metric] for fold in folds]))
            for metric in ("average_precision", "precision", "recall", "hits", "false_alerts")
        }
        for model in LABELS
    }
    selected = max(models, key=lambda key: (means[key]["recall"], means[key]["average_precision"]))
    test = clean.iloc[edges[-2]:]
    full_train = clean.iloc[:edges[-2]]
    y_test = test["Class"].to_numpy()
    fixed_model = make_models(jobs)[selected]
    test_scores = {"amount": test["Amount"].to_numpy(),
                   selected: train_and_score(fixed_model, full_train, test)}
    test_metrics = {key: evaluate(y_test, scores) for key, scores in test_scores.items()}
    capacities = {
        key: [rank_at_k(y_test, scores, k) for k in BUDGETS]
        for key, scores in test_scores.items()
    }
    results = {
        "evaluation_scope": "historical_exploratory",
        "dataset": {
            "url": SOURCE, "sha256": digest, "raw_rows": len(raw),
            "raw_frauds": int(raw["Class"].sum()), "missing_cells": int(raw.isna().sum().sum()),
            "removed_rows": len(raw) - len(clean),
            "removed_frauds": int(raw["Class"].sum() - clean["Class"].sum()),
            "clean": split_summary(clean),
            "training_nonzero_amount_median": float(
                full_train.loc[full_train["Amount"].gt(0), "Amount"].median()
            ),
        },
        "review_budget": BUDGET,
        "folds": folds,
        "validation_macro_mean": means,
        "selected_model": selected,
        "final_train": split_summary(full_train),
        "test": split_summary(test),
        "test_metrics": test_metrics,
        "test_capacity_sensitivity": capacities,
        "versions": {
            "pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    draw_figures(output, y_test, test_scores, capacities, selected)
    (output / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--download", action="store_true", help="Eksik veriyi yayımlayıcıdan indir.")
    parser.add_argument("--jobs", type=int, default=4)
    options = parser.parse_args()
    if options.download:
        fetch_csv(options.data)
    results = run(options.data, options.output, options.jobs)
    best = results["selected_model"]
    metric = results["test_metrics"][best]
    print(f"Keşifsel tarihsel tekrar / {LABELS[best]}: {metric['hits']}/{results['test']['frauds']} "
          f"dolandırıcılık, {metric['false_alerts']} yanlış alarm, AP {metric['average_precision']:.4f}")


if __name__ == "__main__":
    main()

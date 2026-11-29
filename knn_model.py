"""
KNN model for predicting cancellation (is_cancel).

Usage:
    python knn_model.py kkbox_transactions.csv [--out knn_results]

Steps:
    1. Load the shared train / validation / test splits (prepare_data.py).
    2. One-hot encode payment method, scale list price.
    3. Undersample the training set: only ~3% of transactions are
       cancellations and KNN has no class_weight option, so we keep every
       cancellation and a random sample of non-cancellations (1:1).
    4. Tune k on the validation set (PR-AUC), then pick the probability
       threshold with the best F1 on the validation set.
    5. Evaluate once on the test set and compare with a baseline that
       always predicts "not cancelled".
    6. Permutation importance: how much PR-AUC drops when one feature is
       shuffled.
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prepare_data import BINARY, CATEGORICAL, NUMERIC, RANDOM_STATE, load_splits

K_VALUES = [5, 15, 31, 51, 101, 201]
UNDERSAMPLE_RATIO = 1.0  # non-cancellations kept per cancellation
IMPORTANCE_SAMPLE = 50_000
IMPORTANCE_REPEATS = 3

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def make_model(k):
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
        ("bin", "passthrough", BINARY),
    ])
    return Pipeline([("prep", prep),
                     ("knn", KNeighborsClassifier(n_neighbors=k, n_jobs=-1))])


def undersample(X, y, ratio, seed=RANDOM_STATE):
    pos = y[y == 1].index
    neg = y[y == 0].sample(n=int(len(pos) * ratio), random_state=seed).index
    idx = pos.union(neg)
    return X.loc[idx], y.loc[idx]


def metrics_at(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
    }


def best_f1_threshold(y_true, proba):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = np.argmax(f1[:-1])
    return float(thresholds[best])


def permutation_importance(model, X, y, rng):
    base = average_precision_score(y, model.predict_proba(X)[:, 1])
    rows = []
    for col in CATEGORICAL + NUMERIC + BINARY:
        drops = []
        for _ in range(IMPORTANCE_REPEATS):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].values)
            drops.append(base - average_precision_score(y, model.predict_proba(Xp)[:, 1]))
        rows.append({"feature": col, "pr_auc_drop": np.mean(drops), "sd": np.std(drops)})
    return pd.DataFrame(rows).sort_values("pr_auc_drop", ascending=False)


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="knn_results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)

    X_train, X_val, X_test, y_train, y_val, y_test = load_splits(args.csv)
    print(f"train {len(y_train):,} | validation {len(y_val):,} | test {len(y_test):,}"
          f" | cancel rate {100 * y_train.mean():.2f}%")
    X_bal, y_bal = undersample(X_train, y_train, UNDERSAMPLE_RATIO)
    print(f"undersampled training set: {len(y_bal):,} rows ({100 * y_bal.mean():.0f}% cancellations)")
    print(f"unique feature combinations in training set: {len(X_bal.drop_duplicates()):,}")

    # 1. tune k on validation -------------------------------------------------
    print("\nTuning k on the validation set:")
    tuning = []
    for k in K_VALUES:
        model = make_model(k).fit(X_bal, y_bal)
        proba = model.predict_proba(X_val)[:, 1]
        tuning.append({"k": k, "val_pr_auc": average_precision_score(y_val, proba),
                       "val_roc_auc": roc_auc_score(y_val, proba)})
        print(f"  k={k:<4} PR-AUC={tuning[-1]['val_pr_auc']:.4f}  ROC-AUC={tuning[-1]['val_roc_auc']:.4f}")
    tuning = pd.DataFrame(tuning)
    best_k = int(tuning.loc[tuning["val_pr_auc"].idxmax(), "k"])

    model = make_model(best_k).fit(X_bal, y_bal)
    threshold = best_f1_threshold(y_val, model.predict_proba(X_val)[:, 1])
    print(f"\nbest k = {best_k}, threshold (best F1 on validation) = {threshold:.3f}")

    # 2. evaluate on test ----------------------------------------------------
    proba_test = model.predict_proba(X_test)[:, 1]
    knn = metrics_at(y_test, proba_test, threshold)
    baseline = {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                "pr_auc": float(y_test.mean()), "roc_auc": 0.5}
    results = pd.DataFrame({"KNN": knn, "Baseline (always 'not cancelled')": baseline}).T
    cm = confusion_matrix(y_test, (proba_test >= threshold).astype(int))
    print("\nTest set results:")
    print(results.round(4).to_string())
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(cm, index=["actual 0", "actual 1"], columns=["pred 0", "pred 1"]).to_string())
    print(f"accuracy (for reference only): {np.trace(cm) / cm.sum():.4f}"
          f"  vs baseline {1 - y_test.mean():.4f}")

    # 3. permutation importance ---------------------------------------------
    sample = X_test.sample(n=min(IMPORTANCE_SAMPLE, len(X_test)), random_state=RANDOM_STATE)
    importance = permutation_importance(model, sample, y_test.loc[sample.index], rng)
    print("\nPermutation importance (drop in PR-AUC when the feature is shuffled):")
    print(importance.round(4).to_string(index=False))

    # 4. save ----------------------------------------------------------------
    tuning.to_csv(os.path.join(args.out, "knn_tuning.csv"), index=False)
    results.to_csv(os.path.join(args.out, "knn_test_results.csv"))
    importance.to_csv(os.path.join(args.out, "knn_permutation_importance.csv"), index=False)
    with open(os.path.join(args.out, "knn_summary.json"), "w") as f:
        json.dump({"best_k": best_k, "threshold": threshold,
                   "undersample_ratio": UNDERSAMPLE_RATIO,
                   "test": {k: round(float(v), 4) for k, v in knn.items()},
                   "confusion_matrix": cm.tolist()}, f, indent=2)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(tuning["k"], tuning["val_pr_auc"], color=BLUE, linewidth=2, marker="o", markersize=8)
    ax.scatter([best_k], [tuning["val_pr_auc"].max()], s=120, facecolor="none",
               edgecolor=INK, linewidth=1.5, zorder=3)
    ax.annotate(f"best k = {best_k}", (best_k, tuning["val_pr_auc"].max()),
                textcoords="offset points", xytext=(8, 8), fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(K_VALUES, [str(k) for k in K_VALUES])
    style(ax, "KNN: validation PR-AUC by number of neighbors", "k (log scale)", "Validation PR-AUC")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "knn_tuning.png"), dpi=200)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y_test, proba_test)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(recall, precision, color=BLUE, linewidth=2, label=f"KNN (PR-AUC = {knn['pr_auc']:.3f})")
    ax.axhline(y_test.mean(), color=ORANGE, linewidth=2, linestyle="--",
               label=f"Baseline (PR-AUC = {y_test.mean():.3f})")
    ax.scatter([knn["recall"]], [knn["precision"]], s=70, color=INK, zorder=3)
    ax.annotate(f"chosen threshold\nprecision {knn['precision']:.2f}, recall {knn['recall']:.2f}",
                (knn["recall"], knn["precision"]), textcoords="offset points", xytext=(10, 10),
                fontsize=8, color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(0.3, precision[:-1].max() * 1.1))
    style(ax, "KNN precision-recall curve (test set)", "Recall", "Precision")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "knn_pr_curve.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    imp = importance.sort_values("pr_auc_drop")
    ax.barh(imp["feature"], imp["pr_auc_drop"], xerr=imp["sd"], color=BLUE, height=0.6,
            edgecolor="white", linewidth=2, error_kw={"ecolor": MUTED, "capsize": 3})
    style(ax, "KNN permutation importance (test sample)", "Drop in PR-AUC when shuffled", "")
    ax.yaxis.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "knn_importance.png"), dpi=200)
    plt.close(fig)

    print(f"\nSaved results and figures to {args.out}/")


if __name__ == "__main__":
    main()

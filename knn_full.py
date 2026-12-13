"""
KNN models for is_cancel, set up exactly like logistic_regression.py so the
results can be compared side by side:
    - full dataset (all transactions)
    - features: payment_plan_days, payment_method_id, plan_list_price, actual_amount_paid
    - GroupShuffleSplit by user (msno), random_state=42: 64% train / 16% validation / 20% test
    - StandardScaler on numeric features, one-hot payment method (drop='first')
    - threshold 0.5, same evaluation metrics and baseline

Model 1: plain KNN (unweighted)
Model 2: balanced KNN. KNN has no class_weight option, so the training set is
         undersampled to a 1:1 ratio of cancellations to non-cancellations.

k is chosen on the validation set by Average Precision.

Speed: transactions with identical features always get identical KNN
predictions, so each unique feature combination is predicted once and mapped
back to every row. The results are exactly the same as predicting row by row.

Usage:
    python knn_full.py kkbox_transactions.csv [--out knn_full_results]
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, log_loss, mean_squared_error, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = ["payment_plan_days", "payment_method_id", "plan_list_price", "actual_amount_paid"]
NUMERIC_COLS = ["payment_plan_days", "plan_list_price", "actual_amount_paid"]
CATEGORICAL_COLS = ["payment_method_id"]
TARGET = "is_cancel"
RANDOM_STATE = 42
THRESHOLD = 0.5
K_VALUES = [5, 15, 31, 51, 101, 201, 501, 1001, 2001, 5001]

BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ------------------------------------------------------------ data and split
def load_and_split(path):
    """Same steps as logistic_regression.py."""
    df = pd.read_csv(path)
    data = df[FEATURES + [TARGET, "msno"]].dropna().copy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    dev_idx, test_idx = next(splitter.split(data, groups=data["msno"]))
    development = data.iloc[dev_idx]
    test = data.iloc[test_idx]
    train_idx, val_idx = next(splitter.split(development, groups=development["msno"]))
    train = development.iloc[train_idx]
    val = development.iloc[val_idx]
    return train, val, test


def undersample(train):
    pos = train[train[TARGET] == 1]
    neg = train[train[TARGET] == 0].sample(n=len(pos), random_state=RANDOM_STATE)
    return pd.concat([pos, neg])


# ------------------------------------------------------------------ model
def make_model(k):
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_COLS),
    ])
    return Pipeline([("preprocessor", prep),
                     ("classifier", KNeighborsClassifier(n_neighbors=k, n_jobs=-1))])


def predict_proba_fast(model, X):
    """Predict once per unique feature combination, then map back to every row."""
    unique = X[FEATURES].drop_duplicates().reset_index(drop=True)
    unique["prob"] = model.predict_proba(unique[FEATURES])[:, 1]
    merged = X[FEATURES].merge(unique, on=FEATURES, how="left")
    return merged["prob"].to_numpy()


def evaluate(y, prob, threshold=THRESHOLD):
    pred = (prob >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Balanced Accuracy": balanced_accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "MSE (Labels)": mean_squared_error(y, pred),
        "ROC-AUC": roc_auc_score(y, prob),
        "Average Precision": average_precision_score(y, prob),
        "MSE (Probability)": mean_squared_error(y, prob),
        "Log Loss": log_loss(y, np.clip(prob, 1e-15, 1 - 1e-15)),
    }


def tune_k(fit_data, val, label):
    print(f"\nTuning k for {label} (validation Average Precision):")
    rows = []
    # k cannot be larger than the number of training rows (matters for the small sample data)
    for k in [k for k in K_VALUES if k <= len(fit_data)]:
        model = make_model(k).fit(fit_data[FEATURES], fit_data[TARGET])
        prob = predict_proba_fast(model, val)
        rows.append({"k": k, "Average Precision": average_precision_score(val[TARGET], prob),
                     "ROC-AUC": roc_auc_score(val[TARGET], prob)})
        print(f"  k={k:<4} AP={rows[-1]['Average Precision']:.4f}  ROC-AUC={rows[-1]['ROC-AUC']:.4f}")
    rows = pd.DataFrame(rows)
    best_k = int(rows.loc[rows["Average Precision"].idxmax(), "k"])
    print(f"  -> best k = {best_k}")
    return best_k, rows


# ------------------------------------------------------------------ plots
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


def grouped(frame, variable, prob_cols):
    agg = {"actual_rate": (TARGET, "mean"), "count": (TARGET, "size")}
    agg.update({c: (c, "mean") for c in prob_cols})
    g = frame.groupby(variable).agg(**agg)
    return g[g["count"] >= 30]


def plot_model_comparison(train, prob_1, prob_2, out):
    """Model 1 vs Model 2 on the training set (same idea as the logistic plots)."""
    plot_data = train.assign(prob_1=prob_1, prob_2=prob_2)
    for variable in NUMERIC_COLS:
        g = grouped(plot_data, variable, ["prob_1", "prob_2"])
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.scatter(g.index, g["actual_rate"], color=GRAY, s=36, alpha=0.8,
                   label="Observed cancellation rate", zorder=3)
        ax.plot(g.index, g["prob_1"], color=BLUE, linewidth=2, label="Model 1: Unweighted KNN")
        ax.plot(g.index, g["prob_2"], color=ORANGE, linewidth=2, label="Model 2: Balanced KNN")
        ax.set_ylim(-0.02, 1.02)
        style(ax, f"KNN comparison: {variable} (training)", variable, "Cancellation rate / score")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"knn_comparison_{variable}.png"), dpi=200)
        plt.close(fig)


def plot_train_test(train, test, prob_train, prob_test, model_name, file_tag, out):
    tr = train.assign(predicted_prob=prob_train)
    te = test.assign(predicted_prob=prob_test)
    for variable in NUMERIC_COLS:
        gtr = grouped(tr, variable, ["predicted_prob"])
        gte = grouped(te, variable, ["predicted_prob"])
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.scatter(gtr.index, gtr["actual_rate"], color=BLUE, s=36, alpha=0.6, label="Training: actual")
        ax.scatter(gte.index, gte["actual_rate"], color=ORANGE, s=36, alpha=0.6, label="Testing: actual")
        ax.plot(gtr.index, gtr["predicted_prob"], color=BLUE, linewidth=2, label="Training: predicted")
        ax.plot(gte.index, gte["predicted_prob"], color=ORANGE, linewidth=2, linestyle="--",
                label="Testing: predicted")
        style(ax, f"{model_name}: {variable}", variable, "Cancellation rate / score")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"knn_{file_tag}_{variable}.png"), dpi=200)
        plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="knn_full_results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option("display.width", 160)

    train, val, test = load_and_split(args.csv)
    for name, d in [("Training", train), ("Validation", val), ("Testing", test)]:
        print(f"{name:<10} transactions: {len(d):>8,}   cancellation rate: {d[TARGET].mean():.6f}")
    print(f"unique feature combinations in training set: {len(train[FEATURES].drop_duplicates()):,}")

    balanced_train = undersample(train)
    print(f"Model 2 training set after undersampling: {len(balanced_train):,} rows")

    k1, tuning_1 = tune_k(train, val, "Model 1: Unweighted KNN")
    k2, tuning_2 = tune_k(balanced_train, val, "Model 2: Balanced KNN")
    model_1 = make_model(k1).fit(train[FEATURES], train[TARGET])
    model_2 = make_model(k2).fit(balanced_train[FEATURES], balanced_train[TARGET])

    probs = {name: {part: predict_proba_fast(m, d) for part, d in
                    [("train", train), ("val", val), ("test", test)]}
             for name, m in [("m1", model_1), ("m2", model_2)]}

    comparison = pd.DataFrame({
        f"Model 1 (k={k1}): Validation": evaluate(val[TARGET], probs["m1"]["val"]),
        f"Model 1 (k={k1}): Testing": evaluate(test[TARGET], probs["m1"]["test"]),
        f"Model 2 (k={k2}): Validation": evaluate(val[TARGET], probs["m2"]["val"]),
        f"Model 2 (k={k2}): Testing": evaluate(test[TARGET], probs["m2"]["test"]),
        "Baseline: Validation": evaluate(val[TARGET], np.full(len(val), train[TARGET].mean())),
    })
    print("\nValidation vs. Testing Performance (threshold = 0.5):")
    print(comparison.round(4).to_string())

    for name, tag in [("m1", "Model 1"), ("m2", "Model 2")]:
        pred = (probs[name]["test"] >= THRESHOLD).astype(int)
        cm = pd.crosstab(test[TARGET].to_numpy(), pred, rownames=["actual"], colnames=["predicted"])
        print(f"\n{tag} confusion matrix (testing):\n{cm.to_string()}")

    comparison.to_csv(os.path.join(args.out, "knn_comparison.csv"))
    pd.concat([tuning_1.assign(model="Model 1"), tuning_2.assign(model="Model 2")]).to_csv(
        os.path.join(args.out, "knn_tuning.csv"), index=False)

    plot_model_comparison(train, probs["m1"]["train"], probs["m2"]["train"], args.out)
    plot_train_test(train, test, probs["m1"]["train"], probs["m1"]["test"],
                    "Model 1: Unweighted KNN", "model1_unweighted", args.out)
    plot_train_test(train, test, probs["m2"]["train"], probs["m2"]["test"],
                    "Model 2: Balanced KNN", "model2_balanced", args.out)
    print(f"\nSaved tables and figures to {args.out}/")


if __name__ == "__main__":
    main()

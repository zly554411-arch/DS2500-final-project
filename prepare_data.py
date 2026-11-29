"""
Shared data preparation for all models (logistic regression, trees, KNN).

Team setup:
    - dependent variable: is_cancel
    - 80/20 train-test split, then the training part split 80/20 into
      train / validation
    - random_state=42, stratified by is_cancel in both splits

Usage from a model script:
    from prepare_data import load_splits
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits("kkbox_transactions.csv")
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TOP_PAYMENT_METHODS = 15

CATEGORICAL = ["payment_method_group"]
NUMERIC = ["plan_list_price"]
BINARY = ["has_discount", "is_free"]
FEATURES = CATEGORICAL + NUMERIC + BINARY


def load_data(path, auto_renew_only=True):
    df = pd.read_csv(path, encoding="utf-8-sig")
    # only auto-renew subscriptions can be cancelled in this data
    if auto_renew_only:
        df = df[df["is_auto_renew"] == 1].copy()

    top = df["payment_method_id"].value_counts().head(TOP_PAYMENT_METHODS).index
    df["payment_method_group"] = np.where(df["payment_method_id"].isin(top),
                                          df["payment_method_id"].astype(str), "other")
    df["has_discount"] = ((df["actual_amount_paid"] < df["plan_list_price"])
                          & (df["actual_amount_paid"] > 0)).astype(int)
    df["is_free"] = (df["actual_amount_paid"] == 0).astype(int)
    return df


def load_splits(path, auto_renew_only=True):
    df = load_data(path, auto_renew_only)
    X, y = df[FEATURES], df["is_cancel"]
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.2, stratify=y_trainval, random_state=RANDOM_STATE)
    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    import sys
    splits = load_splits(sys.argv[1])
    for name, y in zip(["train", "validation", "test"], splits[3:]):
        print(f"{name:<10} n={len(y):>8,}  cancel rate={100 * y.mean():.2f}%")

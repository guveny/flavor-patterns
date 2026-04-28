"""Cuisine classification (RQ3).

Three models share the same train/test split and feature matrix
so their F1 scores are directly comparable:

* Decision Tree (course baseline, Ch. 12).
* Random Forest (course baseline, Ch. 12).
* XGBoost (external technique, Chen and Guestrin KDD 2016).

Feature matrix = binary ingredient presence/absence over the top-k
most frequent ingredients.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def build_feature_matrix(
    baskets: Iterable[list[str]],
    vocabulary: list[str],
) -> np.ndarray:
    """Binary 0/1 matrix: rows = recipes, cols = ingredients in ``vocabulary``."""
    vocab_index = {ing: i for i, ing in enumerate(vocabulary)}
    n_cols = len(vocabulary)
    rows = []
    for basket in baskets:
        row = np.zeros(n_cols, dtype=np.int8)
        for ing in basket:
            idx = vocab_index.get(ing)
            if idx is not None:
                row[idx] = 1
        rows.append(row)
    return np.vstack(rows)


def train_test_split_stratified(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Stratified train/test split, preserves class proportions."""
    from sklearn.model_selection import train_test_split
    return train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def fit_decision_tree(X_train, y_train, max_depth: int = 10, random_state: int = 42):
    from sklearn.tree import DecisionTreeClassifier
    model = DecisionTreeClassifier(
        max_depth=max_depth, random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def fit_random_forest(
    X_train, y_train,
    n_estimators: int = 100,
    max_depth: int = 15,
    random_state: int = 42,
):
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def fit_xgboost(
    X_train, y_train,
    n_estimators: int = 100,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    random_state: int = 42,
):
    """XGBoost multiclass classifier, the external technique for RQ3.

    Hyperparameters are conservative defaults. Full CV tuning was
    out of scope; the goal here was validating that gradient boosting
    beats the course baselines on the same splits.
    """
    from xgboost import XGBClassifier
    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        eval_metric="mlogloss",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate(
    model,
    X_test,
    y_test,
    class_labels: list[str] | None = None,
) -> dict:
    """Return a dict of headline metrics + the per-class classification report."""
    from sklearn.metrics import (
        accuracy_score, classification_report, f1_score,
    )
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_f1": f1_score(y_test, y_pred, average="macro"),
        "weighted_f1": f1_score(y_test, y_pred, average="weighted"),
    }
    report_args = {"y_true": y_test, "y_pred": y_pred, "output_dict": True}
    if class_labels is not None:
        report_args["target_names"] = class_labels
    metrics["report"] = classification_report(**report_args)
    return metrics


def feature_importance(model, vocabulary: list[str], top_n: int = 20) -> pd.DataFrame:
    """Top-n most discriminative ingredients according to the model."""
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        raise ValueError(f"{type(model).__name__} has no feature_importances_")
    return (
        pd.DataFrame({"ingredient": vocabulary, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

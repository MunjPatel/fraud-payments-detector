"""
Feature importance / explanation utilities.

Supports:
  - SHAP TreeExplainer for LightGBM
  - Permutation importance (model-agnostic, sklearn interface)

Both return a DataFrame sorted by importance descending.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    import shap  # optional — gracefully degrades to permutation only
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False

from sklearn.inspection import permutation_importance

from .features import FEATURE_COLS, get_X, get_y


def shap_importance(model, df: pd.DataFrame, max_rows: int = 5000) -> pd.DataFrame:
    """
    Compute mean |SHAP| per feature using TreeExplainer (LightGBM).
    Falls back to permutation importance if shap is not installed or model is LR.
    """
    if not _SHAP_AVAILABLE:
        return permutation_importance_df(model, df)

    # Only LightGBM supports TreeExplainer efficiently
    if model.kind != "lgbm":
        return permutation_importance_df(model, df)

    X = get_X(df)
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=0)

    explainer   = shap.TreeExplainer(model.clf)
    shap_values = explainer.shap_values(X)

    # For binary classification lgbm gives a list; take class-1 matrix
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    imp = pd.DataFrame({
        "feature":    FEATURE_COLS,
        "mean_abs_shap": np.abs(sv).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return imp


def permutation_importance_df(
    model,
    df: pd.DataFrame,
    n_repeats: int = 10,
    max_rows: int = 5000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Model-agnostic permutation importance (sklearn)."""
    sub = df if len(df) <= max_rows else df.sample(max_rows, random_state=random_state)
    y   = get_y(sub).values

    if model.kind == "lr":
        X = model.pipeline.transform(sub)
    else:
        X = get_X(sub)   # keep as DataFrame so lgbm uses feature names

    # Wrap predict_proba into sklearn-compatible scorer
    class _Wrapper:
        def __init__(self, m):
            self.m = m
        def fit(self, X, y):               # required by sklearn interface
            return self
        def predict(self, X):
            return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
        def predict_proba(self, X):
            return self.m.clf.predict_proba(X)

    result = permutation_importance(
        _Wrapper(model), X, y,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="average_precision",
        n_jobs=1,
    )
    imp = pd.DataFrame({
        "feature":     FEATURE_COLS,
        "importance":  result.importances_mean,
        "std":         result.importances_std,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return imp

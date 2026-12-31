"""Split metadata shared by the audit and training paths."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupKFold


def ids(df: pd.DataFrame, column: str) -> pd.Series:
    """Treat identifiers as strings and reject unknown group membership."""
    if column not in df.columns:
        raise ValueError(f"column '{column}' not found in data")
    values = df[column].astype("string").str.strip()
    if values.isna().any() or values.eq("").any():
        raise ValueError(f"column '{column}' has missing or blank IDs")
    return values


def folds(groups: pd.Series, y: pd.Series, cv: int, *, classification: bool):
    """Materialize once so each candidate uses the same group-disjoint folds."""
    count = groups.nunique()
    if not 2 <= cv <= count:
        raise ValueError(f"cv must be between 2 and the number of available groups ({count})")

    n_classes = y.nunique() if classification else 0
    if classification and n_classes < 2:
        raise ValueError("grouped classification needs at least two classes")
    splits = list(GroupKFold(n_splits=cv).split(y, groups=groups))
    for train, valid in splits:
        if classification and y.iloc[train].nunique() < n_classes:
            raise ValueError("a grouped CV training fold lacks a class")
        if not classification and len(valid) < 2:
            raise ValueError("grouped regression needs at least two validation rows per fold for R²")
    return splits

"""
Pre-flight data audit. Run *before* training to catch the problems that quietly
ruin tabular models — most importantly **target leakage**, where a feature
encodes the answer and inflates offline scores that collapse in production.

The headline check fits a tiny single-feature model per column: if one feature
alone predicts the target almost perfectly, it is flagged as a leakage suspect.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from . import groups
from .core import CLASSIFICATION, detect_task

LEAK_THRESHOLD = 0.985   # single-feature CV score above this => leakage suspect
MAX_LEAK_FEATURES = 120  # skip the per-feature scan beyond this width


@dataclass
class Finding:
    severity: str   # "leak" | "warn" | "info"
    column: str
    message: str


@dataclass
class AuditResult:
    task: str
    target: str
    n_rows: int
    n_features: int
    findings: list[Finding] = field(default_factory=list)

    @property
    def leaks(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "leak"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warn"]


def _encode_single(col: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(col):
        return col.fillna(col.median()).to_numpy().reshape(-1, 1)
    codes = col.astype("category").cat.codes  # -1 for NaN
    return codes.to_numpy().reshape(-1, 1)


def _single_feature_score(x: np.ndarray, y: pd.Series, task: str, cv=3) -> float | None:
    """Cross-validated score of a shallow tree using only this one feature."""
    try:
        if task == CLASSIFICATION:
            model = DecisionTreeClassifier(max_depth=4, random_state=0)
            scoring = "roc_auc" if y.nunique() == 2 else "accuracy"
        else:
            model = DecisionTreeRegressor(max_depth=4, random_state=0)
            scoring = "r2"
        scores = cross_val_score(model, x, y, cv=cv, scoring=scoring)
        return float(scores.mean())
    except Exception:
        return None


def _overlap(ids: pd.Series, partitions: pd.Series) -> Finding:
    if partitions.nunique() < 2:
        raise ValueError("group overlap needs at least two distinct splits")
    counts = partitions.groupby(ids).nunique()
    shared = counts.index[counts > 1]
    rows = ids.isin(shared).sum()
    return Finding(
        "leak" if len(shared) else "info", ids.name,
        f"group overlap across '{partitions.name}': {len(shared)} of {len(counts)} groups "
        f"span multiple splits ({rows} of {len(ids)} rows)")


def audit(
    df: pd.DataFrame, target: str, *, group: str | None = None, split: str | None = None
) -> AuditResult:
    """Optionally check group membership across named partitions of the input."""
    if target not in df.columns:
        raise ValueError(f"target column '{target}' not found in data")

    if (group is None) != (split is None):
        raise ValueError("provide both --group and --split to check group overlap")

    labeled = df[target].notna()
    y = df.loc[labeled, target]
    task = detect_task(y)
    features = [c for c in df.columns if c not in (target, group, split)]
    res = AuditResult(task=task, target=target, n_rows=len(y), n_features=len(features))
    if group is not None and split is not None:
        if len({group, split, target}) != 3:
            raise ValueError("group, split and target must be different columns")
        # Even an unlabeled holdout row can belong to a training family.
        ids = groups.ids(df, group)
        res.findings.append(_overlap(ids, groups.ids(df, split)))

    df = df.loc[labeled]

    # --- class balance ---
    if task == CLASSIFICATION:
        counts = y.value_counts(normalize=True)
        minority = counts.min()
        if minority < 0.10:
            res.findings.append(Finding(
                "warn", target,
                f"class imbalance: smallest class is {minority:.1%} of rows"))

    for col in features:
        s = df[col]
        nunique = s.nunique(dropna=True)
        missing = s.isna().mean()

        # constant / id-like / high-missing / high-cardinality
        if nunique <= 1:
            res.findings.append(Finding("warn", col, "constant column (no signal)"))
            continue
        if nunique == len(df):
            res.findings.append(Finding(
                "warn", col, "unique per row — looks like an ID; drop before training"))
        if missing > 0.20:
            res.findings.append(Finding("warn", col, f"{missing:.0%} missing values"))
        if (not pd.api.types.is_numeric_dtype(s)) and nunique > 50:
            res.findings.append(Finding(
                "info", col, f"high-cardinality categorical ({nunique} levels)"))

    # --- leakage scan (the headline) ---
    if len(features) > MAX_LEAK_FEATURES:
        res.findings.append(Finding(
            "info", "*", f"{len(features)} features — leakage scan skipped (too wide)"))
        return res

    cv = 3
    if group is not None and features:
        try:
            cv = groups.folds(ids[labeled], y, 3, classification=task == CLASSIFICATION)
            if task == CLASSIFICATION and y.nunique() == 2:
                if any(y.iloc[valid].nunique() < 2 for _, valid in cv):
                    raise ValueError("a grouped validation fold lacks a class for AUC")
        except ValueError as error:
            res.findings.append(Finding("warn", "*", f"feature leakage scan skipped: {error}"))
            return res

    for col in features:
        if df[col].nunique(dropna=True) <= 1:
            continue
        score = _single_feature_score(_encode_single(df[col]), y, task, cv)
        if score is not None and score >= LEAK_THRESHOLD:
            metric = ("AUC" if (task == CLASSIFICATION and y.nunique() == 2)
                      else "accuracy" if task == CLASSIFICATION else "R²")
            res.findings.append(Finding(
                "leak", col,
                f"predicts '{target}' almost perfectly alone "
                f"({metric} {score:.3f}) — likely target leakage"))

    return res

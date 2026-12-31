# tabml

**From a raw CSV to an audited, trained, explained, and served model — in four commands.**

`tabml` is a small, no-config command-line tool for tabular machine learning.
It does the boring-but-easy-to-get-wrong parts correctly: it **audits your data
for target leakage** before you trust a single score, builds a clean
preprocessing pipeline, compares several models with cross-validation, explains
what drove the result, and can **serve the model as a REST API**.

```bash
tabml audit data.csv --target churn     # catch leakage & data issues first
tabml train data.csv --target churn     # compare models, explain, save
tabml serve model.joblib                # instant FastAPI prediction endpoint
tabml predict new.csv -m model.joblib   # batch-score new rows
```

## Why it exists

Most "quick ML" skips the two things that actually bite you:

1. **Target leakage** — a feature that secretly encodes the answer. Your offline
   score looks amazing and then collapses in production. `tabml audit` fits a
   tiny single-feature model per column and flags any feature that predicts the
   target almost perfectly *on its own*:

   ```
   $ tabml audit transactions.csv --target fraud
   ⛔ LEAKAGE SUSPECTS — investigate before trusting any score:
        settlement_status: predicts 'fraud' almost perfectly alone (AUC 0.998) — likely target leakage
   ⚠ WARN  customer_id: unique per row — looks like an ID; drop before training
   ```
   (`audit` exits non-zero when it finds leakage, so it drops straight into CI.)

2. **Serving** — a trained model is useless in a notebook. `tabml serve` turns a
   saved artifact into a live FastAPI service with `/predict`, `/schema`, and
   `/health` — no glue code.

Everything in between (impute → encode → compare → cross-validate → evaluate →
explain → persist) is done for you, reproducibly.

## Install

```bash
pip install -e .                # core (audit, train, predict)
pip install -e ".[serve]"       # + FastAPI serving
```

Python 3.9+. Core deps: pandas, numpy, scikit-learn, joblib.

## Commands

### `audit` — pre-flight data check
```bash
tabml audit data.csv --target y
```
Flags **target leakage**, ID-like and constant columns, high missingness,
class imbalance, and high-cardinality categoricals.

#### Check an existing split for group overlap

Variants of one clause template can appear in both training and evaluation.
Give each family a stable ID and each row a partition name. Try the small
synthetic [ALRM-inspired example](tests/fixtures/clause_families.csv).

```bash
tabml audit tests/fixtures/clause_families.csv --target risk --group family --split partition
```

This deliberately exits **2** and reports `2 of 6 groups span multiple splits
(4 of 12 rows)`. A family shared by any two or more partitions counts once.
Repeats within one partition are fine. The check uses every row, including
unlabeled rows. It compares trimmed, case-sensitive IDs and cannot infer
families from similar text. Missing IDs or fewer than two partitions give
exit **1**. An audit with no leakage findings exits **0**.

The feature scan excludes both metadata columns and uses grouped folds on
labeled rows across the CSV. It warns if it cannot form suitable folds.
To keep final test labels private, omit those labels when auditing.

### `train` — compare, explain, save
```bash
tabml train data.csv --target y --card model_card.md
```
Auto-detects classification vs regression, compares three baselines by
cross-validated `f1_weighted` / `r2`, evaluates the winner on a held-out split,
prints **top feature importances**, and (optionally) writes a markdown
**model card**.

To create a fresh split, start with a CSV containing the group IDs, features
and target. Remove any old partition column first.

```bash
tabml train clauses.csv --target risk --group family --cv 3 --test-size 0.2
```

`GroupShuffleSplit` holds out 20% of **groups** (rounded up). `GroupKFold`
then compares models on the remaining groups. Each group stays intact, and
the model never uses the group ID as a feature. Class proportions can vary.
Leave at least `--cv` training groups and enough examples of every class in
each training fold. Invalid grouped splits fail without reverting to row
splitting. Omit `--group` for the original row-based behavior.

### `serve` — REST API + web dashboard from a model
```bash
tabml serve model.joblib --port 8000
```
- **`GET /`** — a built-in web UI: the model card (metrics + top features) and a
  live prediction form, no frontend build required.
- **`POST /predict`** — `{"records": [{...}]}` → `{"predictions": [...]}`
- **`GET /schema`**, **`GET /health`**, **`GET /docs`** (OpenAPI)

### `predict` — batch scoring
```bash
tabml predict new.csv --model model.joblib --out scored.csv
```

## Under the hood

- **Leakage scan** — per feature, a depth-limited tree is cross-validated using
  *only that feature*; a near-perfect score (≥ 0.985 AUC/accuracy/R²) is flagged.
- **Preprocessing** (`ColumnTransformer`) — median-impute + standardize numeric;
  most-frequent-impute + one-hot encode categoricals (`handle_unknown="ignore"`).
- **Model comparison** — logistic/linear, random forest, gradient boosting,
  ranked by CV; the winner is refit and scored on a held-out test split.
- **Explainability** — tree importances or linear coefficients mapped back onto
  the expanded feature names.
- **Persistence** — the full fitted pipeline + metadata in one portable
  `joblib` file; `serve`/`predict` need nothing else.

## Library API

```python
from tabml import core, audit

issues = audit.audit(df, target="label")     # -> AuditResult (leaks, warnings)
result = core.train(df, target="label")        # -> TrainResult (metrics, importances)
core.save(result, "model.joblib")
preds = core.predict("model.joblib", new_df)

# Check an existing partition, or make fresh grouped splits.
review = audit.audit(clauses, target="risk", group="family", split="partition")
grouped = core.train(clauses.drop(columns="partition"), target="risk", group="family", cv=3)
```

## Develop

```bash
pip install -e ".[dev]"
pytest -q
```

## License

[MIT](LICENSE)

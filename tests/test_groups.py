"""Regression cases for repeated clause families in the same dataset."""

from pathlib import Path

import pandas as pd
import pytest

from tabml import audit, cli, core, report

FIXTURE = Path(__file__).parent / "fixtures" / "clause_families.csv"


def test_audit_reports_shared_families_once_and_fails_ci(capsys):
    args = ["audit", str(FIXTURE), "-t", "risk", "--group", "family", "--split", "partition"]
    assert cli.main(args) == 2
    output = capsys.readouterr().out
    assert "2 of 6 groups span multiple splits (4 of 12 rows)" in output
    assert "features: 1" in output


def test_disjoint_splits_pass_even_when_groups_repeat(tmp_path, capsys):
    df = pd.read_csv(FIXTURE)
    df["partition"] = df.groupby("family")["partition"].transform("first")
    path = tmp_path / "clean.csv"
    df.to_csv(path, index=False)
    assert cli.main(["audit", str(path), "-t", "risk", "--group", "family", "--split", "partition"]) == 0
    assert "0 of 6 groups" in capsys.readouterr().out


def test_overlap_includes_unlabeled_rows_and_preserves_leading_zeros(tmp_path, capsys):
    data = tmp_path / "ids.csv"
    data.write_text("id,part,y\n01,train,0\n1,test,1\n2,train,1\n 2 ,test,\n")
    assert cli.main(["audit", str(data), "-t", "y", "--group", "id", "--split", "part"]) == 2
    assert "1 of 3 groups span multiple splits (2 of 4 rows)" in capsys.readouterr().out


@pytest.mark.parametrize("options", [
    ["--group", "family"], ["--split", "partition"],
    ["--group", "family", "--split", "family"],
    ["--group", "risk", "--split", "partition"],
    ["--group", "unknown", "--split", "partition"],
])
def test_bad_column_options_fail_clearly(options, capsys):
    assert cli.main(["audit", str(FIXTURE), "-t", "risk", *options]) == 1
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize("column,value", [("family", "  "), ("partition", None), ("partition", "test")])
def test_incomplete_or_single_split_is_not_a_pass(column, value):
    df = pd.read_csv(FIXTURE)
    df[column] = value
    with pytest.raises(ValueError):
        audit.audit(df, "risk", group="family", split="partition")


def test_grouped_training_keeps_holdout_and_cv_disjoint(monkeypatch, tmp_path):
    df = pd.read_csv(FIXTURE).drop(columns="partition")
    df.index = range(100, 100 + len(df))  # CV indices are positional
    original = core.cross_val_score
    seen = []

    def check_splits(pipe, X, y, *, cv, scoring):
        family = df.loc[X.index, "family"]
        assert set(family).isdisjoint(df.loc[~df.index.isin(X.index), "family"])
        assert family.nunique() == 4
        assert len(cv) == 3
        for train, valid in cv:
            assert set(family.iloc[train]).isdisjoint(family.iloc[valid])
        seen.append(cv)
        return original(pipe, X, y, cv=cv, scoring=scoring)

    monkeypatch.setattr(core, "cross_val_score", check_splits)
    result = core.train(df, target="risk", group="family", cv=3)
    assert len(seen) == 3
    assert result.feature_names == ["notice_days"]
    assert "grouped by: family" in report.format_report(result)
    assert "grouped by:** `family`" in report.model_card(result)
    model = tmp_path / "model.joblib"
    core.save(result, model)
    assert core.load(model)["group"] == "family"
    assert len(core.predict(model, df[["notice_days"]])) == len(df)


def test_too_few_training_groups_never_falls_back_to_row_cv(tmp_path, capsys):
    model = tmp_path / "model.joblib"
    assert cli.main(["train", str(FIXTURE), "-t", "risk", "--group", "family", "-o", str(model)]) == 1
    assert "available groups (4)" in capsys.readouterr().err
    assert not model.exists()


def test_grouped_regression_cli(tmp_path):
    df = pd.read_csv(FIXTURE).drop(columns="partition")
    df["risk"] = [n / 10 for n in range(len(df))]
    data, model = tmp_path / "train.csv", tmp_path / "reg.joblib"
    df.to_csv(data, index=False)
    assert cli.main(["train", str(data), "-t", "risk", "--group", "family", "--cv", "3", "-o", str(model)]) == 0
    payload = core.load(model)
    assert payload["task"] == core.REGRESSION
    assert payload["feature_names"] == ["notice_days"]


def test_group_finding_survives_impossible_feature_scan():
    df = pd.read_csv(FIXTURE).head(4)
    result = audit.audit(df, "risk", group="family", split="partition")
    assert "1 of 2 groups" in result.leaks[0].message
    assert any("scan skipped" in f.message for f in result.warnings)


def test_grouped_scan_still_flags_target_copy():
    df = pd.read_csv(FIXTURE)
    df["copy"] = df["risk"]
    result = audit.audit(df, "risk", group="family", split="partition")
    assert {f.column for f in result.leaks} == {"family", "copy"}

"""Tests for the post-hoc analyses of the saved test scores."""

import dataclasses
import datetime as dt
import json

import duckdb
import joblib
import numpy as np
import pytest
from test_audit_evaluate import _setup

from piracylens.audit.evaluate import run as evaluate
from piracylens.audit.models import rank_rows, row_metrics
from piracylens.audit.posthoc import OUT, group_names_by_code, lift_summary, run
from piracylens.audit.preregistration import load_preregistration


@pytest.fixture
def design():
    p = load_preregistration()
    return dataclasses.replace(
        p,
        train_requests=40,
        ngram_min_df=1,
        bootstrap_resamples=20,
        stability_train_start=dt.date(2023, 3, 5),
        excluded_groups=("channel",),
        per_group_min_test_rows=5,
        posthoc=dataclasses.replace(p.posthoc, without_group="studio"),
    )


def _evaluated(tmp_path, design):
    features, sample, out, sreq, sdom, table, *_ = _setup(tmp_path, design)
    evaluate(design, features, sample, out, sreq, sdom, chunk_rows=37, workers=1)
    return features, out, table


def test_run_repeats_the_headline_without_the_group_and_against_group_rates(tmp_path, design):
    features, out, table = _evaluated(tmp_path, design)
    r = run(design, features, out, workers=1)
    assert json.loads((out / OUT).read_text())["status"].startswith("post-hoc")
    test_rows = [i for i, s in enumerate(table["split"]) if s == "test"]
    keep = [i for i in test_rows if table["owner_group"][i] != "studio"]
    all_, without = r["subsets"]
    assert (all_["rows"], without["rows"]) == (len(test_rows), len(keep))
    assert without["subset"] == "without_studio"
    pos = [i for i in test_rows if table["label_primary"][i]]
    gone = [i for i in pos if table["owner_group"][i] == "studio"]
    assert r["without_group_share_of_test_positives"] == pytest.approx(len(gone) / len(pos))
    # The model's PR-AUC on all rows equals the single test run's figure.
    report = json.loads((out / "evaluation_test.json").read_text())
    assert all_["pr_auc"]["model"]["value"] == pytest.approx(
        report["final"][0]["pr_auc"]["model"]["value"]
    )
    # The group-rate score is each group's training label rate.
    train = [i for i, s in enumerate(table["split"]) if s == "train"]
    rate = {
        g: np.mean([table["label_primary"][i] for i in train if table["owner_group"][i] == g])
        for g in ("studio", "channel", "label")
    }
    saved = np.load(out / "evaluation_test_scores.npz")
    names, _ = group_names_by_code(duckdb.connect(), features)
    gr = np.array([rate[names[c]] for c in saved["gid"]])
    y = saved["label_primary"].astype(float)
    r_all = rank_rows(gr, y, gr, saved["did"])
    want = row_metrics(r_all, np.ones(len(r_all.y)), design.precision_target)[0]
    assert all_["pr_auc"]["group_rate"]["value"] == pytest.approx(want)
    d = all_["pr_auc"]["difference_vs_group_rate"]["value"]
    assert d == pytest.approx(all_["pr_auc"]["model"]["value"] - want)
    m = joblib.load(out / "xgboost.joblib")
    keep_mask = np.array([names[c] != "studio" for c in saved["gid"]])
    flagged = (saved["chosen"] >= m["threshold"]) & keep_mask
    a = without["at_validation_threshold"]
    assert a["flagged_rows"]["value"] == float(flagged.sum())
    assert a["no_action_urls"]["value"] == float(saved["no_action_urls"][keep_mask].sum())


def test_run_stops_on_mismatched_codes_or_unknown_group(tmp_path, design):
    features, out, _ = _evaluated(tmp_path, design)
    with pytest.raises(SystemExit, match="is not an owner group"):
        run(
            dataclasses.replace(
                design, posthoc=dataclasses.replace(design.posthoc, without_group="nope")
            ),
            features,
            out,
        )
    saved = dict(np.load(out / "evaluation_test_scores.npz"))
    saved["gid"] = np.zeros_like(saved["gid"])
    np.savez(out / "evaluation_test_scores.npz", **saved)
    with pytest.raises(SystemExit, match="do not match"):
        run(design, features, out)
    assert not (out / OUT).exists()


def test_run_needs_the_single_test_run(tmp_path, design):
    with pytest.raises(SystemExit, match="are needed first"):
        run(design, tmp_path / "f.parquet", tmp_path)


def test_dry_run_reads_no_test_label(tmp_path, design, capsys):
    features, out, _ = _evaluated(tmp_path, design)
    assert run(design, features, out, dry_run=True) is None
    assert "no test label read" in capsys.readouterr().out
    assert not (out / OUT).exists()


def test_lift_summary_weights_by_rows():
    per_group = {
        "a": {"test": {"rows": 100, "label_rate": 0.5, "pr_auc": 0.5}},
        "b": {"test": {"rows": 300, "label_rate": 0.1, "pr_auc": 0.4}},
        "c": {"test": {"rows": 50, "label_rate": None, "pr_auc": None}},
        "d": {"test": {"rows": 100, "label_rate": 0.2, "pr_auc": 0.3}},
    }
    s = lift_summary(per_group)
    assert [g["group"] for g in s["groups"]] == ["b", "a", "d"]
    assert s["row_weighted_mean_lift"] == pytest.approx((1.0 * 100 + 4.0 * 300 + 1.5 * 100) / 500)
    assert s["row_weighted_median_lift"] == pytest.approx(4.0)
    assert s["share_of_rows_with_lift_below_2"] == pytest.approx(0.4)


def test_run_stops_when_the_training_rate_differs_from_the_stored_base_rate(tmp_path, design):
    features, out, _ = _evaluated(tmp_path, design)
    m = joblib.load(out / "xgboost.joblib")
    m["base_rate"] += 0.01
    joblib.dump(m, out / "xgboost.joblib")
    with pytest.raises(SystemExit, match="stored base rate"):
        run(design, features, out)

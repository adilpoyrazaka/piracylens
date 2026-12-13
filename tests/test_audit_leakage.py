"""Tests for the leakage audit's gain importance."""

import json

import joblib
import numpy as np
import pytest
import xgboost as xgb

from piracylens.audit.leakage import (
    NGRAM_INPUT,
    ablation_sets,
    column_gain,
    column_inputs,
    flagged_inputs,
    gain_by_input,
    importance,
    input_columns,
    inspected_inputs,
    separation,
    tree_settings,
)
from piracylens.audit.models import AuditEncoder
from piracylens.audit.preregistration import load_preregistration


def _cols(n=400, seed=3):
    rng = np.random.default_rng(seed)
    pick = lambda vals: rng.choice(np.array(vals, dtype=object), n)
    return {
        "domain": pick(["a.com", "bb.net", "ccc.org", "dd-1.ru", "e.io"]),
        "tld": pick(["com", "net", "org"]),
        "owner_group": pick(["x", "y", "z"]),
        "reporter_group": pick(["r", "s"]),
        "reporter_brand": pick(["r", "s", "t"]),
        "market": pick(["us", "ru"]),
        "content_type": pick(["film", "tv"]),
        "region": pick(["us", "ru"]),
        "domains_in_request": rng.integers(1, 50, n).astype(float),
        "urls_in_request": rng.integers(1, 500, n).astype(float),
        "urls_for_domain": rng.integers(1, 20, n).astype(float),
        "domain_past_requests": rng.integers(0, 9, n).astype(float),
        "domain_age_days": rng.uniform(0, 900, n),
        "domain_length": rng.integers(4, 20, n).astype(float),
        "domain_labels": rng.integers(2, 4, n).astype(float),
        "domain_digit_share": rng.uniform(0, 0.3, n),
        "domain_hyphens": rng.integers(0, 2, n).astype(float),
        "domain_past_rate": rng.uniform(0, 1, n),
        "domain_punycode": np.zeros(n, dtype=bool),
        "self_filed": rng.random(n) < 0.5,
        "has_domain_history": np.ones(n, dtype=bool),
        "has_domain_age": np.ones(n, dtype=bool),
    }


def _fit(n_trees=5, seed=3):
    cols = _cols(seed=seed)
    enc = AuditEncoder(3, 5, 1, True, top_k=2, base_rate=0.2).fit(cols)
    x = enc.transform(cols)
    y = cols["self_filed"].astype(float)  # one flag input decides the label
    kw = {"tree_method": "hist", "max_depth": 3, "learning_rate": 0.3, "random_state": 1}
    kw["n_jobs"] = 1
    model = xgb.XGBClassifier(n_estimators=n_trees, **kw).fit(x, y)
    return enc, model, x, y, kw


def test_every_encoded_column_gets_its_input():
    enc, *_ = _fit()
    cols = column_inputs(enc)
    assert len(cols) == enc.n_columns
    n = len(enc.ngrams.vocabulary_)
    assert {c[0] for c in cols[:n]} == {NGRAM_INPUT}
    assert cols[n][0] == "tld"
    assert cols[-4:] == [
        (c, c) for c in ("domain_punycode", "self_filed", "has_domain_history", "has_domain_age")
    ]
    gram, j = next(iter(enc.ngrams.vocabulary_.items()))
    assert cols[j] == (NGRAM_INPUT, gram)


def test_deciding_input_carries_the_gain():
    enc, model, *_ = _fit()
    cols = column_inputs(enc)
    rows = gain_by_input(cols, column_gain(model, 5, len(cols)))
    assert rows[0]["input"] == "self_filed" and rows[0]["share"] > 0.99
    assert rows[-1]["cumulative_share"] == pytest.approx(1.0)


def test_gain_reads_only_the_first_trees():
    enc, model5, x, y, kw = _fit(n_trees=5)
    model2 = xgb.XGBClassifier(n_estimators=2, **kw).fit(x, y)
    n = enc.n_columns
    assert column_gain(model5, 2, n) == pytest.approx(column_gain(model2, 2, n))
    assert column_gain(model5, 2, n) != pytest.approx(column_gain(model5, 5, n))
    with pytest.raises(RuntimeError, match="6 trees requested"):
        column_gain(model5, 6, n)
    with pytest.raises(RuntimeError, match="the encoder 7"):
        column_gain(model5, 2, 7)


def test_inspection_stops_at_the_share_and_adds_counter_inputs():
    audit = load_preregistration().leakage_audit
    rows = [
        {"input": "a", "cumulative_share": 0.6},
        {"input": "b", "cumulative_share": 0.9},
        {"input": "urls_for_domain", "cumulative_share": 0.95},
        {"input": "c", "cumulative_share": 1.0},
    ]
    assert inspected_inputs(rows, audit) == ["a", "b", "urls_in_request", "urls_for_domain"]


def test_importance_writes_the_report_and_checks_the_tree_count(tmp_path, capsys):
    enc, model, *_ = _fit(n_trees=5)
    joblib.dump({"encoder": enc, "model": model, "n_trees": 3}, tmp_path / "xgboost.joblib")
    winner = {"max_depth": 3, "class_weight": None, "n_trees": 3}
    (tmp_path / "xgboost.json").write_text(json.dumps({"winner": winner}))
    result = importance(tmp_path)
    saved = json.loads((tmp_path / "xgboost_importance.json").read_text())
    assert saved["trees_read"] == 3 and saved["inspected"][0] == "self_filed"
    assert {"urls_in_request", "urls_for_domain"} <= set(saved["inspected"])
    assert result["inputs"][0]["input"] == "self_filed"
    assert "trees read 3 of 5" in capsys.readouterr().out
    (tmp_path / "xgboost.json").write_text(json.dumps({"winner": {**winner, "n_trees": 4}}))
    with pytest.raises(SystemExit, match="names 4 trees, the model 3"):
        importance(tmp_path)


def test_gain_of_an_input_sums_over_its_columns():
    cols = [
        (NGRAM_INPUT, "abc"),
        (NGRAM_INPUT, "bcd"),
        ("tld", "com"),
        ("self_filed", "self_filed"),
    ]
    rows = gain_by_input(cols, {0: 3.0, 1: 2.0, 2: 4.0, 3: 1.0})
    assert [(r["input"], r["gain"], r["columns_used"]) for r in rows] == [
        (NGRAM_INPUT, 5.0, 2),
        ("tld", 4.0, 1),
        ("self_filed", 1.0, 1),
    ]
    assert rows[0]["share"] == pytest.approx(0.5)
    assert rows[1]["cumulative_share"] == pytest.approx(0.9)


# Single-input separation and ablation ------------------------------------------------------


def _audited(tmp_path, design, *, flip_test=False):
    from test_audit_models import _lr_then_xgb, _table, _write

    tmp_path.mkdir(parents=True, exist_ok=True)
    features = _write(tmp_path / "f.parquet", _table(flip_test=flip_test))
    _lr_then_xgb(tmp_path, design, features, "out")
    importance(tmp_path / "out")
    return features, tmp_path / "out-sample.parquet", tmp_path / "out"


@pytest.fixture
def design():
    import dataclasses

    p = load_preregistration()
    return dataclasses.replace(p, train_requests=40, ngram_min_df=1, bootstrap_resamples=20)


def test_separation_scores_each_input_and_ablates(tmp_path, design):
    features, sample, out = _audited(tmp_path, design)
    r = separation(design, features, sample, out, chunk_rows=37)
    inspected = json.loads((out / "xgboost_importance.json").read_text())["inspected"]
    assert list(r["single_input"]) == inspected
    bar = r["bar_logistic_regression_pr_auc"]
    assert r["flagged"] == [n for n in inspected if r["single_input"][n]["all"]["pr_auc"] >= bar]
    pair = "urls_in_request+urls_for_domain"
    assert list(r["ablation"]) == [*r["flagged"], pair]
    assert r["ablation"][pair]["removed"] == ["urls_in_request", "urls_for_domain"]
    n_cols = joblib.load(out / "xgboost.joblib")["encoder"].n_columns
    assert r["ablation"][pair]["columns_kept"] == n_cols - 2
    assert r["single_input_settings"] == {"max_depth": 6, "n_estimators": 100}
    for a in r["ablation"].values():
        assert a["pr_auc_change"] == pytest.approx(
            a["all"]["pr_auc"] - r["winner"]["all"]["pr_auc"]
        )
    stored = json.loads((out / "xgboost.json").read_text())["results"]
    want = next(e for e in stored if e["subset"] == "all")["pr_auc"]["model"]["value"]
    assert r["winner"]["all"]["pr_auc"] == pytest.approx(want, rel=1e-9)
    assert json.loads((out / "xgboost_leakage.json").read_text())["flagged"] == r["flagged"]


def test_separation_never_reads_test_labels(tmp_path, design):
    a = separation(design, *_audited(tmp_path / "a", design), chunk_rows=37)
    b = separation(design, *_audited(tmp_path / "b", design, flip_test=True), chunk_rows=37)
    for key in ("winner", "single_input", "flagged", "ablation"):
        assert a[key] == b[key]


def test_separation_stops_when_the_saved_model_does_not_reproduce(tmp_path, design):
    features, sample, out = _audited(tmp_path, design)
    report = json.loads((out / "xgboost.json").read_text())
    for e in report["results"]:
        if e["subset"] == "all":
            e["pr_auc"]["model"]["value"] += 0.01
    (out / "xgboost.json").write_text(json.dumps(report))
    with pytest.raises(SystemExit, match="does not reproduce its report"):
        separation(design, features, sample, out, chunk_rows=37)
    assert not (out / "xgboost_leakage.json").exists()


def test_separation_needs_the_models_sample_and_the_importance(tmp_path, design):
    features, sample, out = _audited(tmp_path, design)
    with pytest.raises(SystemExit, match="must already hold"):
        separation(design, features, tmp_path / "other-sample.parquet", out)
    assert not (tmp_path / "other-sample.parquet").exists()
    (out / "xgboost_importance.json").unlink()
    with pytest.raises(SystemExit, match="run the importance step first"):
        separation(design, features, sample, out)


def test_separation_dry_run_reads_no_label(tmp_path, design, capsys):
    from test_audit_models import _table, _write

    _, sample, out = _audited(tmp_path, design)
    blind = _write(tmp_path / "blind.parquet", _table(labels=False))
    assert separation(design, blind, sample, out, dry_run=True, chunk_rows=37) is None
    assert "no label read" in capsys.readouterr().out
    assert not (out / "xgboost_leakage.json").exists()


def test_flags_ablation_sets_and_settings():
    assert flagged_inputs({"a": 0.5, "b": 0.6, "c": 0.7}, 0.6) == ["b", "c"]
    assert ablation_sets(["b"], ("u1", "u2")) == {"b": ["b"], "u1+u2": ["u1", "u2"]}
    cols = [(NGRAM_INPUT, "ab"), ("tld", "com"), ("tld", "net"), ("self_filed", "self_filed")]
    assert input_columns(cols, ["tld"]).tolist() == [1, 2]
    assert input_columns(cols, ["tld", "self_filed"]).tolist() == [1, 2, 3]
    with pytest.raises(RuntimeError, match=r"without encoded columns: \['market'\]"):
        input_columns(cols, ["market"])
    _, model, *_ = _fit(n_trees=5)
    model.set_params(scale_pos_weight=3.0)
    s = tree_settings(model, 2, depth=6)
    assert (s["n_estimators"], s["max_depth"], s["scale_pos_weight"]) == (2, 6, 3.0)
    assert tree_settings(model, 4)["max_depth"] == 3


def test_separation_stops_when_the_class_weight_differs(tmp_path, design):
    features, sample, out = _audited(tmp_path, design)
    saved = joblib.load(out / "xgboost.joblib")
    saved["model"].set_params(scale_pos_weight=123.0)
    joblib.dump(saved, out / "xgboost.joblib")
    with pytest.raises(SystemExit, match="class weight differs"):
        separation(design, features, sample, out, chunk_rows=37)

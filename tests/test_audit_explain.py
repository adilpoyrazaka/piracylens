"""Tests for the SHAP explanation of the chosen audit trees."""

import dataclasses
import json

import joblib
import numpy as np
import pytest
from test_audit_leakage import _fit
from test_audit_models import _lr_then_xgb, _table, _write

from piracylens.audit import explain as ex_mod
from piracylens.audit.explain import draw_rows, explain_rows, input_matrix, run, shap_values
from piracylens.audit.leakage import NGRAM_INPUT, column_inputs
from piracylens.audit.models import score
from piracylens.audit.preregistration import load_preregistration


@pytest.fixture
def design():
    p = load_preregistration()
    p = dataclasses.replace(p, train_requests=40, ngram_min_df=1, bootstrap_resamples=20)
    return dataclasses.replace(
        p, explanation=dataclasses.replace(p.explanation, validation_rows=30, batch_rows=7)
    )


def _saved(tmp_path, design, *, flip_test=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    features = _write(tmp_path / "f.parquet", _table(flip_test=flip_test))
    _lr_then_xgb(tmp_path, design, features, "out")
    return features, tmp_path / "out"


def test_input_matrix_sums_the_columns_of_each_input():
    cols = [(NGRAM_INPUT, "ab"), ("tld", "com"), (NGRAM_INPUT, "bc"), ("tld", "net")]
    names, m = input_matrix(cols)
    assert names == [NGRAM_INPUT, "tld"]
    v = np.array([[1.0, 2.0, 3.0, 4.0]])
    np.testing.assert_allclose(np.asarray(m.T @ v.T).T, [[4.0, 6.0]])


def test_shap_values_add_up_to_the_score_of_the_first_trees():
    enc, model, x, *_ = _fit(n_trees=5)
    contribs = shap_values(model, x, 3)
    assert contribs.shape == (x.shape[0], x.shape[1] + 1)
    np.testing.assert_allclose(contribs.sum(axis=1), score(model, x, 3), atol=1e-4)
    assert not np.allclose(contribs.sum(axis=1), score(model, x, 5), atol=1e-4)
    names, per_input, base = explain_rows(model, x, 3, column_inputs(enc))
    assert per_input.shape == (x.shape[0], len(names)) and "self_filed" in names
    np.testing.assert_allclose(per_input.sum(axis=1) + base, score(model, x, 3), atol=1e-4)


def test_shap_values_stop_when_they_do_not_add_up(monkeypatch):
    _, model, x, *_ = _fit(n_trees=5)
    monkeypatch.setattr(ex_mod, "score", lambda m, xx, n: np.zeros(xx.shape[0]))
    with pytest.raises(RuntimeError, match="do not add up"):
        shap_values(model, x, 5)


def test_draw_rows_is_uniform_without_replacement_and_reproducible():
    a = draw_rows(1000, 100, 7)
    assert np.array_equal(a, draw_rows(1000, 100, 7)) and len(np.unique(a)) == 100
    assert np.all(np.diff(a) > 0) and a.max() < 1000
    with pytest.raises(SystemExit, match="asks for 1,001 rows"):
        draw_rows(1000, 1001, 7)


def test_run_writes_input_means_that_add_up(tmp_path, design):
    features, out = _saved(tmp_path, design)
    r = run(design, features, out)
    assert r["rows"] == 30 and r["trees_read"] == joblib.load(out / "xgboost.joblib")["n_trees"]
    enc = joblib.load(out / "xgboost.joblib")["encoder"]
    assert {i["input"] for i in r["inputs"]} == {c[0] for c in column_inputs(enc)}
    shares = [i["mean_abs"] for i in r["inputs"]]
    assert shares == sorted(shares, reverse=True)
    assert set(r["top_columns"]) == {"owner_group", "reporter_group", "reporter_brand"}
    assert len(r["top_ngrams"]) <= design.explanation.top_ngrams
    assert sum(r["rows_by_history"].values()) == 30
    # Mean signed values plus the mean base value equal the mean score of the drawn rows.
    saved = joblib.load(out / "xgboost.joblib")
    import duckdb

    from piracylens.audit.models import stage_validation

    con = duckdb.connect()
    n_val = stage_validation(con, features, labels=False)
    rows = draw_rows(n_val, 30, design.seed)
    con.execute("CREATE TEMP TABLE picked AS SELECT unnest(?::BIGINT[]) AS rn", [rows.tolist()])
    data = con.execute(
        "SELECT v.* FROM val AS v SEMI JOIN picked USING (rn) ORDER BY rn"
    ).fetchnumpy()
    margin = score(saved["model"], saved["encoder"].transform(data), saved["n_trees"]).mean()
    total = sum(i["mean_signed"] for i in r["inputs"]) + r["base_value"]
    assert total == pytest.approx(margin, abs=1e-4)
    x = saved["encoder"].transform(data)
    columns = column_inputs(saved["encoder"])
    names, per_input, _ = explain_rows(saved["model"], x, saved["n_trees"], columns)
    h = np.asarray(data["has_domain_history"], dtype=bool)
    got = {i["input"]: i for i in r["inputs"]}
    for j, name in enumerate(names):
        assert got[name]["mean_abs"] == pytest.approx(np.abs(per_input[:, j]).mean())
        assert got[name]["mean_abs_with_history"] == pytest.approx(
            np.abs(per_input[h, j]).mean() if h.any() else 0.0
        )
        assert got[name]["mean_abs_without_history"] == pytest.approx(
            np.abs(per_input[~h, j]).mean() if (~h).any() else 0.0
        )
    col_abs = np.abs(shap_values(saved["model"], x, saved["n_trees"])[:, :-1]).mean(axis=0)
    for name, key, k in (
        ("owner_group", None, design.explanation.top_columns),
        (NGRAM_INPUT, "ngrams", design.explanation.top_ngrams),
    ):
        own = [j for j, c in enumerate(columns) if c[0] == name]
        want = [columns[j][1] for j in sorted(own, key=lambda j: (-col_abs[j], j))[:k]]
        listed = r["top_ngrams"] if key else r["top_columns"][name]
        assert [c["column"] for c in listed] == want
    assert r["top_ngrams"][0]["mean_abs"] > r["top_ngrams"][-1]["mean_abs"]
    assert json.loads((out / "xgboost_shap.json").read_text())["rows"] == 30


def test_run_never_reads_test_rows(tmp_path, design):
    a = run(design, *_saved(tmp_path / "a", design))
    b = run(design, *_saved(tmp_path / "b", design, flip_test=True))
    for key in ("inputs", "top_columns", "top_ngrams", "base_value"):
        assert a[key] == b[key]


def test_dry_run_reads_no_label_and_writes_nothing(tmp_path, design, capsys):
    _, out = _saved(tmp_path, design)
    blind = _write(tmp_path / "blind.parquet", _table(labels=False))
    assert run(design, blind, out, dry_run=True) is None
    assert "nothing written" in capsys.readouterr().out
    assert not (out / "xgboost_shap.json").exists()


SAVED_AS_SCRIPT = """
import sys, joblib, __main__
import piracylens.audit.models as m
# Write the encoder the way the model command does: as a class of the running script.
m.AuditEncoder.__module__ = "__main__"
__main__.AuditEncoder = m.AuditEncoder
joblib.dump({"encoder": m.AuditEncoder(3, 5, 1, True, 1, 0.2), "model": None, "n_trees": None},
            sys.argv[1])
"""


@pytest.mark.parametrize(
    "command", [["piracylens.audit.explain"], ["piracylens.audit.leakage", "importance"]]
)
def test_commands_load_models_saved_by_the_model_script(tmp_path, command):
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c", SAVED_AS_SCRIPT, str(tmp_path / "xgboost.joblib")],
                   check=True)  # fmt: skip
    r = subprocess.run(
        [sys.executable, "-m", *command, "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert "Can't get attribute" not in r.stderr
    assert "records no chosen number of trees" in r.stderr

"""Tests for the single test evaluation of the audit model."""

import dataclasses
import datetime as dt
import json

import duckdb
import numpy as np
import pytest
from test_audit_models import _lr_then_xgb, _table, _write

from piracylens.audit.evaluate import (
    REPORT,
    _fit,
    _variant_info,
    chunks,
    run,
    stage,
    threshold_counts,
)
from piracylens.audit.leakage import column_inputs
from piracylens.audit.models import domain_draws, score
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
    )


def _scoped(tmp_path, table, seed=1):
    """Scoped requests (source flags) and domains (counters) matching the feature rows."""
    rng = np.random.default_rng(seed)
    req = sorted(set(table["request_id"]))
    flags = {r: rng.random(4) < 0.5 for r in req}
    con = duckdb.connect()
    con.register(
        "r",
        {
            "request_id": np.array(req),
            **{f"source_{c}": np.array([flags[r][k] for r in req]) for k, c in enumerate("abcd")},
        },
    )
    con.execute(f"COPY r TO '{tmp_path / 'sreq.parquet'}' (FORMAT parquet)")
    n = len(table["request_id"])
    labels = np.array(table.get("label_primary", [False] * n), dtype=bool)
    no_action = np.where(labels, rng.integers(1, 6, n), 0)
    con.register(
        "d",
        {
            "request_id": np.array(table["request_id"]),
            "domain": np.array([d.upper() for d in table["domain"]], dtype=object),
            "in_window": np.ones(n, dtype=bool),
            "urls_removed": rng.integers(1, 4, n),
            "urls_not_in_index": np.zeros(n, dtype=np.int64),
            "urls_no_action": no_action,
            "urls_pending": np.zeros(n, dtype=np.int64),
        },
    )
    con.execute(f"COPY d TO '{tmp_path / 'sdom.parquet'}' (FORMAT parquet)")
    return tmp_path / "sreq.parquet", tmp_path / "sdom.parquet", flags, no_action


def _setup(tmp_path, design, *, labels_table=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    table = _table()
    features = _write(tmp_path / "f.parquet", table)
    _lr_then_xgb(tmp_path, design, features, "out")
    sreq, sdom, flags, no_action = _scoped(tmp_path, table)
    return (
        features,
        tmp_path / "out-sample.parquet",
        tmp_path / "out",
        sreq,
        sdom,
        table,
        flags,
        no_action,
    )


def test_run_reports_test_once_with_business_metric_and_checks(tmp_path, design):
    features, sample, out, sreq, sdom, table, _, no_action = _setup(tmp_path, design)
    r = run(design, features, sample, out, sreq, sdom, chunk_rows=37, workers=1)
    saved = json.loads((out / REPORT).read_text())
    assert saved["final"] == json.loads(json.dumps(r["final"]))
    assert [e["subset"] for e in r["final"]] == [
        "all", "with_history", "without_history", "unseen_domains"
    ]  # fmt: skip
    test_rows = [i for i, s in enumerate(table["split"]) if s == "test"]
    a = r["final"][0]
    assert a["rows"] == len(test_rows) == r["test_rows"]
    at = a["at_validation_threshold"]
    assert at["no_action_urls"]["value"] == float(no_action[test_rows].sum())
    # Flagged rows recomputed from the saved model and the stored threshold.
    import joblib

    m = joblib.load(out / "xgboost.joblib")
    con = duckdb.connect()
    n = stage(con, design, features, sreq, sdom, "test", labels=True)
    data = next(chunks(con, n, n))
    s = score(m["model"], m["encoder"].transform(data), m["n_trees"])
    assert at["flagged_rows"]["value"] == float((s >= m["threshold"]).sum())
    y = data["label_primary"].astype(bool)
    flagged = s >= m["threshold"]
    if flagged.any():
        assert at["precision"]["value"] == pytest.approx((y & flagged).sum() / flagged.sum())
    assert at["no_action_urls_flagged"]["value"] == float(data["no_action_urls"][flagged].sum())
    for split in ("validation", "test"):
        c = r["checks"][split]
        for name in ("stability", "without_excluded_groups", "without_reporter_inputs"):
            g = c[name]
            if g["drop"] is not None:
                assert g["drop"] == pytest.approx(g["main"] - g["variant"])
                assert g["large"] == (g["drop"] > design.large_gap_pr_auc)
    assert r["checks"]["test"]["rows"]["outside_excluded_groups"] == sum(
        1 for i in test_rows if table["owner_group"][i] != "channel"
    )
    assert set(r["per_group"]) == {"studio", "channel", "label"}
    for gname, row in r["per_group"].items():
        assert row["test"]["rows"] == sum(1 for i in test_rows if table["owner_group"][i] == gname)
    saved_scores = np.load(out / "evaluation_test_scores.npz")
    assert len(saved_scores["chosen"]) == len(test_rows)
    assert {"logistic_regression", "label_primary", "no_action_urls", "did"} <= set(saved_scores)
    # Variant training rows and class weights, recomputed from the stored sample.
    sampled = set(
        duckdb.connect()
        .execute(f"SELECT request_id FROM read_parquet('{sample}')")
        .fetchnumpy()["request_id"]
        .tolist()
    )
    rows = [
        i
        for i, s in enumerate(table["split"])
        if s == "train" and table["request_id"][i] in sampled
    ]
    start = str(design.stability_train_start)
    want = {
        "stability": [i for i in rows if table["requested_at_utc"][i][:10] >= start],
        "without_excluded_groups": [i for i in rows if table["owner_group"][i] != "channel"],
        "without_reporter_inputs": rows,
    }
    weighted = m["model"].get_params().get("scale_pos_weight") is not None
    for name, idx in want.items():
        v = r["variants"][name]
        assert v["training_rows"] == len(idx)
        pos = sum(table["label_primary"][i] for i in idx)
        assert v["class_weight"] == (pytest.approx((len(idx) - pos) / pos) if weighted else None)
    assert 0 < len(want["stability"]) < len(rows)
    assert r["variants"]["without_reporter_inputs"]["columns"] == m["encoder"].n_columns - sum(
        1 for c in column_inputs(m["encoder"]) if c[0] in design.final_evaluation.reporter_inputs
    )


def test_run_refuses_a_second_read_of_the_test_set(tmp_path, design):
    features, sample, out, sreq, sdom, *_ = _setup(tmp_path, design)
    run(design, features, sample, out, sreq, sdom, chunk_rows=37, workers=1)
    before = (out / REPORT).read_bytes()
    with pytest.raises(SystemExit, match="the test set has been read"):
        run(design, features, sample, out, sreq, sdom, chunk_rows=37, workers=1)
    assert (out / REPORT).read_bytes() == before


def test_run_stops_when_the_saved_model_does_not_reproduce(tmp_path, design):
    features, sample, out, sreq, sdom, *_ = _setup(tmp_path, design)
    report = json.loads((out / "xgboost.json").read_text())
    for e in report["results"]:
        if e["subset"] == "all":
            e["pr_auc"]["model"]["value"] += 0.01
    (out / "xgboost.json").write_text(json.dumps(report))
    with pytest.raises(SystemExit, match="does not reproduce"):
        run(design, features, sample, out, sreq, sdom, chunk_rows=37, workers=1)
    assert not (out / REPORT).exists()


def test_dry_run_reads_no_label_and_no_counter(tmp_path, design, capsys):
    _, sample, out, sreq, *_ = _setup(tmp_path, design)
    blind = _write(tmp_path / "blind.parquet", _table(labels=False))
    missing = tmp_path / "no-counters.parquet"
    assert run(design, blind, sample, out, sreq, missing, dry_run=True, chunk_rows=37) is None
    assert "no label or outcome counter read" in capsys.readouterr().out
    assert not (out / REPORT).exists()


def test_stage_flags_source_subset_and_unseen_domains(tmp_path, design):
    table = _table()
    features = _write(tmp_path / "f.parquet", table)
    sreq, sdom, flags, _ = _scoped(tmp_path, table)
    con = duckdb.connect()
    n = stage(con, design, features, sreq, sdom, "test", labels=True)
    d = next(chunks(con, n, n))
    start = dt.datetime.combine(design.test.start, dt.time())
    seen = {"unseen": 0, "seen": 0}
    for rid, src, unseen, at, age, has_age in con.execute(
        """SELECT request_id, ev.source_only, ev.unseen, f.requested_at_utc, f.domain_age_days,
                  f.has_domain_age
           FROM ev JOIN read_parquet(?) AS f USING (request_id, domain)""",
        [str(features)],
    ).fetchall():
        a, b, c, dd = flags[rid]
        assert src == ((a or dd) and not (b or c))
        first_before = has_age and at - dt.timedelta(days=age) < start
        assert unseen == (not first_before)
        seen["unseen" if unseen else "seen"] += 1
    assert seen["unseen"] and seen["seen"]
    assert len(d["rn"]) == n
    with pytest.raises(SystemExit, match="repeated"):
        doubled = {k: v + v for k, v in table.items()}
        stage(
            con, design, _write(tmp_path / "dup.parquet", doubled), sreq, sdom, "test", labels=False
        )


def test_threshold_counts_and_draws():
    s = np.array([0.9, 0.2, 0.8, 0.7])
    y = np.array([1.0, 1.0, 0.0, 1.0])
    urls = np.array([3.0, 2.0, 0.0, 5.0])
    dom = np.array([0, 0, 1, 1])
    c = threshold_counts(s, y, urls, dom, 0.75, 2)
    np.testing.assert_array_equal(c, [[1, 1, 2, 3, 5], [1, 0, 1, 0, 5]])
    d = domain_draws(50, 7, 4)
    assert d.shape == (4, 50) and (d.sum(axis=1) == 50).all()
    np.testing.assert_array_equal(d, domain_draws(50, 7, 4))


def test_variant_fits_recompute_the_class_weight_from_their_rows():
    rng = np.random.default_rng(4)
    x = rng.random((200, 3))
    y = (rng.random(200) < 0.2).astype(float)
    params = {"n_estimators": 3, "max_depth": 2, "scale_pos_weight": 99.0, "n_jobs": 1}
    model, _ = _fit(params, x, y, weighted=True)
    want = (len(y) - y.sum()) / y.sum()
    info = _variant_info(model, np.ones(200, dtype=bool), None)
    assert info == {"training_rows": 200, "columns": None, "class_weight": pytest.approx(want)}
    plain, _ = _fit({"n_estimators": 3, "max_depth": 2, "n_jobs": 1}, x, y, weighted=False)
    assert plain.get_params().get("scale_pos_weight") is None

"""Tests for the lifetime curves and the Cox model of the sites."""

import datetime as dt
import json
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import duckdb
import numpy as np
import pytest
from scipy.optimize import minimize
from statsmodels.duration.survfunc import SurvfuncRight

from piracylens.cluster import survival
from piracylens.cluster.preregistration import COVARIATES, Bootstrap, load_preregistration
from piracylens.cluster.survival import (
    build,
    common_endings,
    concordance,
    concordance_interval,
    cox_sites,
    design_matrix,
    facts_of,
    fit_cox,
    kaplan_meier,
    load_lifetimes,
)
from piracylens.cluster.tables import TablesError, sha256

DESIGN = Path(__file__).resolve().parents[1] / "configs" / "cluster_preregistration.yaml"


# ------------------------------------------------------------------ curves


def test_a_curve_by_hand():
    # Five sites: gone on days 1, 3 and 3, censored on days 3 and 5.
    c = kaplan_meier(np.array([1, 3, 3, 3, 5]), np.array([1, 1, 1, 0, 0], bool), 0.95)
    assert c.day.tolist() == [1, 3, 5]
    assert c.share == pytest.approx([0.8, 0.4, 0.4])
    assert c.at(0) == [1, 1, 1]
    assert c.at(2)[0] == pytest.approx(0.8)
    assert c.at(5)[0] == pytest.approx(0.4)
    assert c.at(6) is None
    assert c.median() == 3
    assert (c.low < c.share).all() and (c.share < c.high).all()


def test_a_curve_equals_the_library():
    rng = np.random.default_rng(0)
    life, stop = rng.geometric(0.02, 500), rng.integers(20, 120, 500)
    days, gone = np.minimum(life, stop), life <= stop
    c = kaplan_meier(days, gone, 0.9)
    lib = SurvfuncRight(days, gone.astype(int))
    at = np.searchsorted(c.day, lib.surv_times)
    assert c.share[at] == pytest.approx(lib.surv_prob)
    s = lib.surv_prob
    spread = 1.6448536 * lib.surv_prob_se / (s * np.abs(np.log(s)))
    assert c.low[at] == pytest.approx(s ** np.exp(spread))
    assert c.high[at] == pytest.approx(s ** np.exp(-spread))


def test_curves_without_any_end_or_without_anyone_left():
    c = kaplan_meier(np.array([4, 9]), np.array([False, False]), 0.95)
    assert c.at(9) == [1, 1, 1] and c.median() is None
    c = kaplan_meier(np.array([4, 9]), np.array([True, True]), 0.95)
    assert c.at(9) == [0, 0, 0] and c.median() == 4


# ------------------------------------------------------------------ Cox and concordance


def _efron(beta, t, gone, x):
    """Negative log partial likelihood with Efron's ties, written out."""
    eta = x @ beta
    total = 0.0
    for day in np.unique(t[gone]):
        dead, risk = gone & (t == day), t >= day
        m = dead.sum()
        total += eta[dead].sum()
        for k in range(m):
            total -= np.log(np.exp(eta[risk]).sum() - k / m * np.exp(eta[dead]).sum())
    return -total


def test_the_fit_maximizes_the_efron_likelihood():
    rng = np.random.default_rng(1)
    x = np.stack([rng.normal(size=120), rng.integers(0, 2, 120) * 5.0], axis=1)
    life = np.ceil(8 * rng.exponential(np.exp(-x @ [0.6, -0.1]))).astype(int)
    stop = rng.integers(1, 25, 120)
    t, gone = np.minimum(life, stop), life <= stop
    rows = fit_cox(t, gone, x, 0.95)
    best = minimize(_efron, [0, 0], args=(t, gone, x), tol=1e-10)
    assert rows[:, 0] == pytest.approx(best.x, abs=1e-4)
    # Curvature at the best point gives the spread of the interval.
    step, hessian = 1e-3, np.empty((2, 2))
    for i in range(2):
        for j in range(2):
            e = np.eye(2) * step
            hessian[i, j] = sum(
                a * b * _efron(best.x + a * e[i] + b * e[j], t, gone, x)
                for a in (1, -1)
                for b in (1, -1)
            ) / (4 * step**2)
    error = np.sqrt(np.diag(np.linalg.inv(hessian)))
    assert rows[:, 2] - rows[:, 0] == pytest.approx(1.959964 * error, rel=1e-3)
    assert rows[:, 0] - rows[:, 1] == pytest.approx(1.959964 * error, rel=1e-3)


def test_facts_that_cannot_be_separated_are_refused():
    rng = np.random.default_rng(0)
    a, t = rng.normal(size=50), rng.integers(1, 9, 50)
    gone = np.ones(50, bool)
    with pytest.raises(TablesError, match="repeat each other"):
        fit_cox(t, gone, np.stack([a, 2 * a + 1], axis=1), 0.95)
    with pytest.raises(TablesError, match="same value"):
        fit_cox(t, gone, np.stack([a, np.ones(50)], axis=1), 0.95)


def _slow_concordance(t, gone, risk, weight):
    right = known = 0.0
    for i, j in combinations(range(len(t)), 2):
        for a, b in ((i, j), (j, i)):
            if gone[a] and (t[a] < t[b] or (t[a] == t[b] and not gone[b])):
                known += weight[a] * weight[b]
                right += (
                    weight[a]
                    * weight[b]
                    * (1.0 if risk[a] > risk[b] else 0.5 if risk[a] == risk[b] else 0.0)
                )
    return right / known


@pytest.mark.parametrize("seed", range(4))
def test_concordance_equals_a_direct_count(seed):
    rng = np.random.default_rng(seed)
    t, gone = rng.integers(1, 12, 80), rng.random(80) < 0.6
    risk, weight = rng.integers(0, 9, 80) / 3, rng.integers(0, 4, 80)
    assert concordance(t, gone, risk) == pytest.approx(_slow_concordance(t, gone, risk, [1] * 80))
    assert concordance(t, gone, risk, weight) == pytest.approx(
        _slow_concordance(t, gone, risk, weight)
    )


def test_concordance_of_clear_cases():
    t, gone = np.array([1, 2, 3]), np.array([True, True, True])
    assert concordance(t, gone, np.array([3, 2, 1])) == 1
    assert concordance(t, gone, np.array([1, 2, 3])) == 0
    assert concordance(t, gone, np.zeros(3)) == 0.5
    with pytest.raises(TablesError, match="known order"):
        concordance(t, np.zeros(3, bool), t)


def test_every_resample_draws_as_many_sites_as_there_are(monkeypatch):
    drawn, asked = [], []
    real = np.percentile

    def fake(t, gone, risk, weight=None):
        if weight is not None:
            drawn.append(weight.sum())
        return 0.5

    monkeypatch.setattr(survival, "concordance", fake)
    monkeypatch.setattr(np, "percentile", lambda x, q: asked.append(q) or real(x, q))
    t = np.arange(30)
    concordance_interval(t, t > 3, t, Bootstrap(20, 0), 0.95)
    assert drawn == [30] * 20
    assert asked == [pytest.approx([2.5, 97.5])]


def test_the_interval_repeats_itself_and_covers_the_point():
    rng = np.random.default_rng(0)
    t, gone = rng.integers(1, 60, 400), rng.random(400) < 0.7
    risk = -t + rng.normal(scale=30, size=400)
    first = concordance_interval(t, gone, risk, Bootstrap(300, 0), 0.95, workers=1)
    assert first == concordance_interval(t, gone, risk, Bootstrap(300, 0), 0.95, workers=4)
    assert first != concordance_interval(t, gone, risk, Bootstrap(300, 1), 0.95)
    point, low, high = first
    assert low < point < high and 0.02 < high - low < 0.12
    wide = concordance_interval(t, gone, risk, Bootstrap(300, 0), 0.99)
    assert wide[1] < low and wide[2] > high


# ------------------------------------------------------------------ facts


def test_facts_by_hand():
    f = facts_of(
        {
            "name": np.array(["kino-24", "abc"], dtype=object),
            "on_platform": np.array([True, False]),
            "requests_any_owner": np.array([8, 1]),
            "active_weeks": np.array([3, 1]),
            "requests_in_scope": np.array([3, 0]),
            "requests_ru": np.array([1, 0]),
        }
    )
    assert {k: v.tolist() for k, v in f.items()} == {
        "log_requests_any_owner": [3, 0],
        "active_weeks": [3, 1],
        "log_in_scope_requests": [2, 0],
        "ru_market_share": [pytest.approx(1 / 3), 0],
        "name_length": [7, 3],
        "digit_share": [pytest.approx(2 / 7), 0],
        "has_hyphen": [1, 0],
        "on_platform": [1, 0],
    }
    assert [*f, "ending"] == list(COVARIATES)


def test_endings_are_ranked_and_the_rest_is_the_reference():
    endings = ["ru", "com", "to", "com", "ru", "xyz"]
    assert common_endings(endings, 2) == ("com", "ru")
    sites = survival.Sites(
        first_day=np.zeros(3),
        time=np.ones(3),
        gone=np.ones(3, bool),
        facts={name: np.arange(3.0) for name in COVARIATES[:-1]},
        ending=np.array(["ru", "to", "com"]),
    )
    x, labels = design_matrix(sites, ("com", "ru"))
    assert labels == [*COVARIATES[:-1], "ending .com", "ending .ru"]
    assert x[:, -2:].tolist() == [[0, 1], [0, 0], [1, 0]]


# ------------------------------------------------------------------ the command


@pytest.fixture
def design():
    p = load_preregistration(DESIGN)
    small = replace(p.cox, common_endings=2, bootstrap=Bootstrap(50, 0))
    return replace(p, cox=small)


def _folder(tmp_path, count=900, effect=0.5):
    """A made-up lifetime table in which busy sites live longer."""
    rng = np.random.default_rng(0)
    start, cutoff, late = dt.date(2021, 1, 1), dt.date(2025, 10, 25), dt.date(2026, 4, 25)
    rows = []
    for i in range(count):
        first = start + dt.timedelta(days=int(rng.integers(0, (late - start).days + 1)))
        requests = int(rng.integers(1, 200))
        life = 1 + int(rng.exponential(60 * np.exp(effect * (np.log2(requests) - 6))))
        cells = []
        for end in (cutoff, late):
            room = (end - first).days + 1
            cells += [None, None] if room < 1 else [min(life, room), life <= room]
        in_scope = int(rng.integers(0, requests + 1))
        name = rng.choice(["kino", "film-hd", "serial", "tv-box"]) + "7" * int(rng.integers(0, 4))
        rows.append(
            [
                f"s{i:04d}",
                name,
                str(rng.choice(["com", "ru", "to", "xyz"], p=[0.4, 0.3, 0.2, 0.1])),
                bool(rng.random() < 0.2),
                first,
                *cells,
                requests,
                int(rng.integers(1, 5)),
                in_scope,
                int(rng.integers(0, in_scope + 1)),
            ]
        )
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE t (site VARCHAR, name VARCHAR, ending VARCHAR, on_platform BOOLEAN, "
        "first_day DATE, days BIGINT, gone BOOLEAN, days_short BIGINT, gone_short BOOLEAN, "
        "requests_any_owner BIGINT, active_weeks BIGINT, requests_in_scope BIGINT, "
        "requests_ru BIGINT)"
    )
    con.executemany(f"INSERT INTO t VALUES ({', '.join('?' * 13)})", rows)
    path = tmp_path / "lifetimes.parquet"
    con.execute(f"COPY t TO '{path}' (FORMAT parquet)").fetchall()
    record = {"design_sha256": sha256(DESIGN), "files": {path.name: sha256(path)}}
    (tmp_path / "lifetimes.json").write_text(json.dumps(record), encoding="utf-8")
    return rows


def test_the_cox_sites_follow_the_design(tmp_path, design):
    rows = _folder(tmp_path)
    columns = load_lifetimes(DESIGN, tmp_path)
    for part, low, high in (
        (design.cox.train_arrivals, dt.date(2021, 1, 1), dt.date(2023, 12, 31)),
        (design.cox.test_arrivals, dt.date(2024, 1, 1), dt.date(2025, 10, 25)),
    ):
        wanted = [r for r in rows if low <= r[4] <= high and r[5] is not None and r[5] > 28]
        s = cox_sites(columns, part, 28)
        assert s.time.tolist() == [r[5] - 28 for r in wanted]
        assert s.gone.tolist() == [r[6] for r in wanted]
        assert s.ending.tolist() == [r[2] for r in wanted]
        assert s.facts["name_length"].tolist() == [len(r[1]) for r in wanted]
        assert s.time.min() >= 1


def test_the_command(tmp_path, design, capsys):
    rows = _folder(tmp_path)
    result = build(design, DESIGN, tmp_path)
    curves = result["curves"]
    assert list(curves) == ["all", "2021", "2022", "2023", "2024", "2025"]
    assert list(result["curves_short_silence"])[-1] == "2026"
    main = [r for r in rows if r[5] is not None]
    direct = kaplan_meier(np.array([r[5] for r in main]), np.array([r[6] for r in main]), 0.95)
    assert curves["all"]["share_after"]["90"] == direct.at(90)
    assert curves["all"]["median_days"] == direct.median()
    for name in ("2023", "2025"):
        year = [r for r in main if r[4].year == int(name)]
        direct = kaplan_meier(np.array([r[5] for r in year]), np.array([r[6] for r in year]), 0.95)
        assert curves[name]["share_after"]["28"] == direct.at(28)
    short = [r for r in rows if r[7] is not None]
    direct = kaplan_meier(np.array([r[7] for r in short]), np.array([r[8] for r in short]), 0.95)
    assert result["curves_short_silence"]["all"]["share_after"]["180"] == direct.at(180)

    cox = result["cox"]
    assert list(cox["hazard_ratios"]) == [*COVARIATES[:-1], "ending .com", "ending .ru"]
    for key in ("hazard_ratios", "hazard_ratios_early", "hazard_ratios_late"):
        ratio, low, high = cox[key]["log_requests_any_owner"]
        assert low < ratio < high < 1 and ratio < 0.8
    assert cox["concordance_test"][0] > 0.6 and cox["concordance_test"][1] > 0.5
    assert cox["requests_alone_test"][0] > 0.6
    assert json.loads((tmp_path / "survival.json").read_text(encoding="utf-8")) == result
    assert result["lifetimes_sha256"] == sha256(tmp_path / "lifetimes.parquet")
    assert (tmp_path / "survival.png").read_bytes()[:4] == b"\x89PNG"
    printed = capsys.readouterr().out
    assert "concordance, test:" in printed and "kino" not in printed


def test_early_and_late_ratios_are_fitted_apart(tmp_path, design):
    _folder(tmp_path)
    columns = load_lifetimes(DESIGN, tmp_path)
    train = cox_sites(columns, design.cox.train_arrivals, 28)
    test = cox_sites(columns, design.cox.test_arrivals, 28)
    cox = survival.run_cox(design, train, test)
    x, labels = design_matrix(train, common_endings(train.ending, 2))
    split = 180 - 28
    early = fit_cox(
        np.where(train.time > split, split, train.time),
        np.where(train.time > split, False, train.gone),
        x,
        0.95,
    )
    late = train.time > split
    after = fit_cox(train.time[late], train.gone[late], x[late], 0.95)
    for key, rows in (("early", early), ("late", after)):
        got = [cox[f"hazard_ratios_{key}"][label] for label in labels]
        assert np.array(got) == pytest.approx(np.exp(rows))
    whole = fit_cox(train.time, train.gone, x, 0.95)[:, 0]
    x_test, _ = design_matrix(test, common_endings(train.ending, 2))
    assert cox["concordance_test"][0] == pytest.approx(
        concordance(test.time, test.gone, x_test @ whole)
    )
    assert cox["concordance_train"] == pytest.approx(concordance(train.time, train.gone, x @ whole))
    assert cox["train"] == {"sites": len(train), "gone": int(train.gone.sum())}


def test_a_changed_table_or_design_is_refused(tmp_path, design):
    with pytest.raises(TablesError, match="build the lifetime table first"):
        load_lifetimes(DESIGN, tmp_path)
    _folder(tmp_path, count=5)
    other = tmp_path / "other.yaml"
    other.write_text("x: 1\n", encoding="utf-8")
    with pytest.raises(TablesError, match="another design"):
        load_lifetimes(other, tmp_path)
    with (tmp_path / "lifetimes.parquet").open("ab") as f:
        f.write(b"x")
    with pytest.raises(TablesError, match="differs from its record"):
        load_lifetimes(DESIGN, tmp_path)

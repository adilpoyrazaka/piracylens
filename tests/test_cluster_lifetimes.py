"""Tests for the lifetime table of the sites."""

import datetime as dt
import json
from dataclasses import replace
from pathlib import Path

import duckdb
import numpy as np
import pytest

from piracylens.cluster.lifetimes import build
from piracylens.cluster.preregistration import load_preregistration
from piracylens.cluster.tables import TablesError, sha256

DESIGN = Path(__file__).resolve().parents[1] / "configs" / "cluster_preregistration.yaml"
D = dt.date
DAY = dt.timedelta(days=1)
END = D(2026, 10, 24)
CUTOFF, SHORT_CUTOFF = D(2025, 10, 25), D(2026, 4, 25)


def _write(path, columns, rows):
    con = duckdb.connect()
    con.execute(f"CREATE TABLE t ({columns})")
    con.executemany(f"INSERT INTO t VALUES ({', '.join('?' * len(rows[0]))})", rows)
    con.execute(f"COPY t TO '{path}' (FORMAT parquet)").fetchall()


class World:
    """Reports as (domain names, day, in-scope market or None for an owner out of scope)."""

    def __init__(self):
        self.reports = []

    def add(self, names, days, market="ru", times=1):
        names = [names] if isinstance(names, str) else names
        self.reports += [(names, day, market) for day in days for _ in range(times)]
        return self

    def run(self, tmp_path, mapping=None):
        folder = tmp_path / "cluster"
        folder.mkdir(exist_ok=True)
        at = lambda day: dt.datetime.combine(day, dt.time(23, 59))
        numbered = list(enumerate(self.reports, start=1))
        scoped = [(i, r) for i, r in numbered if r[2] is not None]
        start = D(2021, 1, 1)
        files = {
            name: tmp_path / f"{name}.parquet"
            for name in ("all_requests", "all_domains", "scoped_requests", "scoped_domains")
        }
        _write(
            files["all_requests"],
            "request_id BIGINT, requested_at_utc TIMESTAMP",
            [[i, at(day)] for i, (_, day, _) in numbered],
        )
        _write(
            files["all_domains"],
            "request_id BIGINT, domain VARCHAR",
            [[i, n] for i, (names, _, _) in numbered for n in names],
        )
        _write(
            files["scoped_requests"],
            "request_id BIGINT, market VARCHAR",
            [[i, None if m == "unknown" else m] for i, (_, _, m) in scoped],
        )
        _write(
            files["scoped_domains"],
            "request_id BIGINT, domain VARCHAR, requested_at_utc TIMESTAMP, in_window BOOLEAN",
            [[i, n, at(day), day >= start] for i, (names, day, _) in scoped for n in names],
        )
        if mapping is None:
            found = {
                n.strip().lower() for _, (names, day, _) in scoped for n in names if day >= start
            }
            mapping = {n: n for n in sorted(found)}
        _write(
            folder / "site_domains.parquet",
            "domain VARCHAR, site VARCHAR",
            [list(x) for x in mapping.items()],
        )
        record = {
            "design_sha256": sha256(DESIGN),
            "files": {"site_domains.parquet": sha256(folder / "site_domains.parquet")},
        }
        (folder / "sites.json").write_text(json.dumps(record), encoding="utf-8")
        p = load_preregistration(DESIGN)
        self.design = replace(p, tables={**p.tables, **{k: str(v) for k, v in files.items()}})
        self.folder = folder
        return self.again()

    def again(self):
        self.record = build(self.design, DESIGN, self.folder, threads=2, memory_limit="1GB")
        cur = duckdb.connect().execute(
            f"SELECT * FROM read_parquet('{self.folder / 'lifetimes.parquet'}')"
        )
        columns = [c[0] for c in cur.description]
        return {r[0]: dict(zip(columns, r, strict=True)) for r in cur.fetchall()}


def _main(row):
    return row["days"], row["gone"], row["returned"]


def test_a_silence_counts_from_364_full_days(tmp_path):
    first = D(2022, 1, 1)
    w = World()
    w.add("gone.com", [first, first + 9 * DAY])
    w.add("oneday.com", [first])
    # 363 silent days, then a report: still the same life. 364 silent days: gone, came back.
    w.add("almost.com", [first, first + 364 * DAY])
    w.add("back.com", [first, first + 365 * DAY])
    rows = w.run(tmp_path)
    assert _main(rows["gone.com"]) == (10, True, False)
    assert _main(rows["oneday.com"]) == (1, True, False)
    assert _main(rows["almost.com"]) == (365, True, False)
    assert _main(rows["back.com"]) == (1, True, True)


def test_only_the_first_long_silence_counts(tmp_path):
    days = [D(2021, 1, 1), D(2021, 2, 1), D(2023, 1, 1), D(2025, 1, 1)]
    row = World().add("a.com", days).run(tmp_path)["a.com"]
    assert _main(row) == (32, True, True)


def test_the_cutoff(tmp_path):
    first = D(2025, 10, 1)
    w = World()
    w.add("last-chance.com", [first, CUTOFF])
    w.add("still-active.com", [first, CUTOFF + DAY])
    w.add("active-long.com", [D(2024, 1, 1) + k * 100 * DAY for k in range(11)])
    w.add("arrives-on-it.com", [CUTOFF])
    w.add("arrives-later.com", [CUTOFF + DAY])
    w.add("too-late.com", [SHORT_CUTOFF + DAY])
    rows = w.run(tmp_path)
    assert _main(rows["last-chance.com"]) == (25, True, False)
    assert _main(rows["still-active.com"]) == (25, False, False)
    assert _main(rows["active-long.com"]) == ((CUTOFF - D(2024, 1, 1)).days + 1, False, False)
    assert _main(rows["arrives-on-it.com"]) == (1, True, False)
    assert _main(rows["arrives-later.com"]) == (None, None, None)
    assert "too-late.com" not in rows


def test_the_shorter_silence_has_its_own_cutoff(tmp_path):
    first = D(2024, 1, 1)
    w = World()
    w.add("pause.com", [first, first + 183 * DAY])
    w.add("no-pause.com", [first, first + 182 * DAY])
    w.add("late.com", [D(2026, 1, 1), SHORT_CUTOFF])
    w.add("later.com", [D(2026, 1, 1), SHORT_CUTOFF + DAY])
    rows = w.run(tmp_path)
    short = {n: (r["days_short"], r["gone_short"], r["returned_short"]) for n, r in rows.items()}
    assert short["pause.com"] == (1, True, True)
    assert short["no-pause.com"] == (183, True, False)
    assert short["late.com"] == (115, True, False)
    assert short["later.com"] == (115, False, False)
    assert _main(rows["pause.com"]) == (184, True, False)


def test_reports_by_any_owner_count_over_all_years(tmp_path):
    w = World()
    # An owner out of scope keeps reporting, and one had reported long before.
    w.add("kept.com", [D(2022, 1, 1)]).add("kept.com", [D(2022, 6, 1)], market=None)
    w.add("old.com", [D(2022, 1, 1)]).add("old.com", [D(2020, 12, 31)], market=None)
    w.add("new-year.com", [D(2021, 1, 1)])
    # Never named in scope: not part of the study.
    w.add("elsewhere.com", [D(2022, 1, 1)], market=None)
    rows = w.run(tmp_path)
    assert rows["kept.com"]["days"] == 152
    assert sorted(rows) == ["kept.com", "new-year.com"]
    assert w.record["counts"]["first_reported_before_the_window"] == 1


def test_the_first_28_days(tmp_path):
    first = D(2022, 3, 1)
    w = World()
    w.add("a.com", [first], times=3)
    w.add("a.com", [first + 7 * DAY], market="global")
    w.add("a.com", [first + 14 * DAY], market="unknown")
    w.add("a.com", [first + 27 * DAY], market=None)
    w.add("a.com", [first + 28 * DAY], times=5)
    w.add("b.com", [first], market=None).add("b.com", [first + 40 * DAY])
    rows = w.run(tmp_path)
    keys = ("requests_any_owner", "active_weeks", "requests_in_scope", "requests_ru")
    assert [rows["a.com"][k] for k in keys] == [6, 4, 5, 3]
    assert [rows["b.com"][k] for k in keys] == [1, 1, 0, 0]


def test_domains_of_a_site_are_one_and_a_request_counts_once(tmp_path):
    first = D(2022, 1, 1)
    w = World().add(["Films.co.uk ", "ww1.films.co.uk"], [first])
    w.add(" WW1.films.co.uk", [first + 5 * DAY])
    mapping = {"films.co.uk": "films.co.uk", "ww1.films.co.uk": "films.co.uk"}
    row = w.run(tmp_path, mapping)["films.co.uk"]
    assert (row["days"], row["requests_any_owner"], row["requests_in_scope"]) == (6, 2, 2)
    assert (row["name"], row["ending"], row["on_platform"]) == ("films", "co.uk", False)


def test_cox_needs_a_report_after_the_first_28_days(tmp_path):
    first = D(2022, 1, 1)
    w = (
        World()
        .add("b-28.com", [first, first + 27 * DAY])
        .add("a-29.com", [first, first + 28 * DAY])
    )
    rows = w.run(tmp_path)
    assert (rows["b-28.com"]["days"], rows["a-29.com"]["days"]) == (28, 29)
    assert w.record["counts"]["cox_train"] == {"sites": 1, "gone": 1}
    assert list(rows) == ["a-29.com", "b-28.com"]


def test_platform_sites_are_marked(tmp_path):
    row = World().add("kino.blogspot.com", [D(2022, 1, 1)]).run(tmp_path)["kino.blogspot.com"]
    assert (row["name"], row["ending"], row["on_platform"]) == ("kino", "blogspot.com", True)


def _slow(days, silence, cutoff):
    days = sorted(set(days))
    if days[0] > cutoff:
        return None, None, None
    for i, day in enumerate(days):
        silent = all(day + k * DAY not in days for k in range(1, silence + 1))
        if silent and day + silence * DAY <= END:
            return (day - days[0]).days + 1, True, i + 1 < len(days)
    return (cutoff - days[0]).days + 1, False, False


def test_random_sites_equal_a_direct_calculation(tmp_path):
    rng = np.random.default_rng(0)
    w, truth = World(), {}
    for i in range(150):
        day = D(2021, 1, 1) + int(rng.integers(0, 1900)) * DAY
        days = []
        while day <= END and len(days) < 12:
            days.append(day)
            day += int(rng.choice([1, 20, 181, 182, 183, 184, 363, 364, 365, 366, 500])) * DAY
        truth[f"s{i}.com"] = days
        w.add(f"s{i}.com", days)
    rows = w.run(tmp_path)
    for name, days in truth.items():
        short = _slow(days, 182, SHORT_CUTOFF)
        if short[0] is None:
            assert name not in rows
            continue
        r = rows[name]
        assert _main(r) == _slow(days, 364, CUTOFF)
        assert (r["days_short"], r["gone_short"], r["returned_short"]) == short
    main = [_slow(d, 364, CUTOFF) for d in truth.values()]
    main = [(x, truth_days[0]) for x, truth_days in zip(main, truth.values(), strict=True) if x[0]]
    c = w.record["counts"]
    assert c["main"] == {
        "sites": len(main),
        "gone": sum(x[1] for x, _ in main),
        "returned_later": sum(x[2] for x, _ in main),
    }
    assert sum(c["arrivals_by_year"].values()) == len(main)
    train = [x for x, first in main if x[0] > 28 and first <= D(2023, 12, 31)]
    test = [x for x, first in main if x[0] > 28 and first > D(2023, 12, 31)]
    assert c["cox_train"] == {"sites": len(train), "gone": sum(x[1] for x in train)}
    assert c["cox_test"] == {"sites": len(test), "gone": sum(x[1] for x in test)}
    assert 0 < c["main"]["gone"] < c["main"]["sites"]


def test_the_command_repeats_itself_and_prints_counts_only(tmp_path, capsys):
    w = World().add("secret-name.com", [D(2022, 1, 1), D(2024, 1, 1)])
    w.run(tmp_path)
    first = w.record
    w.again()
    assert w.record == first
    assert first["files"]["lifetimes.parquet"] == sha256(w.folder / "lifetimes.parquet")
    assert json.loads((w.folder / "lifetimes.json").read_text(encoding="utf-8")) == first
    printed = capsys.readouterr().out
    assert "1 gone (100.0%), 100.0% of those reported again later" in printed
    assert "secret" not in printed


def test_wrong_inputs_are_refused(tmp_path):
    w = World().add("a.com", [D(2022, 1, 1)])
    w.run(tmp_path)
    record = w.folder / "sites.json"
    good = record.read_text(encoding="utf-8")
    record.write_text(json.dumps({**json.loads(good), "design_sha256": "x"}), encoding="utf-8")
    with pytest.raises(TablesError, match="another design"):
        w.again()
    record.write_text(good.replace(json.loads(good)["files"]["site_domains.parquet"], "x"))
    with pytest.raises(TablesError, match="differs from its record"):
        w.again()
    record.unlink()
    with pytest.raises(TablesError, match="build the site tables first"):
        w.again()
    record.write_text(good, encoding="utf-8")
    Path(w.design.tables["all_requests"]).unlink()
    with pytest.raises(TablesError, match="input not found"):
        w.again()


def test_impossible_data_stops_the_build(tmp_path):
    with pytest.raises(TablesError, match="only 1 of 2 sites"):
        World().add("a.com", [D(2022, 1, 1)]).run(tmp_path, {"a.com": "a.com", "b.com": "b.com"})
    with pytest.raises(TablesError, match="after the data end"):
        World().add("a.com", [END + DAY]).run(tmp_path)
    with pytest.raises(TablesError, match="no site was first reported"):
        World().add("a.com", [END]).run(tmp_path)

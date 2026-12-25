"""Tests for the weekly request series."""

import datetime as dt
from dataclasses import replace
from pathlib import Path

import duckdb
import pytest

from piracylens.forecast.preregistration import load_preregistration
from piracylens.forecast.series import SeriesError, build, from_start

DESIGN = Path(__file__).resolve().parents[1] / "configs" / "forecast_preregistration.yaml"
WEEK = dt.timedelta(days=7)
D = dt.date


@pytest.fixture
def design():
    """The repo design, with two groups instead of ten."""
    p = load_preregistration(DESIGN)
    return replace(p, groups=replace(p.groups, count=2))


def _weekly(group, market, start, weeks, per_week, step=1):
    return [
        (group, market, dt.datetime.combine(start + i * WEEK, dt.time(12)))
        for i in range(0, weeks, step)
        for _ in range(per_week)
    ]


def _base():
    window = D(2023, 7, 3)
    return [
        *_weekly("vgtrk", "ru", window, 104, 5),
        *_weekly("steady", "global", D(2021, 1, 4), 234, 3),
        *_weekly("third", None, window, 104, 1),
        *_weekly("mbc-unresolved", "unknown", window, 52, 9),
        # Much volume in 25 weeks: one week short of the rule.
        *_weekly("burst", "ru", window, 25, 40),
    ]


def _run(tmp_path, design, rows, name="requests.parquet"):
    table, out = tmp_path / name, tmp_path / "out" / "series.parquet"
    con = duckdb.connect()
    con.execute("CREATE TABLE t (owner_group VARCHAR, market VARCHAR, requested_at_utc TIMESTAMP)")
    con.executemany("INSERT INTO t VALUES (?, ?, ?)", rows)
    con.execute(f"COPY t TO '{table}' (FORMAT parquet)").fetchall()
    return {k: dict(v) for k, v in build(design, table, out).items()}, out


def test_groups_follow_the_rule(tmp_path, design, capsys):
    series, _ = _run(tmp_path, design, _base())
    assert list(series) == ["all", "without_vgtrk", "without_ru_market", "vgtrk", "steady"]
    printed = capsys.readouterr().out
    assert "no series (owner unknown)" in printed
    assert "no series (active in fewer than 26 weeks)" in printed
    assert "third" not in printed


def test_a_group_active_in_exactly_the_minimum_gets_a_series(tmp_path, design):
    rows = [*_base(), ("burst", "ru", dt.datetime(2024, 6, 30, 23, 59, 59))]
    assert "burst" in _run(tmp_path, design, rows)[0]


def test_requests_outside_the_ranking_window_do_not_count_for_the_choice(tmp_path, design):
    rows = [
        *_base(),
        *_weekly("early", "global", D(2022, 7, 4), 52, 30),
        *_weekly("late", "global", D(2024, 7, 1), 52, 30),
    ]
    assert not {"early", "late"} & set(_run(tmp_path, design, rows)[0])


def test_one_large_week_does_not_outrank_steady_volume(tmp_path, design):
    rows = [
        *_base(),
        *_weekly("spiky", "global", D(2023, 7, 3), 52, 1),
        *_weekly("spiky", "global", D(2023, 7, 3), 1, 60),
    ]
    assert "spiky" not in _run(tmp_path, design, rows)[0]


def test_equal_volume_is_ordered_by_name(tmp_path, design):
    rows = [*_base(), *_weekly("abc", "global", D(2023, 7, 3), 52, 3)]
    assert list(_run(tmp_path, design, rows)[0])[-1] == "abc"


def test_totals_filter_owner_and_market(tmp_path, design):
    week = D(2023, 7, 3)
    series, _ = _run(tmp_path, design, _base())
    assert series["all"][week] == 5 + 3 + 1 + 9 + 40
    assert series["without_vgtrk"][week] == 3 + 1 + 9 + 40
    # A row without a market stays in the total without the Russian market.
    assert series["without_ru_market"][week] == 3 + 1 + 9


def test_weeks_start_on_monday_and_edges_fall_in_the_right_week(tmp_path, design):
    rows = [
        *_base(),
        *_weekly("steady", "global", D(2019, 1, 21), 11, 1),
        ("steady", "global", dt.datetime(2019, 1, 6, 23, 59, 59)),
        ("steady", "global", dt.datetime(2019, 1, 7)),
        ("steady", "global", dt.datetime(2019, 1, 13, 23, 59, 59)),
        ("steady", "global", dt.datetime(2019, 1, 14)),
    ]
    steady = _run(tmp_path, design, rows)[0]["steady"]
    assert min(steady) == D(2019, 1, 7)
    assert steady[D(2019, 1, 7)] == 2 and steady[D(2019, 1, 14)] == 1
    assert all(week.weekday() == 0 for week in steady)


def test_stray_early_requests_do_not_start_a_series(tmp_path, design):
    stray = [("vgtrk", "ru", dt.datetime(2019, 11, 11)), ("vgtrk", "ru", dt.datetime(2021, 7, 5))]
    series, out = _run(tmp_path, design, _base() + stray)
    assert min(series["vgtrk"]) == D(2023, 7, 3)
    # The requests stay in the total, which keeps its own start.
    assert series["all"][D(2021, 7, 5)] == 4
    assert duckdb.sql(f"SELECT min(week_start) FROM '{out}' WHERE series = 'vgtrk'").fetchall() == [
        (D(2023, 7, 3),)
    ]


def _counts(pattern):
    return [(D(2021, 1, 4) + i * WEEK, int(c)) for i, c in enumerate(pattern)]


def test_start_rule_needs_seven_active_weeks_of_thirteen(design):
    pattern = "1000000" + "1" * 6 + "0" * 220
    # From the first week: 7 active weeks of 13.
    assert from_start(_counts(pattern), design, "x")[0][0] == D(2021, 1, 4)
    pattern = "10000000" + "1" * 6 + "0" * 10 + "1" * 13 + "0" * 200
    # Only 6 of 13 at first; the start is the first week of the later run whose window fills.
    kept = from_start(_counts(pattern), design, "x")
    assert kept[0] == (D(2021, 1, 4) + 24 * WEEK, 1)
    assert len(kept) == len(pattern) - 24


def test_start_week_itself_has_a_request(design):
    assert from_start(_counts("000" + "1" * 231), design, "x")[0][0] == D(2021, 1, 25)


def test_start_window_must_end_in_the_training_weeks(design):
    # 182 training weeks: a window from week 169 ends with the last one.
    assert len(from_start(_counts("0" * 169 + "1" * 65), design, "x")) == 65
    with pytest.raises(SeriesError, match="start rule"):
        from_start(_counts("0" * 170 + "1" * 64), design, "x")


def test_empty_weeks_are_zero_only_after_the_first_request(tmp_path, design):
    rows = [r for r in _base() if r[0] != "vgtrk"]
    rows += _weekly("vgtrk", "ru", D(2023, 7, 3), 52, 10, step=2)
    vgtrk = _run(tmp_path, design, rows)[0]["vgtrk"]
    assert min(vgtrk) == D(2023, 7, 3)
    assert vgtrk[D(2023, 7, 10)] == 0
    # The series goes on as zeros after the owner stops.
    assert max(vgtrk) == D(2025, 6, 23) and vgtrk[D(2025, 6, 23)] == 0


def test_nothing_after_validation_reaches_the_file_or_the_printout(tmp_path, design, capsys):
    before, out = _run(tmp_path, design, _base())
    text = capsys.readouterr().out.rsplit("\n", 2)[0]
    first = duckdb.sql(f"SELECT * FROM '{out}'").fetchall()
    late = [
        ("steady", "global", dt.datetime(2025, 6, 30)),
        *_weekly("steady", "global", D(2025, 7, 7), 60, 50),
        *_weekly("newcomer", "ru", D(2025, 7, 7), 60, 50),
    ]
    after, out = _run(tmp_path, design, _base() + late)
    assert after == before
    assert duckdb.sql(f"SELECT * FROM '{out}'").fetchall() == first
    assert capsys.readouterr().out.rsplit("\n", 2)[0] == text
    assert duckdb.sql(f"SELECT max(week_start) FROM '{out}'").fetchall() == [(D(2025, 6, 23),)]


def test_last_second_of_validation_is_kept(tmp_path, design):
    rows = [*_base(), ("steady", "global", dt.datetime(2025, 6, 29, 23, 59, 59))]
    assert _run(tmp_path, design, rows)[0]["steady"][D(2025, 6, 23)] == 4


def test_file_holds_the_returned_series(tmp_path, design):
    series, out = _run(tmp_path, design, _base())
    rows = duckdb.sql(f"SELECT series, kind, week_start, requests FROM '{out}'").fetchall()
    assert {(s, w): n for s, _, w, n in rows} == {
        (s, w): n for s, weeks in series.items() for w, n in weeks.items()
    }
    assert {s for s, kind, *_ in rows if kind == "total"} == set(design.totals)
    assert not list(out.parent.glob("*.tmp"))


@pytest.mark.parametrize(
    ("drop", "extra", "message"),
    [
        ("vgtrk", [], "has no request"),
        ("steady", [], "only 1 groups"),
        (None, [(None, "ru", dt.datetime(2024, 1, 1))], "without an owner group"),
        (None, _weekly("all", "ru", D(2023, 7, 3), 52, 50), "name of a total"),
    ],
)
def test_unusable_input_stops_the_build(tmp_path, design, drop, extra, message):
    rows = [r for r in _base() if r[0] != drop and not (drop == "steady" and r[0] == "third")]
    with pytest.raises(SeriesError, match=message):
        _run(tmp_path, design, rows + extra)


def test_missing_input_stops_the_build(tmp_path, design):
    with pytest.raises(SeriesError, match="input not found"):
        build(design, tmp_path / "none.parquet", tmp_path / "out.parquet")

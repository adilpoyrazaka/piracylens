"""Weekly request series for the forecast, up to the end of the validation period.

Reads the scoped requests and writes data/interim/forecast_series.parquet with one row per
series and whole week (Monday start, UTC): the in-scope total, the total without the largest
owner, the total without the Russian market, and the owner groups picked by the rule in the
design file. A series starts where the design's start rule finds steady activity; from there
on, weeks without a request count as zero. Earlier weeks are left out, because an owner that
had not really started yet is not an owner with no requests.

Rows filed after the validation period are filtered out when the table is read, so they reach
neither the file nor the printed summary. The test weeks are read by the test command only.

Usage (from the repo root):
    python -m piracylens.forecast.series
"""

from __future__ import annotations

import argparse
import datetime as dt
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb

from piracylens.forecast.preregistration import (
    DAY,
    DEFAULT_PATH,
    Preregistration,
    Weeks,
    load_preregistration,
)

DEFAULT_OUT = Path("data/interim/forecast_series.parquet")
LARGEST_OWNER = "vgtrk"
RUSSIAN_MARKET = "ru"
# How each total selects its rows. A row without a market belongs to no known market.
TOTAL_FILTERS = {
    "all": "true",
    "without_vgtrk": f"owner_group <> '{LARGEST_OWNER}'",
    "without_ru_market": f"market IS DISTINCT FROM '{RUSSIAN_MARKET}'",
}


class SeriesError(RuntimeError):
    """Raised when the input does not allow the series of the design to be built."""


@dataclass(frozen=True)
class RankedGroup:
    """An owner group in the ranking window, with the reason if it gets no series."""

    name: str
    requests: int
    active_weeks: int
    reason: str | None


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> list[tuple]:
    return con.execute(sql, params or []).fetchall()


def load_weeks(
    con: duckdb.DuckDBPyConnection, table: Path, design: Preregistration, last_day: dt.date
) -> int:
    """Create weekly(owner_group, market, week, requests) for whole weeks up to the last day."""
    start, end = design.long_history_train_start, last_day + DAY
    _rows(
        con,
        f"""
        CREATE TABLE weekly AS
        SELECT owner_group, market, CAST(date_trunc('week', requested_at_utc) AS DATE) AS week,
               count(*) AS requests
        FROM read_parquet('{table}')
        WHERE requested_at_utc >= TIMESTAMP '{start}' AND requested_at_utc < TIMESTAMP '{end}'
        GROUP BY ALL
        """,
    )
    if _rows(con, "SELECT count(*) FROM weekly WHERE owner_group IS NULL")[0][0]:
        raise SeriesError("the scoped requests contain rows without an owner group")
    if not _rows(con, "SELECT count(*) FROM weekly WHERE owner_group = ?", [LARGEST_OWNER])[0][0]:
        raise SeriesError(f"owner group {LARGEST_OWNER!r} has no request")
    return int(_rows(con, "SELECT coalesce(sum(requests), 0) FROM weekly")[0][0])


def rank_groups(con: duckdb.DuckDBPyConnection, design: Preregistration) -> list[RankedGroup]:
    """Rank the groups of the ranking window; list all of them down to the last one picked."""
    rule = design.groups
    ranked: list[RankedGroup] = []
    picked = 0
    for name, requests, active in _rows(
        con,
        """
        SELECT owner_group, sum(requests) AS n, count(DISTINCT week)
        FROM weekly WHERE week BETWEEN ? AND ?
        GROUP BY owner_group ORDER BY n DESC, owner_group
        """,
        [rule.rank_window.start, rule.rank_window.end],
    ):
        reason = None
        if name in rule.never_own_series:
            reason = "owner unknown"
        elif active < rule.min_active_weeks:
            reason = f"active in fewer than {rule.min_active_weeks} weeks"
        ranked.append(RankedGroup(name, int(requests), active, reason))
        picked += reason is None
        if picked == rule.count:
            return ranked
    raise SeriesError(f"only {picked} groups meet the rule, the design needs {rule.count}")


def weekly_counts(
    con: duckdb.DuckDBPyConnection, where: str, params: list, last_week: dt.date
) -> list[tuple[dt.date, int]]:
    """Counts of every week from the first request to the last week, empty weeks as zero."""
    found = dict(
        _rows(con, f"SELECT week, sum(requests) FROM weekly WHERE {where} GROUP BY week", params)
    )
    if not found:
        raise SeriesError(f"no request matches {where} {params}")
    week, out = min(found), []
    while week <= last_week:
        out.append((week, int(found.get(week, 0))))
        week += dt.timedelta(days=7)
    return out


def from_start(
    weeks: list[tuple[dt.date, int]], design: Preregistration, name: str
) -> list[tuple[dt.date, int]]:
    """Drop the weeks before the start rule is met; the whole window lies in training weeks."""
    rule, last_train = design.start_rule, design.train.mondays()[-1]
    for i, (week, requests) in enumerate(weeks):
        if week + (rule.window_weeks - 1) * dt.timedelta(days=7) > last_train:
            break
        window = weeks[i : i + rule.window_weeks]
        if requests > 0 and sum(n > 0 for _, n in window) >= rule.min_active_weeks:
            return weeks[i:]
    raise SeriesError(f"{name}: no week of the training period meets the start rule")


def make_series(
    con: duckdb.DuckDBPyConnection, design: Preregistration, table: Path, until: Weeks
) -> tuple[dict[str, list[tuple[dt.date, int]]], list[RankedGroup], int]:
    """Count the series up to the end of a period; nothing is written or printed."""
    if not table.is_file():
        raise SeriesError(f"input not found: {table}")
    total = load_weeks(con, table, design, until.end)
    ranked = rank_groups(con, design)
    last_week = until.mondays()[-1]

    series = {n: weekly_counts(con, TOTAL_FILTERS[n], [], last_week) for n in design.totals}
    for group in ranked:
        if group.reason is None:
            if group.name in series:
                raise SeriesError(f"owner group {group.name!r} has the name of a total")
            series[group.name] = weekly_counts(con, "owner_group = ?", [group.name], last_week)
    if sum(n for _, n in series["all"]) != total:
        raise SeriesError("the weekly total differs from the number of requests read")
    series = {name: from_start(weeks, design, name) for name, weeks in series.items()}
    return series, ranked, total


def build(design: Preregistration, table: Path, out: Path) -> dict[str, list[tuple[dt.date, int]]]:
    """Write the series file, print a summary and return the series."""
    t0 = time.perf_counter()
    con = duckdb.connect()
    series, ranked, total = make_series(con, design, table, design.validation)

    rows = [
        (name, "total" if name in design.totals else "group", week, n)
        for name, weeks in series.items()
        for week, n in weeks
    ]
    _write(con, rows, out)
    _print_summary(design, series, ranked, total)
    print(f"{len(rows):,} rows -> {out} ({time.perf_counter() - t0:.1f}s)")
    return series


def _write(con: duckdb.DuckDBPyConnection, rows: list[tuple], out: Path) -> None:
    """Write through a temp file; rename only if the row count matches."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    names, kinds, weeks, counts = (list(c) for c in zip(*rows, strict=True))
    _rows(
        con,
        "CREATE TABLE series AS SELECT unnest(?::VARCHAR[]) AS series, "
        "unnest(?::VARCHAR[]) AS kind, unnest(?::DATE[]) AS week_start, "
        "unnest(?::BIGINT[]) AS requests",
        [names, kinds, weeks, counts],
    )
    _rows(con, f"COPY series TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)")
    if _rows(con, f"SELECT count(*) FROM read_parquet('{tmp}')")[0][0] != len(rows):
        tmp.unlink()
        raise SeriesError("the written file does not hold every row")
    tmp.replace(out)


def _print_summary(
    design: Preregistration,
    series: dict[str, list[tuple[dt.date, int]]],
    ranked: list[RankedGroup],
    total: int,
) -> None:
    window = design.groups.rank_window
    print(f"{total:,} requests from {series['all'][0][0]} to {design.validation.end}")
    print(f"groups by requests from {window.start} to {window.end}:")
    for i, g in enumerate(ranked, start=1):
        verdict = "series" if g.reason is None else f"no series ({g.reason})"
        print(f"  {i:>2} {g.name:<24} {g.requests:>9,} {g.active_weeks:>3} active weeks  {verdict}")
    print("series: first week | weeks from the training start | empty | median")
    for name, weeks in series.items():
        main = [n for week, n in weeks if week >= design.train.start]
        print(
            f"  {name:<24} {weeks[0][0]} {len(main):>4} {main.count(0):>4} "
            f"{statistics.median(main):>9,.0f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the weekly request series.")
    parser.add_argument("--design", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    design = load_preregistration(args.design)
    try:
        build(design, Path(design.table), args.out)
    except SeriesError as exc:
        raise SystemExit(f"STOP: {exc}") from exc


if __name__ == "__main__":
    main()

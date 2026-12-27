"""Lifetime table: how long each site keeps being reported, and its first weeks.

A lifetime here is the time a site is reported by anyone, not the time it is online. It runs
from the first report to the last one before the first long silence, both days included. A site
without such a silence by the cutoff is still active and is censored there. The cutoff lies one
silence before the end of the data, so every silence that counts was seen in full.

The table holds the sites named by an in-scope request of the window whose first report by any
owner lies in the window. Sites first reported later than a cutoff have no lifetime under it.
One row per site in data/interim/cluster/lifetimes.parquet:
  site, name, ending, on_platform, first_day
  days, gone, returned           the main silence of the design; returned: reported again later
  days_short, gone_short, returned_short     the shorter silence of the sensitivity run
  requests_any_owner, active_weeks, requests_in_scope, requests_ru     the first days only

Only counts are printed: no names and no lifetimes.

Usage (from the repo root; needs the site tables):
    python -m piracylens.cluster.lifetimes
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb

from piracylens.cluster.preregistration import (
    DEFAULT_PATH,
    Preregistration,
    Silence,
    load_preregistration,
)
from piracylens.cluster.sites import RUSSIAN_MARKET, make_splitter, split_domain
from piracylens.cluster.tables import TablesError, sha256

DEFAULT_FOLDER = Path("data/interim/cluster")
# Requests are handled in parts to limit memory; all rows of a request fall in the same part.
PARTS = 8
_DOMAIN = "lower(trim(domain))"


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> list[tuple]:
    return con.execute(sql, params or []).fetchall()


def _lifetime_sql(silence: Silence, suffix: str) -> str:
    """Per site: its lifetime under one silence, from the table report_days(n, day, next)."""
    cutoff = f"DATE '{silence.cutoff}'"
    # Silent for the whole length: no report on any of the following days. The last silence of
    # a site counts only if it starts early enough to be seen in full.
    ends = f'day <= {cutoff} AND ("next" IS NULL OR "next" - day > {silence.days})'
    return f"""
        SELECT n,
               min(day) FILTER (WHERE {ends}) IS NOT NULL AS gone{suffix},
               coalesce(min(day) FILTER (WHERE {ends}), {cutoff}) - min(day) + 1 AS days{suffix},
               coalesce(min_by("next" IS NOT NULL, day) FILTER (WHERE {ends}), false)
                   AS returned{suffix}
        FROM report_days GROUP BY n HAVING min(day) <= {cutoff}
    """


def build(
    design: Preregistration,
    design_path: Path = DEFAULT_PATH,
    folder: Path = DEFAULT_FOLDER,
    threads: int = 16,
    memory_limit: str = "14GB",
) -> dict:
    """Write the lifetime table with its record and print the counts."""
    t0 = time.perf_counter()
    record_path = folder / "sites.json"
    if not record_path.is_file():
        raise TablesError(f"{record_path} not found: build the site tables first")
    sites_record = json.loads(record_path.read_text(encoding="utf-8"))
    if sites_record["design_sha256"] != sha256(design_path):
        raise TablesError("the site tables were built under another design file")
    mapping = folder / "site_domains.parquet"
    if not mapping.is_file() or sha256(mapping) != sites_record["files"][mapping.name]:
        raise TablesError(f"{mapping} is missing or differs from its record")
    source = {name: Path(path) for name, path in design.tables.items() if name != "addresses"}
    for path in source.values():
        if not path.is_file():
            raise TablesError(f"input not found: {path}")

    con = duckdb.connect()
    for setting in (
        f"SET threads = {threads}",
        f"SET memory_limit = '{memory_limit}'",
        f"SET temp_directory = '{folder / 'duckdb_tmp'}'",
        "SET enable_progress_bar = false",
    ):
        _rows(con, setting)
    names = [
        row[0]
        for row in _rows(con, f"SELECT DISTINCT site FROM read_parquet('{mapping}') ORDER BY site")
    ]
    splitter = make_splitter()
    split = [split_domain(name, splitter) for name in names]
    _rows(
        con,
        "CREATE TABLE all_sites AS SELECT unnest(range(?)) AS n, unnest(?::VARCHAR[]) AS site, "
        "unnest(?::VARCHAR[]) AS name, unnest(?::VARCHAR[]) AS ending, "
        "unnest(?::BOOLEAN[]) AS on_platform",
        [
            len(names),
            names,
            [s.name for s in split],
            [s.ending for s in split],
            [s.on_platform for s in split],
        ],
    )
    _rows(
        con,
        f"CREATE TABLE of_domain AS SELECT d.domain, s.n FROM read_parquet('{mapping}') AS d "
        "JOIN all_sites AS s USING (site)",
    )

    # 1. The days on which anyone reported a site, over all years, each request once per site.
    _rows(con, "CREATE TABLE per_day (n BIGINT, day DATE, requests BIGINT)")
    for part in range(PARTS):
        _rows(
            con,
            f"""
            INSERT INTO per_day
            SELECT p.n, CAST(r.requested_at_utc AS DATE), count(*)
            FROM (
                SELECT DISTINCT m.n, d.request_id
                FROM (SELECT request_id, {_DOMAIN} AS domain
                      FROM read_parquet('{source["all_domains"]}')
                      WHERE hash(request_id) % {PARTS} = {part}) AS d
                JOIN of_domain AS m USING (domain)
            ) AS p
            JOIN (SELECT request_id, requested_at_utc
                  FROM read_parquet('{source["all_requests"]}')
                  WHERE hash(request_id) % {PARTS} = {part}) AS r USING (request_id)
            GROUP BY 1, 2
            """,
        )
    seen, last = _rows(con, "SELECT count(DISTINCT n), max(day) FROM per_day")[0]
    if seen != len(names):
        raise TablesError(f"only {seen:,} of {len(names):,} sites have a report in the full table")
    if last > design.window.end:
        raise TablesError(f"a report of {last} lies after the data end of the design")
    before = _rows(
        con,
        "SELECT count(*) FROM (SELECT n FROM per_day GROUP BY n "
        f"HAVING min(day) < DATE '{design.window.start}')",
    )[0][0]
    _rows(
        con,
        f"""
        CREATE TABLE report_days AS
        SELECT n, day, lead(day) OVER (PARTITION BY n ORDER BY day) AS "next"
        FROM (SELECT DISTINCT n, day FROM per_day)
        WHERE n IN (SELECT n FROM per_day GROUP BY n
                    HAVING min(day) >= DATE '{design.window.start}')
        """,
    )

    # 2. The first days of each site: day 0 to day landmark - 1.
    early = design.cox.landmark_days
    _rows(
        con, "CREATE TABLE arrivals AS SELECT n, min(day) AS first_day FROM report_days GROUP BY n"
    )
    _rows(
        con,
        f"""
        CREATE TABLE early_any AS
        SELECT a.n, sum(p.requests)::BIGINT AS requests_any_owner,
               count(DISTINCT (p.day - a.first_day) // 7) AS active_weeks
        FROM arrivals AS a JOIN per_day AS p USING (n)
        WHERE p.day - a.first_day < {early} GROUP BY a.n
        """,
    )
    _rows(
        con,
        f"""
        CREATE TABLE early_scope AS
        SELECT n, count(*) AS requests_in_scope,
               count(*) FILTER (WHERE r.market IS NOT DISTINCT FROM '{RUSSIAN_MARKET}')
                   AS requests_ru
        FROM (
            SELECT DISTINCT a.n, d.request_id
            FROM (SELECT request_id, requested_at_utc, {_DOMAIN} AS domain
                  FROM read_parquet('{source["scoped_domains"]}') WHERE in_window) AS d
            JOIN of_domain AS m USING (domain)
            JOIN arrivals AS a ON a.n = m.n
            WHERE CAST(d.requested_at_utc AS DATE) - a.first_day < {early}
        ) AS p
        JOIN read_parquet('{source["scoped_requests"]}') AS r USING (request_id)
        GROUP BY n
        """,
    )

    # 3. Lifetimes under both silences. The shorter one has the later cutoff, so more sites.
    short = design.sensitivity_silence
    path, tmp = folder / "lifetimes.parquet", folder / "lifetimes.parquet.tmp"
    _rows(
        con,
        f"""
        CREATE TABLE lifetimes AS
        SELECT s.site, s.name, s.ending, s.on_platform, a.first_day,
               l.days, l.gone, l.returned, k.days_short, k.gone_short, k.returned_short,
               e.requests_any_owner, e.active_weeks,
               coalesce(i.requests_in_scope, 0) AS requests_in_scope,
               coalesce(i.requests_ru, 0) AS requests_ru
        FROM ({_lifetime_sql(short, "_short")}) AS k
        JOIN arrivals AS a USING (n) JOIN all_sites AS s USING (n) JOIN early_any AS e USING (n)
        LEFT JOIN ({_lifetime_sql(design.silence, "")}) AS l USING (n)
        LEFT JOIN early_scope AS i USING (n)
        """,
    )
    counts = _counts(con, design)
    counts = {"sites": len(names), "first_reported_before_the_window": before, **counts}
    if not counts["main"]["sites"]:
        raise TablesError("no site was first reported between the window start and the cutoff")
    _rows(
        con,
        f"COPY (SELECT * FROM lifetimes ORDER BY site) TO '{tmp}' "
        "(FORMAT parquet, COMPRESSION zstd)",
    )
    tmp.replace(path)
    record = {
        "design_sha256": sha256(design_path),
        "sites_record_sha256": sha256(record_path),
        "counts": counts,
        "files": {path.name: sha256(path)},
    }
    text = json.dumps(record, indent=2) + "\n"
    (folder / "lifetimes.json").write_text(text, encoding="utf-8")
    _print(counts, design)
    print(f"written to {path} ({time.perf_counter() - t0:.0f}s)")
    return record


def _counts(con: duckdb.DuckDBPyConnection, design: Preregistration) -> dict:
    out: dict = {}
    for key, suffix in (("main", ""), ("short", "_short")):
        sites, gone, returned = _rows(
            con,
            f"SELECT count(*), count(*) FILTER (WHERE gone{suffix}), "
            f"count(*) FILTER (WHERE returned{suffix}) "
            f"FROM lifetimes WHERE days{suffix} IS NOT NULL",
        )[0]
        out[key] = {"sites": sites, "gone": gone, "returned_later": returned}
    out["arrivals_by_year"] = {
        str(year): count
        for year, count in _rows(
            con,
            "SELECT year(first_day), count(*) FROM lifetimes WHERE days IS NOT NULL "
            "GROUP BY 1 ORDER BY 1",
        )
    }
    past = f"days > {design.cox.landmark_days}"
    for key, part in (("train", design.cox.train_arrivals), ("test", design.cox.test_arrivals)):
        sites, gone = _rows(
            con,
            f"SELECT count(*), count(*) FILTER (WHERE gone) FROM lifetimes WHERE {past} "
            f"AND first_day BETWEEN DATE '{part.start}' AND DATE '{part.end}'",
        )[0]
        out[f"cox_{key}"] = {"sites": sites, "gone": gone}
    return out


def _print(c: dict, design: Preregistration) -> None:
    print(
        f"sites {c['sites']:,}; first reported before {design.window.start}, left out: "
        f"{c['first_reported_before_the_window']:,}"
    )
    for key, silence in (("main", design.silence), ("short", design.sensitivity_silence)):
        r = c[key]
        gone = 100 * r["gone"] / r["sites"]
        back = 100 * r["returned_later"] / r["gone"] if r["gone"] else 0.0
        print(
            f"silence of {silence.days} days, cutoff {silence.cutoff}: {r['sites']:,} sites, "
            f"{r['gone']:,} gone ({gone:.1f}%), {back:.1f}% of those reported again later"
        )
    print("arrivals by year: " + ", ".join(f"{y} {n:,}" for y, n in c["arrivals_by_year"].items()))
    for key in ("train", "test"):
        r = c[f"cox_{key}"]
        print(
            f"Cox {key}, still active after {design.cox.landmark_days} days: "
            f"{r['sites']:,} sites, {r['gone']:,} gone"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the lifetime table of the sites.")
    parser.add_argument("--design", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    args = parser.parse_args()
    try:
        build(load_preregistration(args.design), args.design, args.folder)
    except TablesError as exc:
        raise SystemExit(f"STOP: {exc}") from exc


if __name__ == "__main__":
    main()

"""Site tables for the clustering: which domains form one site, and how each site is reported.

A site is a registered name. Subdomains of one registered name are merged, while every blog or
project on a hosting platform stays a site of its own. A request that names several subdomains
of a site counts once. Four files are written to data/interim/cluster/:
  site_domains.parquet   every domain named by an in-scope request of the window, with its site
  sites.parquet          one row per site of the population: site_id, site, name (the part
                         before the ending), ending, on_platform, domains, requests, ru_only
  site_quarters.parquet  requests per site and quarter, quarter 0 being the first of the window
  site_groups.parquet    requests per site and owner group
and sites.json, a record of the design, the suffix list version, the counts and file hashes.

No URL counter and no page address is read, no similar names are compared and no site is
grouped with another. Only counts are printed.

Usage (from the repo root):
    python -m piracylens.cluster.sites
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import duckdb
import tldextract

from piracylens.cluster.preregistration import DEFAULT_PATH, Preregistration, load_preregistration

DEFAULT_OUT = Path("data/interim/cluster")
RUSSIAN_MARKET = "ru"
FILES = ("site_domains", "sites", "site_quarters", "site_groups")
# Requests are handled in parts to limit memory. All rows of a request fall in the same part,
# so a request that names a site twice is still seen as one.
PARTS = 8
# The same normalization as in the audit feature table.
_DOMAIN = "lower(trim(domain))"


class SitesError(RuntimeError):
    """Raised when the input does not allow the site tables of the design to be built."""


@dataclass(frozen=True)
class Site:
    """A registered name, split into the part before the ending and the ending."""

    site: str
    name: str
    ending: str
    on_platform: bool
    registered: bool


def make_splitter() -> tldextract.TLDExtract:
    """The suffix list shipped with the package, platform suffixes included, without network."""
    return tldextract.TLDExtract(
        cache_dir=None, suffix_list_urls=(), include_psl_private_domains=True
    )


def split_domain(domain: str, splitter: tldextract.TLDExtract) -> Site:
    """Find the site of a normalized domain."""
    parts = splitter(domain)
    if parts.domain and parts.suffix:
        site = f"{parts.domain}.{parts.suffix}"
        return Site(site, parts.domain, parts.suffix, parts.is_private, True)
    # A platform's own address, an address without a known ending or an IP address.
    return Site(domain, domain, "", False, False)


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> list[tuple]:
    return con.execute(sql, params or []).fetchall()


def _one(con: duckdb.DuckDBPyConnection, sql: str) -> int:
    return int(_rows(con, sql)[0][0] or 0)


def _load_domains(con: duckdb.DuckDBPyConnection, domains: Iterable[str]) -> None:
    """Create site_domains(domain, site, name, ending, on_platform, registered)."""
    splitter = make_splitter()
    names = list(domains)
    sites = [split_domain(d, splitter) for d in names]
    _rows(
        con,
        "CREATE TABLE site_domains AS SELECT unnest(?::VARCHAR[]) AS domain, "
        "unnest(?::VARCHAR[]) AS site, unnest(?::VARCHAR[]) AS name, "
        "unnest(?::VARCHAR[]) AS ending, unnest(?::BOOLEAN[]) AS on_platform, "
        "unnest(?::BOOLEAN[]) AS registered",
        [
            names,
            [s.site for s in sites],
            [s.name for s in sites],
            [s.ending for s in sites],
            [s.on_platform for s in sites],
            [s.registered for s in sites],
        ],
    )


def build(
    design: Preregistration,
    out: Path = DEFAULT_OUT,
    design_path: Path = DEFAULT_PATH,
    threads: int = 16,
    memory_limit: str = "14GB",
) -> dict:
    """Write the site tables, print the counts and return the record."""
    t0 = time.perf_counter()
    requests, domains = (Path(design.tables[t]) for t in ("scoped_requests", "scoped_domains"))
    for path in (requests, domains):
        if not path.is_file():
            raise SitesError(f"input not found: {path}")
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    _rows(con, f"SET threads = {threads}")
    _rows(con, f"SET memory_limit = '{memory_limit}'")
    _rows(con, f"SET temp_directory = '{out / 'duckdb_tmp'}'")
    _rows(con, "SET enable_progress_bar = false")

    # 1. Every domain of the window and its site.
    source = f"read_parquet('{domains}')"
    rows, empty = _rows(
        con,
        f"SELECT count(*), count(*) FILTER (WHERE domain IS NULL OR {_DOMAIN} = '') "
        f"FROM {source} WHERE in_window",
    )[0]
    if empty:
        raise SitesError(f"{empty} rows of the window have no domain")
    found = _rows(con, f"SELECT DISTINCT {_DOMAIN} AS d FROM {source} WHERE in_window ORDER BY d")
    expected = design.known_counts["domains_in_scope"]
    if len(found) != expected:
        raise SitesError(f"{len(found):,} domains found, the design was written for {expected:,}")
    _load_domains(con, (d for (d,) in found))
    _rows(
        con,
        "CREATE TABLE all_sites AS SELECT row_number() OVER (ORDER BY site) AS n, site, "
        "any_value(name) AS name, any_value(ending) AS ending, "
        "any_value(on_platform) AS on_platform, count(*) AS domains "
        "FROM site_domains GROUP BY site",
    )

    # 2. Requests per site, owner group, market and quarter; each request once per site.
    first = design.window.start
    quarter = (
        f"(year(r.requested_at_utc) - {first.year}) * 4 "
        f"+ quarter(r.requested_at_utc) - {(first.month - 1) // 3 + 1}"
    )
    _rows(
        con,
        "CREATE TABLE cells (n BIGINT, owner_group VARCHAR, market VARCHAR, "
        "quarter INTEGER, requests BIGINT)",
    )
    for part in range(PARTS):
        _rows(
            con,
            f"""
            INSERT INTO cells
            SELECT p.n, r.owner_group, r.market, {quarter}, count(*)
            FROM (
                SELECT DISTINCT d.request_id, s.n
                FROM (SELECT request_id, {_DOMAIN} AS domain FROM {source}
                      WHERE in_window AND hash(request_id) % {PARTS} = {part}) AS d
                JOIN site_domains AS m ON m.domain = d.domain
                JOIN all_sites AS s ON s.site = m.site
            ) AS p
            JOIN read_parquet('{requests}') AS r ON r.request_id = p.request_id
            GROUP BY 1, 2, 3, 4
            """,
        )
    named = _one(con, f"SELECT count(DISTINCT request_id) FROM {source} WHERE in_window")
    known = _one(
        con,
        f"SELECT count(*) FROM (SELECT DISTINCT request_id FROM {source} WHERE in_window) AS d "
        f"JOIN read_parquet('{requests}') AS r ON r.request_id = d.request_id",
    )
    if named != known:
        raise SitesError(f"{named:,} requests name a domain, {known:,} are in {requests}")
    if _one(con, "SELECT count(*) FROM cells WHERE owner_group IS NULL"):
        raise SitesError("the scoped requests contain rows without an owner group")
    if _one(con, "SELECT count(*) FROM cells WHERE quarter < 0"):
        raise SitesError("a request of the window was filed before the window starts")

    # 3. The population: sites named by enough requests. A row without a market is not Russian.
    _rows(
        con,
        f"""
        CREATE TABLE sites AS
        SELECT row_number() OVER (ORDER BY s.site) - 1 AS site_id, s.n, s.site, s.name, s.ending,
               s.on_platform, s.domains, c.requests, c.ru_only
        FROM all_sites AS s JOIN (
            SELECT n, sum(requests)::BIGINT AS requests,
                   bool_and(market IS NOT DISTINCT FROM '{RUSSIAN_MARKET}') AS ru_only
            FROM cells GROUP BY n HAVING sum(requests) >= {design.min_requests}
        ) AS c USING (n)
        """,
    )
    selects = {
        "site_domains": "SELECT domain, site FROM site_domains ORDER BY domain",
        "sites": "SELECT * EXCLUDE (n) FROM sites ORDER BY site_id",
        "site_quarters": "SELECT s.site_id, c.quarter, sum(c.requests)::BIGINT AS requests "
        "FROM cells AS c JOIN sites AS s USING (n) GROUP BY 1, 2 ORDER BY 1, 2",
        "site_groups": "SELECT s.site_id, c.owner_group, sum(c.requests)::BIGINT AS requests "
        "FROM cells AS c JOIN sites AS s USING (n) GROUP BY 1, 2 ORDER BY 1, 2",
    }
    counts = {
        "rows": rows,
        "requests": named,
        "domains": len(found),
        "domains_without_registered_name": _one(
            con, "SELECT count(*) FROM site_domains WHERE NOT registered"
        ),
        "sites": _one(con, "SELECT count(*) FROM all_sites"),
        "sites_of_several_domains": _one(con, "SELECT count(*) FROM all_sites WHERE domains > 1"),
        "sites_on_platforms": _one(con, "SELECT count(*) FROM all_sites WHERE on_platform"),
        "endings": _one(con, "SELECT count(DISTINCT ending) FROM all_sites"),
        "population": _one(con, "SELECT count(*) FROM sites"),
        "population_requests": _one(con, "SELECT sum(requests) FROM sites"),
        "population_of_several_domains": _one(con, "SELECT count(*) FROM sites WHERE domains > 1"),
        "population_on_platforms": _one(con, "SELECT count(*) FROM sites WHERE on_platform"),
        "population_ru_only": _one(con, "SELECT count(*) FROM sites WHERE ru_only"),
        "site_requests": _one(con, "SELECT sum(requests) FROM cells"),
    }
    if not counts["population"]:
        raise SitesError(f"no site is named by {design.min_requests} requests")

    # 4. Write everything under temporary names first, so no half-finished set replaces a good one.
    for name, select in selects.items():
        tmp = out / f"{name}.parquet.tmp"
        _rows(con, f"COPY ({select}) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)")
        if name != "site_domains":
            written = _one(con, f"SELECT sum(requests) FROM read_parquet('{tmp}')")
            if written != counts["population_requests"]:
                raise SitesError(f"{name}: {written:,} requests written, not every one")
    record = {
        "design_sha256": _sha256(design_path),
        "tldextract": version("tldextract"),
        "counts": counts,
        "files": {f"{name}.parquet": _sha256(out / f"{name}.parquet.tmp") for name in FILES},
    }
    # The old record goes first and the new one comes last: a set without a record is not complete.
    (out / "sites.json").unlink(missing_ok=True)
    for name in FILES:
        (out / f"{name}.parquet.tmp").replace(out / f"{name}.parquet")
    (out / "sites.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    _print_summary(counts, design.min_requests)
    print(f"written to {out} ({time.perf_counter() - t0:.1f}s)")
    return record


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _print_summary(c: dict[str, int], min_requests: int) -> None:
    print(f"{c['rows']:,} rows, {c['requests']:,} requests, {c['domains']:,} domains")
    print(
        f"domains without a registered name, kept as they are: "
        f"{c['domains_without_registered_name']:,}"
    )
    print(
        f"sites {c['sites']:,} ({c['sites_of_several_domains']:,} with several domains, "
        f"{c['sites_on_platforms']:,} on platforms), {c['endings']:,} endings"
    )
    share = 100 * c["population_requests"] / c["site_requests"]
    print(
        f"sites with {min_requests}+ requests {c['population']:,} "
        f"({c['population_of_several_domains']:,} with several domains, "
        f"{c['population_on_platforms']:,} on platforms, "
        f"{c['population_ru_only']:,} reported by the Russian market only)"
    )
    print(f"they hold {share:.1f}% of all request-site pairs")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the site tables for the clustering.")
    parser.add_argument("--design", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    try:
        build(load_preregistration(args.design), args.out, args.design)
    except SitesError as exc:
        raise SystemExit(f"STOP: {exc}") from exc


if __name__ == "__main__":
    main()

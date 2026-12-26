"""Tests for the site tables of the clustering."""

import datetime as dt
import hashlib
import json
import socket
from dataclasses import replace
from pathlib import Path

import duckdb
import pytest

from piracylens.cluster.preregistration import load_preregistration
from piracylens.cluster.sites import SitesError, build, make_splitter, split_domain
from piracylens.data.scoped_tables import COUNTERS, DOMAIN_COLUMNS, REQUEST_COLUMNS

DESIGN = Path(__file__).resolve().parents[1] / "configs" / "cluster_preregistration.yaml"
T = dt.datetime
FIRST = T(2021, 2, 1)


@pytest.fixture(scope="module")
def splitter():
    return make_splitter()


@pytest.mark.parametrize(
    ("domain", "site", "name", "ending", "on_platform", "registered"),
    [
        ("site.to", "site.to", "site", "to", False, True),
        ("ww1.site.to", "site.to", "site", "to", False, True),
        ("a.b.site.co.uk", "site.co.uk", "site", "co.uk", False, True),
        ("films-24.blogspot.com", "films-24.blogspot.com", "films-24", "blogspot.com", True, True),
        ("www.films.blogspot.com", "films.blogspot.com", "films", "blogspot.com", True, True),
        ("kino.pages.dev", "kino.pages.dev", "kino", "pages.dev", True, True),
        ("blogspot.com", "blogspot.com", "blogspot.com", "", False, False),
        ("co.uk", "co.uk", "co.uk", "", False, False),
        ("localhost", "localhost", "localhost", "", False, False),
        ("10.0.0.1", "10.0.0.1", "10.0.0.1", "", False, False),
    ],
)
def test_sites_are_registered_names(splitter, domain, site, name, ending, on_platform, registered):
    s = split_domain(domain, splitter)
    assert (s.site, s.name, s.ending) == (site, name, ending)
    assert (s.on_platform, s.registered) == (on_platform, registered)


def test_the_suffix_list_needs_no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    assert split_domain("a.site.com.tr", make_splitter()).site == "site.com.tr"


def _write(path, columns, types, rows):
    con = duckdb.connect()
    con.execute(f"CREATE TABLE t ({', '.join(f'{c} {types[c]}' for c in columns)})")
    names = ", ".join(rows[0])
    marks = ", ".join("?" for _ in rows[0])
    con.executemany(f"INSERT INTO t ({names}) VALUES ({marks})", [list(r.values()) for r in rows])
    con.execute(f"COPY t TO '{path}' (FORMAT parquet)").fetchall()


class Inputs:
    """The two scoped tables with their real columns; a request names one or more domains."""

    def __init__(self):
        self.requests, self.domains = [], []

    def add(self, names, when=FIRST, group="g1", market="ru", in_window=True, times=1):
        for _ in range(times):
            rid = len(self.requests) + 1
            self.requests.append(
                {
                    "request_id": rid,
                    "requested_at_utc": when,
                    "in_window": in_window,
                    "owner_group": group,
                    "market": market,
                }
            )
            self.domains += [
                {"request_id": rid, "domain": n, "requested_at_utc": when, "in_window": in_window}
                for n in names
            ]

    def run(self, tmp_path, min_requests=3, expected=None, drop_request=None):
        types = dict.fromkeys(REQUEST_COLUMNS, "VARCHAR") | dict.fromkeys(DOMAIN_COLUMNS, "VARCHAR")
        types |= dict.fromkeys(COUNTERS, "BIGINT")
        types |= {"request_id": "BIGINT", "requested_at_utc": "TIMESTAMP", "in_window": "BOOLEAN"}
        paths = {t: tmp_path / f"{t}.parquet" for t in ("scoped_requests", "scoped_domains")}
        kept = [r for r in self.requests if r["request_id"] != drop_request]
        _write(paths["scoped_requests"], REQUEST_COLUMNS, types, kept)
        _write(paths["scoped_domains"], DOMAIN_COLUMNS, types, self.domains)
        if expected is None:
            expected = len(
                {(d["domain"] or "").strip().lower() for d in self.domains if d["in_window"]}
            )
        p = load_preregistration(DESIGN)
        design = replace(
            p,
            tables={**p.tables, **{t: str(path) for t, path in paths.items()}},
            known_counts={**p.known_counts, "domains_in_scope": expected},
            min_requests=min_requests,
        )
        out = tmp_path / "cluster"
        return build(design, out, DESIGN, threads=2, memory_limit="1GB"), out


def _read(out, name):
    con = duckdb.connect()
    cur = con.execute(f"SELECT * FROM read_parquet('{out / name}.parquet')")
    columns = [d[0] for d in cur.description]
    return [dict(zip(columns, row, strict=True)) for row in cur.fetchall()]


def _basic():
    x = Inputs()
    x.add(["Site.to", "ww1.site.to "], times=2)
    x.add(["ww1.site.to"], when=T(2021, 4, 1), group="g2", market="global")
    x.add(["one.blogspot.com"], when=T(2026, 10, 24), group="g2", times=4)
    x.add(["two.blogspot.com"], group="g1", market=None, times=3)
    x.add(["blogspot.com"], times=3)
    x.add(["rare.com"], times=2)
    x.add(["site.to"], when=T(2020, 12, 31), in_window=False, times=5)
    return x


def test_requests_are_counted_once_per_site(tmp_path):
    record, out = _basic().run(tmp_path)
    sites = {s["site"]: s for s in _read(out, "sites")}
    assert {n: s["requests"] for n, s in sites.items()} == {
        "blogspot.com": 3,
        "one.blogspot.com": 4,
        "site.to": 3,
        "two.blogspot.com": 3,
    }
    assert sites["site.to"]["domains"] == 2
    assert [(s["site_id"], s["site"]) for s in _read(out, "sites")] == list(enumerate(sites))
    assert list(sites) == sorted(sites)
    assert (sites["one.blogspot.com"]["name"], sites["one.blogspot.com"]["ending"]) == (
        "one",
        "blogspot.com",
    )
    assert record["design_sha256"] == hashlib.sha256(DESIGN.read_bytes()).hexdigest()
    assert record["counts"] == {
        "rows": 17,
        "requests": 15,
        "domains": 6,
        "domains_without_registered_name": 1,
        "sites": 5,
        "sites_of_several_domains": 1,
        "sites_on_platforms": 2,
        "endings": 4,
        "population": 4,
        "population_requests": 13,
        "population_of_several_domains": 1,
        "population_on_platforms": 2,
        "population_ru_only": 2,
        "site_requests": 15,
    }


def test_russian_only_needs_every_request_from_that_market(tmp_path):
    _, out = _basic().run(tmp_path)
    ru_only = {s["site"]: s["ru_only"] for s in _read(out, "sites")}
    # One request from elsewhere, or a request without a market, is enough to end it.
    assert ru_only == {
        "blogspot.com": True,
        "one.blogspot.com": True,
        "site.to": False,
        "two.blogspot.com": False,
    }


def test_quarters_and_groups_add_up_to_the_requests(tmp_path):
    _, out = _basic().run(tmp_path)
    ids = {s["site_id"]: s["site"] for s in _read(out, "sites")}
    quarters = {
        (ids[r["site_id"]], r["quarter"]): r["requests"] for r in _read(out, "site_quarters")
    }
    assert quarters == {
        ("site.to", 0): 2,
        ("site.to", 1): 1,
        ("one.blogspot.com", 23): 4,
        ("two.blogspot.com", 0): 3,
        ("blogspot.com", 0): 3,
    }
    groups = {
        (ids[r["site_id"]], r["owner_group"]): r["requests"] for r in _read(out, "site_groups")
    }
    assert groups[("site.to", "g1")] == 2 and groups[("site.to", "g2")] == 1
    assert sum(groups.values()) == sum(quarters.values()) == 13


def test_every_domain_of_the_window_is_mapped(tmp_path):
    _, out = _basic().run(tmp_path)
    assert {r["domain"]: r["site"] for r in _read(out, "site_domains")} == {
        "blogspot.com": "blogspot.com",
        "one.blogspot.com": "one.blogspot.com",
        "rare.com": "rare.com",
        "site.to": "site.to",
        "two.blogspot.com": "two.blogspot.com",
        "ww1.site.to": "site.to",
    }


def test_many_requests_in_all_parts_are_kept(tmp_path):
    x = Inputs()
    x.add(["a.com", "www.a.com", "b.com"], times=200)
    record, out = x.run(tmp_path)
    assert [s["requests"] for s in _read(out, "sites")] == [200, 200]
    assert record["counts"]["site_requests"] == 400


def test_nothing_but_counts_is_printed_and_the_record_matches(tmp_path, capsys):
    record, out = _basic().run(tmp_path)
    printed = capsys.readouterr().out
    assert "site.to" not in printed and "blogspot" not in printed
    assert "sites with 3+ requests 4 " in printed and "86.7%" in printed
    assert json.loads((out / "sites.json").read_text(encoding="utf-8")) == record
    assert sorted(p.name for p in out.glob("*.*")) == [
        "site_domains.parquet",
        "site_groups.parquet",
        "site_quarters.parquet",
        "sites.json",
        "sites.parquet",
    ]
    assert len(set(record["files"].values())) == 4


def test_two_runs_write_the_same_files(tmp_path):
    first, _ = _basic().run(tmp_path)
    second, _ = _basic().run(tmp_path)
    assert first == second


def test_an_unexpected_number_of_domains_stops_the_build(tmp_path):
    with pytest.raises(SitesError, match="written for 7"):
        _basic().run(tmp_path, expected=7)
    assert not list((tmp_path / "cluster").glob("*.parquet"))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda x: x.add([None]), "no domain"),
        (lambda x: x.add([" "]), "no domain"),
        (lambda x: x.add(["a.com"], group=None), "without an owner group"),
        (lambda x: x.add(["a.com"], when=T(2020, 12, 31)), "before the window"),
    ],
)
def test_broken_rows_stop_the_build(tmp_path, change, message):
    x = _basic()
    change(x)
    with pytest.raises(SitesError, match=message):
        x.run(tmp_path)


def test_a_domain_row_without_its_request_stops_the_build(tmp_path):
    with pytest.raises(SitesError, match="requests name a domain"):
        _basic().run(tmp_path, drop_request=1)


def test_missing_input_and_empty_population_stop_the_build(tmp_path):
    with pytest.raises(SitesError, match="input not found"):
        p = load_preregistration(DESIGN)
        build(replace(p, tables={**p.tables, "scoped_requests": str(tmp_path / "no")}), tmp_path)
    with pytest.raises(SitesError, match="no site is named by 99"):
        _basic().run(tmp_path, min_requests=99)


def test_the_counts_of_russian_only_and_platform_sites(tmp_path):
    x = _basic()
    x.add(["three.com"], times=3)
    record, _ = x.run(tmp_path)
    assert record["counts"]["population_ru_only"] == 3
    assert record["counts"]["population"] == 5
    assert record["counts"]["population_on_platforms"] == 2

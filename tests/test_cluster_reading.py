"""Tests for the truth of the site families and its single reading."""

import json
import re
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import duckdb
import numpy as np
import pytest

from piracylens.cluster import baseline, fit, inputs, reading, truth
from piracylens.cluster.preregistration import (
    Bootstrap,
    KMeansGrid,
    NameBlock,
    Truth,
    load_preregistration,
)
from piracylens.cluster.reading import Counts, gain, read_once, score, verdict
from piracylens.cluster.tables import TablesError, sha256
from piracylens.cluster.truth import count_mates, make_truth, read_addresses, restrict

DESIGN = Path(__file__).resolve().parents[1] / "configs" / "cluster_preregistration.yaml"
RULE = Truth(4, 8, (2, 4), 3, 10)


def _write(path, columns, rows):
    con = duckdb.connect()
    con.execute(f"CREATE TABLE t ({columns})")
    con.executemany(f"INSERT INTO t VALUES ({', '.join('?' * len(rows[0]))})", rows)
    con.execute(f"COPY t TO '{path}' (FORMAT parquet)").fetchall()


# ---------------------------------------------------------------- addresses


@pytest.mark.parametrize(
    ("url", "path"),
    [
        ("https://a.com/48213-some-title.html", "/48213-some-title.html"),
        ("http://www.a.com/48213-some-title.html#top", "/48213-some-title.html"),
        ("a.com/48213-some-title.html", "/48213-some-title.html"),
        ("https://a.com?id=48213&title=something", "?id=48213&title=something"),
        ("https://a.com/2024/some-title-20245", "/2024/some-title-20245"),
        ("https://a.com/смотреть-онлайн-48213", "/смотреть-онлайн-48213"),
        ("https://a.com/some-title-2024", None),
        ("https://a.com/1998-1999/some-title", None),
        ("https://a.com/2023-2024/some-title", None),
        ("https://a.com/some-title-123", None),
        ("https://a.com/48213-abcdefg", None),
        ("https://site48213longname.com/", None),
        ("https://a.com/page#48213-some-title", None),
    ],
)
def test_usable_addresses(tmp_path, url, path):
    _write(tmp_path / "sites.parquet", "site_id BIGINT, site VARCHAR", [[0, "a.com"], [1, "b.com"]])
    _write(
        tmp_path / "site_domains.parquet",
        "domain VARCHAR, site VARCHAR",
        [["a.com", "a.com"], ["www.a.com", "a.com"], ["b.com", "b.com"], ["c.com", "c.com"]],
    )
    # The second site holds the expected address itself, so a match proves the exact text.
    same = [
        [" A.com", url],
        ["www.a.com", url],
        ["b.com", f"https://b.com{path}"],
        ["c.com", url],
        ["b.com", None],
    ]
    _write(tmp_path / "u.parquet", "domain VARCHAR, url VARCHAR", same)
    rule = replace(RULE, min_addresses=1)
    sites, site, _, count = read_addresses(tmp_path / "u.parquet", tmp_path, rule, 2, "1GB")
    if path is None:
        assert sites.tolist() == []
    else:
        assert (sites.tolist(), site.tolist(), count.tolist()) == ([0, 1], [0, 1], [2, 2])


def test_the_listed_domain_is_normalized(tmp_path):
    _write(tmp_path / "sites.parquet", "site_id BIGINT, site VARCHAR", [[0, "a.com"]])
    _write(tmp_path / "site_domains.parquet", "domain VARCHAR, site VARCHAR", [["a.com", "a.com"]])
    _write(
        tmp_path / "u.parquet",
        "domain VARCHAR, url VARCHAR",
        [[" A.com ", "a.com/48213-some-title"]],
    )
    rule = replace(RULE, min_addresses=1)
    assert read_addresses(tmp_path / "u.parquet", tmp_path, rule, 2, "1GB")[0].tolist() == [0]


def test_only_sites_with_enough_addresses_are_judged(tmp_path):
    _write(
        tmp_path / "sites.parquet",
        "site_id BIGINT, site VARCHAR",
        [[i, f"s{i}.com"] for i in range(3)],
    )
    _write(
        tmp_path / "site_domains.parquet",
        "domain VARCHAR, site VARCHAR",
        [[f"s{i}.com"] * 2 for i in range(3)],
    )
    urls = [
        [f"s{i}.com", f"https://s{i}.com/{10000 + k}-some-title"]
        for i, many in enumerate((10, 9, 12))
        for k in range(many)
    ]
    _write(tmp_path / "u.parquet", "domain VARCHAR, url VARCHAR", urls + urls)
    sites, site, address, count = read_addresses(tmp_path / "u.parquet", tmp_path, RULE, 2, "1GB")
    assert sites.tolist() == [0, 2]
    # The unjudged site still counts when it is asked how common an address is.
    assert sorted(count.tolist()) == [2] * 2 + [3] * 18
    assert (site == 0).sum() == (site == 2).sum() == 10
    assert len(np.unique(address)) == 10


# ---------------------------------------------------------------- truth and mates


def _random_world(seed):
    """Sites with address sets, some copied within hidden groups, one address on many sites."""
    rng = np.random.default_rng(seed)
    owned = []
    for i in range(60):
        pool = np.arange(100 * (i // 4), 100 * (i // 4) + 9)
        mine = set(rng.choice(pool, rng.integers(1, 8), replace=False).tolist())
        mine |= {9000 + int(x) for x in rng.integers(0, 40, 2)}
        if rng.random() < 0.3:
            mine.add(9999)
        owned.append(mine)
    count = {}
    for mine in owned:
        for a in mine:
            count[a] = count.get(a, 0) + 1
    entries = [(3 * i, a, count[a]) for i, mine in enumerate(owned) for a in mine if count[a] > 1]
    site, address, common = (np.array(x) for x in zip(*entries, strict=True))
    order = rng.permutation(len(site))
    t = make_truth(3 * np.arange(60), site[order], address[order], common[order], RULE)
    return owned, count, t


def _slow_pairs(owned, count):
    same, undecided = set(), set()
    for i, j in combinations(range(len(owned)), 2):
        shared = owned[i] & owned[j]
        if sum(2 <= count[a] <= 4 for a in shared) >= 3:
            same.add((i, j))
        elif shared:
            undecided.add((i, j))
    return same, undecided


@pytest.mark.parametrize("seed", range(4))
def test_truth_and_mates_equal_a_direct_calculation(monkeypatch, seed):
    monkeypatch.setattr(truth, "_ROWS", 7)
    owned, count, t = _random_world(seed)
    same, undecided = _slow_pairs(owned, count)
    assert same and undecided
    assert set(zip(t.first.tolist(), t.second.tolist(), strict=True)) == same
    assert t.relatives.tolist() == [sum(i in p for p in same) for i in range(60)]
    # Families: linked by pairs, directly or through others.
    for i, j in same:
        assert t.family[i] == t.family[j]
    assert len(set(t.family)) >= 60 - len(same)
    labels = np.random.default_rng(seed).integers(-1, 9, 60)
    got = count_mates(t, labels)
    for i in range(60):
        mates = [j for j in range(60) if j != i and labels[i] == labels[j] != -1]
        s = sum((min(i, j), max(i, j)) in same for j in mates)
        u = sum((min(i, j), max(i, j)) in undecided for j in mates)
        assert [int(x[i]) for x in got] == [s, len(mates) - s - u, u]


def test_families_join_through_a_third_site():
    # 0 and 1 share three addresses, so do 1 and 2; 3 has nothing in common with anyone.
    site = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2])
    address = np.array([1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6])
    t = make_truth(np.arange(4), site, address, np.full(12, 2), RULE)
    assert t.family[0] == t.family[1] == t.family[2] != t.family[3]
    assert t.relatives.tolist() == [1, 2, 1, 0]


def test_no_cluster_and_no_pair():
    _, _, t = _random_world(0)
    assert all((x == 0).all() for x in count_mates(t, np.full(60, -1)))
    empty = np.array([], dtype=np.int64)
    alone = make_truth(np.arange(3), empty, empty, empty, RULE)
    same, different, undecided = count_mates(alone, np.array([0, 0, 0]))
    assert (same.tolist(), different.tolist(), undecided.tolist()) == ([0] * 3, [2] * 3, [0] * 3)


def test_a_restricted_truth_keeps_its_verdicts():
    owned, count, t = _random_world(1)
    keep = np.random.default_rng(5).random(60) < 0.6
    r = restrict(t, keep)
    old = np.flatnonzero(keep)
    same, undecided = _slow_pairs(owned, count)
    kept = {(i, j) for i, j in same if keep[i] and keep[j]}
    assert {(old[i], old[j]) for i, j in zip(r.first, r.second, strict=True)} == kept
    assert r.sites.tolist() == (3 * old).tolist()
    s, d, u = count_mates(r, np.zeros(len(old), dtype=np.int64))
    assert s.sum() == 2 * len(kept)
    assert u.sum() == 2 * sum(keep[i] and keep[j] for i, j in undecided)
    assert (s + d + u == len(old) - 1).all()
    assert r.family.max() + 1 == len(set(t.family[keep]))


# ---------------------------------------------------------------- score and interval


def _counts(same, different, undecided, relatives):
    return Counts(*(np.array(x) for x in (same, different, undecided, relatives)))


def test_the_score_by_hand():
    s = score(_counts([1, 2, 0, 0], [1, 0, 0, 3], [0, 0, 4, 1], [1, 4, 2, 0]))
    # Precision over sites 0, 1 and 3; recall over sites 0, 1 and 2.
    assert s["precision"] == pytest.approx((0.5 + 1 + 0) / 3)
    assert s["recall"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert s["f1"] == pytest.approx(0.5)
    assert (s["sites_with_decided_mates"], s["sites_with_relatives"]) == (3, 3)
    assert s["undecided_share_of_mates"] == pytest.approx(5 / 12)


def test_leaving_every_site_alone_scores_nothing():
    s = score(_counts([0, 0], [0, 0], [0, 0], [1, 1]))
    assert (s["precision"], s["recall"], s["f1"]) == (0, 0, 0)


def test_the_gain_and_its_interval(monkeypatch):
    rng = np.random.default_rng(0)
    n = 400
    relatives = rng.integers(0, 4, n)
    model = _counts(rng.binomial(relatives, 0.8), rng.integers(0, 2, n), np.zeros(n), relatives)
    base = _counts(rng.binomial(relatives, 0.4), rng.integers(0, 3, n), np.zeros(n), relatives)
    family = np.repeat(np.arange(100), 4)
    point, low, high = gain(model, base, family, 2000, 0, 0.95)
    assert point == pytest.approx(score(model)["f1"] - score(base)["f1"])
    assert low < point < high
    assert gain(model, base, family, 2000, 0, 0.95) == [point, low, high]
    # Direct resampling of whole families.
    slow, draw = [], np.random.default_rng(1)
    for _ in range(1500):
        rows = np.concatenate([np.arange(4 * f, 4 * f + 4) for f in draw.integers(0, 100, 100)])
        a, b = (
            Counts(c.same[rows], c.different[rows], c.undecided[rows], c.relatives[rows])
            for c in (model, base)
        )
        slow.append(score(a)["f1"] - score(b)["f1"])
    assert [low, high] == pytest.approx(np.percentile(slow, [2.5, 97.5]).tolist(), abs=0.012)
    wide = gain(model, base, family, 2000, 0, 0.99)
    assert wide[1] < low and wide[2] > high
    assert gain(model, model, family, 1000, 0, 0.95) == [0, 0, 0]


def test_the_interval_leaves_out_the_same_share_on_both_sides(monkeypatch):
    asked = []
    real = np.percentile
    monkeypatch.setattr(np, "percentile", lambda x, q: asked.append((len(x), q)) or real(x, q))
    c = _counts([1, 0], [0, 1], [0, 0], [1, 1])
    gain(c, c, np.array([0, 1]), 1050, 0, 0.95)
    assert asked == [(1050, pytest.approx([2.5, 97.5]))]


def test_the_verdict_follows_the_design():
    assert verdict([0.1, 0.01, 0.2]) == "beats the baseline"
    assert verdict([-0.1, -0.2, -0.01]) == "worse than the baseline"
    for interval in ([0.1, 0.0, 0.2], [-0.1, -0.2, 0.0], [0.0, -0.1, 0.1]):
        assert verdict(interval) == "no difference shown"


# ---------------------------------------------------------------- the command


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A small world taken through every earlier command, with its page addresses."""
    root = tmp_path_factory.mktemp("world")
    folder = root / "cluster"
    folder.mkdir()
    rng = np.random.default_rng(0)
    words = ["kinoserial", "filmonline", "dramahub", "animeplay", "sportlive", "moviezone"]
    names = [f"{words[i // 6]}{i if i % 6 < 4 else 'x' * (i % 6)}" for i in range(36)]
    sites = [[i, f"{n}.com", n, "com", False, 1, 10, i % 6 == 5] for i, n in enumerate(names)]
    _write(
        folder / "sites.parquet",
        "site_id BIGINT, site VARCHAR, name VARCHAR, ending VARCHAR, on_platform BOOLEAN, "
        "domains BIGINT, requests BIGINT, ru_only BOOLEAN",
        sites,
    )
    _write(
        folder / "site_quarters.parquet",
        "site_id BIGINT, quarter INTEGER, requests BIGINT",
        [[i, (i // 6) * 3, 10] for i in range(36)],
    )
    _write(
        folder / "site_groups.parquet",
        "site_id BIGINT, owner_group VARCHAR, requests BIGINT",
        [[i, f"g{i // 6}", 10] for i in range(36)],
    )
    _write(
        folder / "site_domains.parquet",
        "domain VARCHAR, site VARCHAR",
        [[s[1], s[1]] for s in sites],
    )
    record = {
        "design_sha256": sha256(DESIGN),
        "files": {p.name: sha256(p) for p in folder.glob("*.parquet")},
    }
    (folder / "sites.json").write_text(json.dumps(record), encoding="utf-8")
    urls = [
        [sites[i][1], f"https://{sites[i][1]}/{10000 + 100 * (i // 6) + k}-some-title"]
        for i in range(36)
        for k in rng.choice(14, 11, replace=False).tolist()
    ]
    _write(root / "urls.parquet", "domain VARCHAR, url VARCHAR", urls)
    p = load_preregistration(DESIGN)
    design = replace(
        p,
        tables={**p.tables, "addresses": str(root / "urls.parquet")},
        name=NameBlock((2, 4), 2, 5, 0),
        common_endings=2,
        kmeans=KMeansGrid((6, 12), 36, 20, 0),
        dbscan=replace(p.dbscan, distances=(0.3, 0.5)),
        bootstrap=Bootstrap(1000, 0),
    )
    inputs.build(design, DESIGN, folder)
    baseline.build(design, DESIGN, folder)
    fit.run(design, DESIGN, folder)
    for variant in fit.CHECKS:
        fit.run(design, DESIGN, folder, variant=variant)
    return design, folder


@pytest.fixture
def world(built, tmp_path):
    design, source = built
    folder = tmp_path / "cluster"
    for path in source.rglob("*"):
        if path.is_file():
            target = folder / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    return design, folder


def _read(design, folder, **kwargs):
    return read_once(design, DESIGN, folder, threads=2, memory_limit="1GB", **kwargs)


def test_the_reading_reports_saves_and_refuses_a_second_time(world, capsys):
    design, folder = world
    report = _read(design, folder)
    assert list(report["results"]) == ["claim", "other", "names_only", "without_ru_only_sites"]
    assert report["truth"]["judged_sites"] == report["truth"]["population"] == 36
    assert report["truth"]["families_of_several"] == 6
    assert report["truth"]["same_origin_pairs"] == 6 * 15
    assert report["truth"]["same_origin_share_of_all_pairs"] == pytest.approx(90 / 630)
    # The name rule joins four of the six sites of each family and nobody else.
    base = report["results"]["claim"]["baseline"]
    assert (base["precision"], base["recall"]) == (1, pytest.approx(4 * 0.6 / 6))
    assert report["results"]["without_ru_only_sites"]["judged_sites"] == 30
    ru = report["results"]["without_ru_only_sites"]["baseline"]
    assert ru["recall"] == pytest.approx(4 * 0.75 / 5)
    claim = report["results"]["claim"]
    assert claim["gain"][0] == pytest.approx(claim["model"]["f1"] - base["f1"])
    assert report["verdict"] == verdict(claim["gain"])
    assert json.loads((folder / "reading.json").read_text(encoding="utf-8")) == report
    assert (folder / "reading.json").stat().st_mode & 0o222 == 0
    with np.load(folder / "reading_counts.npz") as saved:
        assert len(saved.files) == 32
        c = Counts(
            *(saved[f"claim_model_{f}"] for f in ("same", "different", "undecided", "relatives"))
        )
        assert score(c) == claim["model"]
    printed = capsys.readouterr().out
    assert "VERDICT" in printed
    assert not re.search("kinoserial|some-title", printed)
    with pytest.raises(TablesError, match="already been read"):
        _read(design, folder)


def test_a_site_without_relatives_is_no_family(world, tmp_path):
    design, folder = world
    source = design.tables["addresses"]
    rows = duckdb.execute(f"SELECT domain, url FROM read_parquet('{source}')").fetchall()
    first = "kinoserial0.com"
    changed = [[d, u.replace("some-title", "another-one") if d == first else u] for d, u in rows]
    _write(tmp_path / "urls.parquet", "domain VARCHAR, url VARCHAR", changed)
    design = replace(design, tables={**design.tables, "addresses": str(tmp_path / "urls.parquet")})
    t = _read(design, folder)["truth"]
    assert (t["families_of_several"], t["sites_with_relatives"], t["largest_family"]) == (6, 35, 6)


def test_labels_reach_the_right_sites(world):
    _, folder = world
    labels, chosen = reading.load_labels(DESIGN, folder, 36)
    choice = json.loads((folder / "fit_main" / "choice.json").read_text(encoding="utf-8"))
    assert chosen["claim"] == choice["claim"]
    assert {chosen["claim"].split("_")[0], chosen["other"].split("_")[0]} == {"kmeans", "dbscan"}
    dropped = [i for i in range(36) if i % 6 == 5]
    assert (labels["without_ru_only_sites"][dropped] == -1).all()
    rows = np.load(folder / "sites_without_ru_only_sites.npy")
    saved = np.load(folder / "fit_without_ru_only_sites" / f"{chosen['without_ru_only_sites']}.npy")
    assert np.array_equal(labels["without_ru_only_sites"][rows], saved)


def test_a_dry_run_does_not_open_the_addresses(world, monkeypatch, capsys):
    design, folder = world

    def refuse(*args, **kwargs):
        raise AssertionError("addresses opened")

    monkeypatch.setattr(reading, "read_addresses", refuse)
    assert _read(design, folder, dry_run=True) is None
    assert "were not opened" in capsys.readouterr().out
    assert not (folder / "truth.npz").exists()


def test_the_truth_and_the_counts_are_saved_before_any_score(world, monkeypatch):
    design, folder = world

    def stop(*args):
        assert (folder / "truth.npz").is_file() and (folder / "reading_counts.npz").is_file()
        raise RuntimeError("scored")

    monkeypatch.setattr(reading, "score", stop)
    monkeypatch.setattr(reading, "gain", stop)
    with pytest.raises(RuntimeError, match="scored"):
        _read(design, folder)
    assert not (folder / "reading.json").exists()


def _edit(path, **changes):
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, **changes}), encoding="utf-8")


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda f: (f / "fit_main" / "choice.json").unlink(), "finish the main run"),
        (lambda f: (f / "fit_names_only" / "choice.json").unlink(), "finish the side checks"),
        (lambda f: (f / "baseline.json").unlink(), "build the baseline"),
        (lambda f: _edit(f / "baseline.json", design_sha256="x"), "baseline does not belong"),
        (lambda f: _edit(f / "baseline.json", sites_record_sha256="x"), "baseline does not belong"),
        (lambda f: (f / "baseline.parquet").write_bytes(b"x"), "baseline does not belong"),
        (lambda f: _edit(f / "inputs.json", design_sha256="x"), "inputs do not belong"),
        (lambda f: _edit(f / "inputs.json", sites_record_sha256="x"), "inputs do not belong"),
        (lambda f: _edit(f / "fit_main" / "choice.json", design_sha256="x"), "clusters do not"),
        (lambda f: _edit(f / "fit_main" / "choice.json", inputs_sha256="x"), "clusters do not"),
        (lambda f: np.save(f / "sites_main.npy", np.arange(36)[::-1]), "differs from its record"),
        (lambda f: (f / "site_domains.parquet").write_bytes(b"x"), "differs from its record"),
        (
            lambda f: [np.save(p, np.zeros(36, int)) for p in (f / "fit_main").glob("*.npy")],
            "differs from its record",
        ),
    ],
)
def test_anything_out_of_place_stops_before_the_truth(world, monkeypatch, damage, message):
    design, folder = world
    monkeypatch.setattr(reading, "read_addresses", None)
    damage(folder)
    with pytest.raises(TablesError, match=message):
        _read(design, folder)


def test_a_check_with_another_method_is_refused(world):
    design, folder = world
    path = folder / "fit_names_only" / "choice.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    method = data["claim"].split("_")[0]
    data["dbscan" if method == "kmeans" else "kmeans"] = data.pop(method)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(TablesError, match="names_only: the clusters do not belong"):
        _read(design, folder)


def test_missing_addresses_and_an_empty_truth_stop(world, tmp_path):
    design, folder = world
    for name, message in (("none.parquet", "input not found"), ("few.parquet", "no two sites")):
        if name == "few.parquet":
            _write(
                tmp_path / name,
                "domain VARCHAR, url VARCHAR",
                [["x.com", "https://x.com/12345-some-title"]],
            )
        changed = replace(design, tables={**design.tables, "addresses": str(tmp_path / name)})
        with pytest.raises(TablesError, match=message):
            _read(changed, folder)

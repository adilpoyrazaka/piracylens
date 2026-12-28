"""Tests for the hand check: the draw, the page and the comparison."""

import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import duckdb
import numpy as np
import pytest
from scipy import sparse

from piracylens.cluster import baseline, fit, hand_check, inputs
from piracylens.cluster.hand_check import (
    agreement,
    compare,
    draw,
    draw_pairs,
    hidden_words,
    hide,
    readable,
)
from piracylens.cluster.hand_check_page import make_page
from piracylens.cluster.hand_check_rules import load_rules
from piracylens.cluster.preregistration import Bootstrap, KMeansGrid, NameBlock
from piracylens.cluster.reading import read_once
from piracylens.cluster.tables import TablesError, sha256
from piracylens.cluster.truth import Truth

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DESIGN = CONFIGS / "cluster_preregistration.yaml"
RULES = load_rules(CONFIGS / "cluster_hand_check.yaml", DESIGN)[0]


def _write(path, columns, rows):
    con = duckdb.connect()
    con.execute(f"CREATE TABLE t ({columns})")
    con.executemany(f"INSERT INTO t VALUES ({', '.join('?' * len(rows[0]))})", rows)
    con.execute(f"COPY t TO '{path}' (FORMAT parquet)").fetchall()


# ---------------------------------------------------------------- the draw


def _truth(families, shared=()):
    """Sites in families whose members are all relatives; `shared` pairs have one address."""
    n = sum(families)
    family = np.repeat(np.arange(len(families)), families)
    first, second = np.where(np.triu(family[:, None] == family[None], 1))
    table = np.zeros((n, len(families) + len(shared)), dtype=np.int32)
    table[np.arange(n), family] = 1
    for k, (a, b) in enumerate(shared):
        table[[a, b], len(families) + k] = 1
    return Truth(np.arange(n), sparse.csr_array(table), first, second, family)


def test_the_draw_follows_the_rules():
    t = _truth([30] + [2] * 20 + [1] * 60)
    everyone, nobody = np.zeros(130, dtype=int), np.full(130, -1)
    for seed in range(5):
        pairs = draw_pairs(t, [everyone, nobody], 10, 12, seed)
        assert Counter(w for _, _, w in pairs) == {"same": 10, "different": 12}
        families = []
        for a, b, answer in pairs:
            assert a != b
            assert (t.family[a] == t.family[b]) == (answer == "same")
            families += {t.family[a], t.family[b]}
        assert len(families) == len(set(families))
    assert draw_pairs(t, [everyone], 10, 12, 0) == draw_pairs(t, [everyone], 10, 12, 0)
    assert draw_pairs(t, [everyone], 10, 12, 0) != draw_pairs(t, [everyone], 10, 12, 1)


def test_neither_the_order_nor_the_side_gives_the_answer_away():
    t = _truth([2] * 60 + [1] * 100)
    first_half, lower_first = [], []
    for seed in range(40):
        pairs = draw_pairs(t, [np.zeros(220, dtype=int)], 20, 20, seed)
        first_half.append(sum(w == "same" for _, _, w in pairs[:20]))
        lower_first += [a < b for a, b, w in pairs if w == "same"]
    assert 8 < np.mean(first_half) < 12
    assert 0.4 < np.mean(lower_first) < 0.6


def test_sites_are_drawn_evenly_and_not_by_their_number_of_pairs():
    # One family of 30 holds 435 of 455 pairs, but only 30 of 70 sites.
    t = _truth([30] + [2] * 20)
    hits = sum(
        any(t.family[a] == 0 for a, _, _ in draw_pairs(t, [], 1, 0, seed)) for seed in range(400)
    )
    assert 0.35 < hits / 400 < 0.51


def test_different_pairs_were_joined_and_share_nothing():
    # Sites 0-3 stand in one cluster; 0 and 1 share an address, 4 is in no cluster.
    t = _truth([1] * 6, shared=[(0, 1)])
    one, two = np.array([0, 0, 0, 0, -1, -1]), np.array([-1, -1, -1, 0, -1, 0])
    seen = {
        frozenset(pair[:2]) for seed in range(80) for pair in draw_pairs(t, [one, two], 0, 1, seed)
    }
    assert seen == {frozenset(p) for p in [(0, 2), (0, 3), (1, 2), (1, 3), (2, 3), (3, 5)]}


def test_a_site_is_never_paired_with_itself():
    # The usual case: a site whose addresses nobody else has shares nothing, not even with itself.
    t = replace(_truth([1, 1]), addresses=sparse.csr_array((2, 3), dtype=np.int32))
    for seed in range(10):
        assert {*draw_pairs(t, [np.zeros(2, dtype=int)], 0, 1, seed)[0][:2]} == {0, 1}


def test_a_draw_without_enough_pairs_stops():
    with pytest.raises(TablesError, match="only 2 of 3 pairs could be drawn: same"):
        draw_pairs(_truth([5, 2, 1]), [], 3, 0, 0)
    with pytest.raises(TablesError, match="only 0 of 1 pairs could be drawn: different"):
        draw_pairs(_truth([2, 1]), [np.full(3, -1)], 0, 1, 0)


# ---------------------------------------------------------------- text


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("/48213-%D1%84%D0%B8%D0%BB%D1%8C%D0%BC", "/48213-фильм"),
        ("/48213-%FF-title", "/48213-%FF-title"),
        ("/a%0Ab\u202ec\u200bd", "/a\\u000ab\\u202ec\\u200bd"),
        ("/plain-48213", "/plain-48213"),
    ],
)
def test_addresses_are_readable(path, text):
    assert readable(path) == text


def test_site_names_are_hidden():
    words = hidden_words("Kino-24", "co.uk", 4) | hidden_words("abc", "com", 4)
    assert words == {"Kino-24.co.uk", "Kino-24", "Kino", "abc.com"}
    assert hide("/watch-on-KINO-24.co.uk/kino-24/kinofilm/abc/abc.com", words) == (
        "/watch-on-[site]/[site]/[site]film/abc/[site]"
    )
    assert hidden_words("co.uk", "", 4) == {"co.uk"}
    assert hidden_words("123456", "com", 4) == {"123456.com", "123456"}
    assert hide("/a.b/axb", {"a.b"}) == "/[site]/axb"


def test_the_page_escapes_everything_and_has_no_link():
    evil = '/1234"><script>alert(1)</script><a href="https://x.com">x</a>&amp;'
    page = make_page([{"a": [evil], "b": ["/ok"]}], "f" * 64, {"same": "<b>", "different": "d"})
    assert page.count("<script") == 1
    assert "&lt;script&gt;alert(1)" in page and "&amp;amp;" in page
    assert not re.search(r"<a\b|<img|<link|src=", page)
    assert "default-src 'none'" in page and "unsafe-inline" not in page
    assert "<b>same</b>: &lt;b&gt;" in page


# ---------------------------------------------------------------- the comparison


def test_the_agreement_by_hand():
    answers = ["same"] * 4 + ["different"] * 3
    labels = {
        "person": ["same", "same", "different", "cannot_tell", "different", "same", "different"],
        "ai_model": ["same", "different", "different", "same"] + ["cannot_tell"] * 3,
    }
    r = agreement(answers, labels, 0.95)
    person = r["same"]["rule_against"]["person"]
    assert (person["agree"], person["decided"], person["cannot_tell"]) == (2, 3, 1)
    assert person["share"] == pytest.approx(2 / 3)
    assert r["same"]["rule_against"]["ai_model"]["agree"] == 2
    person = r["different"]["rule_against"]["person"]
    assert (person["agree"], person["decided"], person["cannot_tell"]) == (2, 3, 0)
    nothing = r["different"]["rule_against"]["ai_model"]
    assert (nothing["decided"], nothing["share"], nothing["cannot_tell"]) == (0, None, 3)
    between = r["same"]["between_labellers"]
    assert (between["agree"], between["decided"], between["not_decided_by_both"]) == (2, 3, 1)
    assert r["different"]["between_labellers"]["not_decided_by_both"] == 3


def test_the_interval_is_wilson():
    r = agreement(["same"] * 50, {"person": ["same"] * 45 + ["different"] * 5}, 0.95)
    # Known values for 45 of 50.
    assert r["same"]["rule_against"]["person"]["interval"] == pytest.approx(
        [0.786, 0.957], abs=5e-4
    )


# ---------------------------------------------------------------- the commands


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Eight address families of four sites and eight name pairs of unrelated sites."""
    root = tmp_path_factory.mktemp("world")
    folder = root / "cluster"
    folder.mkdir()
    rng = np.random.default_rng(0)
    words = ["kinoserial", "filmonline", "dramahub", "animeplay"]
    words += ["sportlive", "moviezone", "tvstream", "cartoons"]
    names = [f"{words[i // 4]}{'xyzw'[i % 4] * 3}" for i in range(32)]
    names += [f"lonely{'abcdefgh'[k // 2]}q{k % 2 + 1}" for k in range(16)]
    n = len(names)
    sites = [[i, f"{x}.com", x, "com", False, 1, 10, i % 4 == 3] for i, x in enumerate(names)]
    _write(
        folder / "sites.parquet",
        "site_id BIGINT, site VARCHAR, name VARCHAR, ending VARCHAR, on_platform BOOLEAN, "
        "domains BIGINT, requests BIGINT, ru_only BOOLEAN",
        sites,
    )
    _write(
        folder / "site_quarters.parquet",
        "site_id BIGINT, quarter INTEGER, requests BIGINT",
        [[i, (i // 4) % 20, 10] for i in range(n)],
    )
    _write(
        folder / "site_groups.parquet",
        "site_id BIGINT, owner_group VARCHAR, requests BIGINT",
        [[i, f"g{i // 4}", 10] for i in range(n)],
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
    urls = []
    for i, name in enumerate(names):
        start = 10000 + 100 * (i // 4 if i < 32 else i)
        for k in rng.choice(14, 12, replace=False).tolist():
            urls.append([f"{name}.com", f"https://{name}.com/{start + k}-title-at-{name.upper()}"])
            urls.append([f"{name}.com", f"https://{name}.com/{start + k}-some-title"])
    _write(root / "urls.parquet", "domain VARCHAR, url VARCHAR", urls)
    _, p = load_rules(CONFIGS / "cluster_hand_check.yaml", DESIGN)
    design = replace(
        p,
        tables={**p.tables, "addresses": str(root / "urls.parquet")},
        name=NameBlock((2, 4), 2, 5, 0),
        common_endings=2,
        kmeans=KMeansGrid((6, 12), 48, 20, 0),
        dbscan=replace(p.dbscan, distances=(0.3, 0.5)),
        bootstrap=Bootstrap(1000, 0),
        hand_check=replace(p.hand_check, same_pairs=5, different_pairs=6),
    )
    inputs.build(design, DESIGN, folder)
    baseline.build(design, DESIGN, folder)
    for variant in (fit.MAIN, *fit.CHECKS):
        fit.run(design, DESIGN, folder, variant=variant)
    read_once(design, DESIGN, folder, threads=2, memory_limit="1GB")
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


def _draw(design, folder):
    return draw(RULES, design, DESIGN, folder, threads=2, memory_limit="1GB")


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_draw_writes_the_page_and_keeps_the_answers_apart(world, capsys):
    design, folder = world
    before = {p: sha256(p) for p in folder.rglob("*") if p.is_file()}
    hashes = _draw(design, folder)
    out = folder / "hand_check"
    assert {p: sha256(p) for p in before} == before
    assert sorted(p.name for p in out.iterdir()) == ["answers.json", "pairs.html", "pairs.json"]
    assert all(sha256(out / name) == value for name, value in hashes.items())
    pairs, answers = _load(out / "pairs.json")["pairs"], _load(out / "answers.json")
    assert answers["pairs_sha256"] == hashes["pairs.json"]
    assert Counter(a["rule"] for a in answers["pairs"]) == {"same": 5, "different": 6}
    names = duckdb.execute(
        f"SELECT name FROM read_parquet('{folder / 'sites.parquet'}') ORDER BY site_id"
    ).fetchall()
    source = design.tables["addresses"]
    for pair, answer in zip(pairs, answers["pairs"], strict=True):
        assert set(pair) == {"a", "b"}
        for side, site in zip("ab", answer["site_ids"], strict=True):
            assert len(pair[side]) == 20 and pair[side] == sorted(pair[side])
            real = duckdb.execute(
                f"SELECT url FROM read_parquet('{source}') WHERE domain = ?",
                [f"{names[site][0]}.com"],
            ).fetchall()
            possible = {
                re.sub(names[site][0], "[site]", u.split(".com", 1)[1], flags=re.IGNORECASE)
                for (u,) in real
            }
            assert set(pair[side]) <= possible
        assert bool(answer["joined_by"]) or answer["rule"] == "same"
    text = (out / "pairs.json").read_text() + (out / "pairs.html").read_text()
    printed = capsys.readouterr().out
    for (name,) in names:
        assert name not in text.lower() and name not in printed
    # Nothing but the count, the hashes and the warning, so no answer can slip out.
    assert printed.splitlines() == [
        "11 pairs drawn and shuffled; the truth is the one of the reading",
        *(f"{value}  {name}" for name, value in hashes.items()),
        "Do not open answers.json before both label files are finished.",
    ]
    assert all(path.stat().st_mode & 0o222 == 0 for path in out.iterdir())
    with pytest.raises(TablesError, match="already been drawn"):
        _draw(design, folder)


def test_shared_addresses_come_first_together(world, tmp_path):
    # Two sites with 400 addresses each, 200 of them shared. Two separate choices of 20 would
    # share about 1; the same order for both sites shows several.
    design, _ = world
    folder = tmp_path / "two"
    folder.mkdir()
    _write(folder / "sites.parquet", "site_id BIGINT, site VARCHAR", [[0, "a.com"], [1, "b.com"]])
    _write(
        folder / "site_domains.parquet",
        "domain VARCHAR, site VARCHAR",
        [["a.com", "a.com"], ["b.com", "b.com"]],
    )
    ranges = {"a": range(400), "b": range(200, 600)}
    urls = [[f"{s}.com", f"{s}.com/{10000 + k}-some-title"] for s, r in ranges.items() for k in r]
    _write(folder / "u.parquet", "domain VARCHAR, url VARCHAR", urls * 2)
    both = hand_check.read_shown(folder / "u.parquet", folder, design, [1, 0], 2, "1GB")
    assert [len(set(both[s])) for s in (0, 1)] == [20, 20]
    assert len(set(both[0]) & set(both[1])) >= 4
    # The choice for a site does not depend on which other site is asked for.
    alone = hand_check.read_shown(folder / "u.parquet", folder, design, [0], 2, "1GB")
    assert set(alone[0]) == set(both[0])


def _edit(path, **changes):
    path.chmod(0o644)
    path.write_text(json.dumps({**_load(path), **changes}), encoding="utf-8")


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda f: (f / "reading.json").unlink(), "read the truth first"),
        (lambda f: (f / "truth.npz").write_bytes(b"x"), "differs from the reading"),
        (lambda f: _edit(f / "reading.json", design_sha256="x"), "reading does not belong"),
        (lambda f: _edit(f / "reading.json", chosen={}), "reading does not belong"),
        (lambda f: (f / "site_domains.parquet").write_bytes(b"x"), "differs from its record"),
        (lambda f: (f / "baseline.json").unlink(), "build the baseline"),
    ],
)
def test_anything_out_of_place_stops_before_the_addresses(world, monkeypatch, damage, message):
    design, folder = world
    monkeypatch.setattr(hand_check, "read_addresses", None)
    damage(folder)
    with pytest.raises(TablesError, match=message):
        _draw(design, folder)
    assert not (folder / "hand_check").exists()


def test_another_truth_than_the_one_of_the_reading_stops(world):
    design, folder = world
    changed = replace(design, truth=replace(design.truth, min_shared=24))
    with pytest.raises(TablesError, match="differs from the saved one"):
        _draw(changed, folder)
    assert not (folder / "hand_check").exists()


def _labels(folder, tmp_path, who, given=None, **changes):
    out = folder / "hand_check"
    rule = [p["rule"] for p in _load(out / "answers.json")["pairs"]]
    data = {
        "pairs_sha256": sha256(out / "pairs.json"),
        "labeller": who,
        "labels": {str(i + 1): label for i, label in enumerate(given or rule)},
    }
    path = tmp_path / f"{who}.json"
    path.write_text(json.dumps({**data, **changes}), encoding="utf-8")
    return path


def test_the_comparison_reports_once(world, tmp_path, capsys):
    design, folder = world
    _draw(design, folder)
    files = {
        "person": _labels(folder, tmp_path, "person"),
        "ai_model": _labels(folder, tmp_path, "ai_model", ["same"] * 11),
    }
    report = compare(RULES, files, folder)
    halves = report["halves"]
    assert halves["same"]["rule_against"]["person"]["share"] == 1
    assert halves["different"]["rule_against"]["ai_model"]["agree"] == 0
    assert halves["different"]["between_labellers"]["agree"] == 0
    assert halves["same"]["between_labellers"]["agree"] == 5
    assert report["labels_sha256"] == {who: sha256(path) for who, path in files.items()}
    assert _load(folder / "hand_check" / "agreement.json") == report
    assert "different | rule and ai_model | 0 | 6 | 0.000 [0.000, " in capsys.readouterr().out
    with pytest.raises(TablesError, match="already been compared"):
        compare(RULES, files, folder)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"labeller": "person"}, "not of 'ai_model'"),
        ({"pairs_sha256": "x"}, "other pairs"),
        ({"labels": {"1": "same"}}, "one label for each"),
        ({"labels": {str(i + 1): "maybe" for i in range(11)}}, "unknown label"),
        ({"note": "x"}, "not a labels file"),
    ],
)
def test_unfinished_or_foreign_labels_stop_before_the_answers(world, tmp_path, changes, message):
    design, folder = world
    _draw(design, folder)
    files = {
        "person": _labels(folder, tmp_path, "person"),
        "ai_model": _labels(folder, tmp_path, "ai_model", **changes),
    }
    # Unreadable answers prove that they were not opened.
    answers = folder / "hand_check" / "answers.json"
    answers.chmod(0o644)
    answers.write_text("closed", encoding="utf-8")
    with pytest.raises(TablesError, match=message):
        compare(RULES, files, folder)
    assert not (folder / "hand_check" / "agreement.json").exists()


def test_both_label_files_are_needed(world, tmp_path):
    design, folder = world
    with pytest.raises(TablesError, match="draw the pairs first"):
        compare(RULES, {}, folder)
    _draw(design, folder)
    with pytest.raises(TablesError, match="person, ai_model are needed"):
        compare(RULES, {"person": _labels(folder, tmp_path, "person")}, folder)
    missing = {"person": tmp_path / "none.json", "ai_model": tmp_path / "none.json"}
    with pytest.raises(TablesError, match="not found"):
        compare(RULES, missing, folder)

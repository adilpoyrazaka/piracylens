"""Tests for the inputs of the clustering, the name baseline and the reading of site tables."""

import json
from dataclasses import replace
from pathlib import Path

import duckdb
import numpy as np
import pytest

from piracylens.cluster import baseline, inputs
from piracylens.cluster.baseline import name_families, size_table
from piracylens.cluster.inputs import count_block, ending_block, make_inputs, name_block
from piracylens.cluster.preregistration import NameBlock, load_preregistration
from piracylens.cluster.tables import TablesError, load_tables, quarter_count, sha256

DESIGN = Path(__file__).resolve().parents[1] / "configs" / "cluster_preregistration.yaml"

# name, ending, only the Russian market, {quarter: requests}, {owner group: requests}
SITES = [
    ("kinofilm1", "ru", True, {0: 6, 1: 4}, {"b": 10}),
    ("kinofilm22", "to", False, {0: 3, 1: 4}, {"a": 3, "b": 4}),
    ("serialhd", "ru", False, {23: 12}, {"c": 12}),
    ("serialhds", "com", False, {23: 10}, {"a": 10}),
    ("qq", "ru", False, {5: 10}, {"a": 10}),
    ("filmkino", "com", True, {2: 10}, {"b": 10}),
]


@pytest.fixture
def design():
    """The repo design, scaled down to a handful of sites."""
    p = load_preregistration(DESIGN)
    return replace(p, name=NameBlock((2, 4), 2, 3, 0), common_endings=2)


def _write(folder, sites=SITES, shift=0):
    folder.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE s (site_id BIGINT, site VARCHAR, name VARCHAR, ending VARCHAR, "
        "on_platform BOOLEAN, domains BIGINT, requests BIGINT, ru_only BOOLEAN)"
    )
    con.execute("CREATE TABLE q (site_id BIGINT, quarter INTEGER, requests BIGINT)")
    con.execute("CREATE TABLE g (site_id BIGINT, owner_group VARCHAR, requests BIGINT)")
    for i, (name, ending, ru_only, quarters, groups) in enumerate(sites):
        row = [
            i + shift,
            f"{name}.{ending}",
            name,
            ending,
            False,
            1,
            sum(quarters.values()),
            ru_only,
        ]
        con.execute("INSERT INTO s VALUES (?, ?, ?, ?, ?, ?, ?, ?)", row)
        con.executemany("INSERT INTO q VALUES (?, ?, ?)", [[i, *x] for x in quarters.items()])
        con.executemany("INSERT INTO g VALUES (?, ?, ?)", [[i, *x] for x in groups.items()])
    files = {}
    for table, name in (("s", "sites"), ("q", "site_quarters"), ("g", "site_groups")):
        path = folder / f"{name}.parquet"
        con.execute(f"COPY {table} TO '{path}' (FORMAT parquet)").fetchall()
        files[path.name] = sha256(path)
    record = {"design_sha256": sha256(DESIGN), "files": files}
    (folder / "sites.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


@pytest.fixture
def tables(tmp_path, design):
    return load_tables(design, DESIGN, _write(tmp_path / "c"))


def test_tables_are_read_in_order(tables, design):
    assert tables.name[:2] == ("kinofilm1", "kinofilm22")
    assert tables.ru_only.tolist() == [True, False, False, False, False, True]
    assert tables.requests.tolist() == [10, 7, 12, 10, 10, 10]
    assert tables.group_names == ("a", "b", "c")
    assert quarter_count(design) == 24


def test_blocks_have_the_weights_of_the_design(tables, design):
    x = make_inputs(design, tables, "main")
    assert list(x.blocks) == ["name", "activity", "owner_groups", "ending"]
    assert [b - a for a, b in x.blocks.values()] == [3, 24, 3, 3]
    for block, (a, b) in x.blocks.items():
        squared = (x.matrix[:, a:b] ** 2).sum(axis=1)
        assert squared == pytest.approx(design.weights[block], abs=1e-5)
    assert x.matrix.dtype == np.float32
    # Every site has length one, so no two sites can be further apart than 2.
    assert (x.matrix**2).sum(axis=1) == pytest.approx(1.0, abs=1e-5)


def test_activity_and_owner_groups_follow_the_shares(tables, design):
    x = make_inputs(design, tables, "main")
    row = x.sites.tolist().index(1)
    a, b = x.blocks["activity"]
    assert x.matrix[row, a : a + 2] == pytest.approx(np.sqrt(0.2) * np.array([0.6, 0.8]))
    assert x.matrix[row, a + 2 : b] == pytest.approx(0)
    a, b = x.blocks["owner_groups"]
    assert x.matrix[row, a:b] == pytest.approx(np.sqrt(0.2) * np.array([0.6, 0.8, 0]))


def test_volume_alone_makes_no_difference():
    small = (np.array([0, 0]), np.array([0, 1]), np.array([1, 2]))
    large = (np.array([0, 0]), np.array([0, 1]), np.array([100, 200]))
    assert count_block(small, 1, 3) == pytest.approx(count_block(large, 1, 3))


def test_common_endings_get_their_own_column():
    block, kept = ending_block(["ru", "to", "com", "ru", "com", "xyz"], 2)
    assert kept == ("com", "ru")
    assert block.tolist() == [[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]]


def test_a_name_without_a_known_ngram_is_left_out(tables, design):
    x = make_inputs(design, tables, "main")
    assert x.without_known_ngram == 1
    assert x.sites.tolist() == [0, 1, 2, 3, 5]
    assert len(x.matrix) == 5


def test_ngrams_know_where_a_name_starts_and_ends():
    # With the edges: " a", "ab", "b ". Without them only "ab" would be left.
    block, known, ngrams, _ = name_block(["ab", "ab", "ab", "zz"], NameBlock((2, 2), 2, 2, 0))
    assert ngrams == 3
    assert known.tolist() == [True, True, True, False]
    assert np.linalg.norm(block, axis=1) == pytest.approx([1, 1, 1, 0])


def test_a_reduced_name_has_length_one():
    names = ["abcd", "abce", "abxy", "xyab", "xyzz", "zzab"]
    block, known, ngrams, _ = name_block(names, NameBlock((2, 3), 2, 2, 0))
    assert known.all() and ngrams > 2
    assert np.linalg.norm(block, axis=1) == pytest.approx(1)


def test_similar_names_are_closer(tables, design):
    m = make_inputs(design, tables, "names_only").matrix
    assert np.linalg.norm(m[0] - m[1]) < 0.7 < np.linalg.norm(m[0] - m[2])


def test_names_only_holds_the_name_block_alone(tables, design):
    x = make_inputs(design, tables, "names_only")
    assert x.blocks == {"name": (0, 3)} and x.endings == ()
    assert (x.matrix**2).sum(axis=1) == pytest.approx(1.0, abs=1e-5)


def test_russian_only_sites_are_dropped_and_everything_is_counted_again(tables, design):
    x = make_inputs(design, tables, "without_ru_only_sites")
    # "kinofilm22" shares its n-grams with dropped sites only, so it has no known one left.
    assert x.sites.tolist() == [2, 3]
    assert x.without_known_ngram == 2
    assert x.endings == ("ru", "com")
    # The counts still belong to the same sites: serialhd in the last quarter and group c.
    (q0, q1), (g0, g1) = x.blocks["activity"], x.blocks["owner_groups"]
    assert x.matrix[0, q0:q1].argmax() == 23 and x.matrix[1, q0:q1].argmax() == 23
    assert x.matrix[0, g0:g1].argmax() == 2 and x.matrix[1, g0:g1].argmax() == 0
    assert make_inputs(design, tables, "main").ngrams > x.ngrams


def test_an_unknown_variant_is_refused(tables, design):
    with pytest.raises(ValueError, match="unknown variant"):
        make_inputs(design, tables, "all")


def test_the_command_writes_matching_files(tmp_path, design, capsys):
    folder = _write(tmp_path / "c")
    record = inputs.build(design, DESIGN, folder)
    assert list(record["variants"]) == ["main", "names_only", "without_ru_only_sites"]
    for variant, info in record["variants"].items():
        matrix = np.load(folder / f"inputs_{variant}.npy")
        assert len(matrix) == len(np.load(folder / f"sites_{variant}.npy")) == info["rows"]
        for name, digest in info["files"].items():
            assert sha256(folder / name) == digest
    assert json.loads((folder / "inputs.json").read_text(encoding="utf-8")) == record
    assert record["sites_record_sha256"] == sha256(folder / "sites.json")
    assert 0 < record["variants"]["main"]["name_variance_kept"] <= 1.0001
    assert "kino" not in capsys.readouterr().out


def test_a_value_that_is_not_a_number_stops_the_command(tmp_path, design, monkeypatch):
    def broken(*args):
        x = make_inputs(*args)
        x.matrix[0, 0] = np.nan
        return x

    monkeypatch.setattr(inputs, "make_inputs", broken)
    folder = _write(tmp_path / "c")
    with pytest.raises(TablesError, match="not a number"):
        inputs.build(design, DESIGN, folder)
    assert not (folder / "inputs.json").exists()


def test_two_builds_give_the_same_inputs(tables, design):
    first, second = (make_inputs(design, tables, "main").matrix for _ in range(2))
    assert np.array_equal(first, second)


def test_changed_tables_or_design_are_refused(tmp_path, design):
    with pytest.raises(TablesError, match="build the site tables first"):
        load_tables(design, DESIGN, tmp_path)
    folder = _write(tmp_path / "c")
    other = tmp_path / "other.yaml"
    other.write_text("x: 1\n", encoding="utf-8")
    with pytest.raises(TablesError, match="another design"):
        load_tables(design, other, folder)
    for name in ("sites", "site_quarters", "site_groups"):
        folder = _write(tmp_path / name)
        with (folder / f"{name}.parquet").open("ab") as f:
            f.write(b"x")
        with pytest.raises(TablesError, match="differs from its record"):
            load_tables(design, DESIGN, folder)
    with pytest.raises(TablesError, match="without gaps"):
        load_tables(design, DESIGN, _write(tmp_path / "shift", shift=1))


@pytest.mark.parametrize("quarter", [-1, 24])
def test_a_quarter_outside_the_window_is_refused(tmp_path, design, quarter):
    sites = [*SITES, ("late", "ru", False, {quarter: 10}, {"a": 10})]
    with pytest.raises(TablesError, match="outside the quarters"):
        load_tables(design, DESIGN, _write(tmp_path / "c", sites))


def test_the_name_rule():
    names = ["kino1", "film", "kino22", "123", "456", "ki-no", "1film2", "Kino", "x"]
    assert name_families(names).tolist() == [0, 1, 0, -1, -1, -1, 1, -1, -1]
    assert name_families(["a", "b"]).tolist() == [-1, -1]


def test_family_sizes_are_counted():
    families = np.array([0] * 2 + [1] * 5 + [2] * 101 + [3] * 2 + [-1] * 7 + [4] * 20 + [5] * 21)
    assert size_table(families) == [
        ("2", 2, 4),
        ("3-5", 1, 5),
        ("6-20", 1, 20),
        ("21-100", 1, 21),
        ("101+", 1, 101),
    ]


def test_the_baseline_command(tmp_path, design, capsys):
    folder = _write(tmp_path / "c")
    record = baseline.build(design, DESIGN, folder)
    rows = duckdb.execute(f"SELECT * FROM read_parquet('{folder / 'baseline.parquet'}')").fetchall()
    assert rows == [(0, 0), (1, 0), (2, -1), (3, -1), (4, -1), (5, -1)]
    assert (record["families"], record["sites_in_families"], record["largest_family"]) == (1, 2, 2)
    assert record["files"]["baseline.parquet"] == sha256(folder / "baseline.parquet")
    printed = capsys.readouterr().out
    assert "1 name families hold 2 of 6 sites (33.3%)" in printed and "kino" not in printed


def test_a_baseline_without_any_family(tmp_path, design):
    record = baseline.build(design, DESIGN, _write(tmp_path / "c", SITES[2:]))
    assert (record["families"], record["sites_in_families"], record["largest_family"]) == (0, 0, 0)

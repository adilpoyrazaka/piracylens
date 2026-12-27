"""Tests for the clustering methods, their score and the choice of a setting."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from sklearn.cluster import DBSCAN

from piracylens.cluster import fit, methods
from piracylens.cluster.fit import choose, describe, run, settings
from piracylens.cluster.methods import centre_silhouette, dbscan_pairs, kmeans, renumber
from piracylens.cluster.preregistration import KMeansGrid, load_preregistration
from piracylens.cluster.tables import TablesError, sha256

DESIGN = Path(__file__).resolve().parents[1] / "configs" / "cluster_preregistration.yaml"


def _points(families, per_family, noise, seed=0, columns=12):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(families, columns))
    x = np.repeat(centres, per_family, axis=0)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    x = x + rng.normal(scale=noise, size=x.shape)
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


@pytest.mark.parametrize("buffer", [1, 5_000_000])
def test_dbscan_equals_the_library(monkeypatch, buffer):
    monkeypatch.setattr(methods, "_ROWS", 70)
    monkeypatch.setattr(methods, "_EDGE_ROWS", 30)
    monkeypatch.setattr(methods, "_EDGE_BUFFER", buffer)
    x = _points(60, 7, 0.09)[np.random.default_rng(1).permutation(420)]
    distances = [0.2, 0.3, 0.4, 0.5]
    found = dbscan_pairs(x, distances)
    seen = set()
    for d in distances:
        expected = DBSCAN(eps=d, min_samples=2, algorithm="brute").fit_predict(x)
        assert np.array_equal(found[d], renumber(expected))
        seen.add((found[d].max(), (found[d] == -1).sum()))
    assert len(seen) == 4


def test_dbscan_links_chains_and_leaves_loners():
    angle = np.array([0, 0.19, 0.38, 2.0])
    x = np.stack([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)
    assert dbscan_pairs(x, [0.2])[0.2].tolist() == [0, 0, 0, -1]
    assert dbscan_pairs(x, [0.1])[0.1].tolist() == [-1, -1, -1, -1]


def test_renumber_counts_by_first_appearance():
    assert renumber(np.array([7, -1, 3, 7, 5])).tolist() == [0, -1, 1, 0, 2]
    assert renumber(np.array([-1, -1])).tolist() == [-1, -1]


def test_kmeans_finds_clear_families_and_repeats_itself():
    x = _points(6, 40, 0.01)
    grid = KMeansGrid((6,), 100, 20, 0)
    labels = kmeans(x, 6, grid)
    assert np.array_equal(labels, kmeans(x, 6, grid))
    assert labels.min() == 0 and all(len(set(labels[i : i + 40])) == 1 for i in range(0, 240, 40))


def test_kmeans_passes_the_design_on(monkeypatch):
    got = {}

    class Fake:
        def __init__(self, **kwargs):
            got.update(kwargs)

        def fit_predict(self, x):
            return np.array([2, 2, 1])

    monkeypatch.setattr(methods, "MiniBatchKMeans", Fake)
    assert kmeans(np.zeros((3, 2)), 9, KMeansGrid((9,), 11, 12, 13)).tolist() == [0, 0, 1]
    assert got == {
        "n_clusters": 9,
        "batch_size": 11,
        "max_iter": 12,
        "random_state": 13,
        "n_init": 1,
    }


def _slow_score(x, labels, sites):
    x = x.astype(np.float64)
    ids = [c for c in np.unique(labels) if c != -1]
    centres = {c: x[labels == c].mean(axis=0) for c in ids}
    total = 0.0
    for point, c in zip(x, labels, strict=True):
        if c == -1 or (labels == c).sum() == 1:
            continue
        own = np.linalg.norm(point - centres[c])
        other = min(np.linalg.norm(point - centres[o]) for o in ids if o != c)
        total += (other - own) / max(own, other)
    return total / sites


def test_the_score_equals_a_direct_calculation(monkeypatch):
    monkeypatch.setattr(methods, "_ROWS", 16)
    x = _points(30, 8, 0.15)
    rng = np.random.default_rng(3)
    labels = renumber(np.where(rng.random(240) < 0.2, -1, np.repeat(np.arange(30), 8)))
    labels[labels == 4] = -1
    labels[np.flatnonzero(labels == -1)[0]] = 4
    assert (labels == 4).sum() == 1
    got = centre_silhouette(x, labels, 250)
    assert got == pytest.approx(_slow_score(x, labels, 250), abs=1e-6)
    assert 0.2 < got < 0.9


def test_the_score_works_for_more_clusters_than_one_block():
    x = _points(2100, 2, 0.05, columns=40)
    labels = np.repeat(np.arange(2100), 2)[np.random.default_rng(0).permutation(4200)]
    assert centre_silhouette(x, labels, 4200) == pytest.approx(
        _slow_score(x, labels, 4200), abs=1e-6
    )


def test_scores_that_are_zero():
    x = _points(2, 3, 0.05)
    assert centre_silhouette(x, np.full(6, -1), 6) == 0
    assert centre_silhouette(x, np.zeros(6, dtype=int), 6) == 0
    assert centre_silhouette(x, np.arange(6), 6) == 0
    same = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (4, 1))
    assert centre_silhouette(same, np.array([0, 0, 1, 1]), 4) == 0
    with pytest.raises(ValueError, match="more rows than sites"):
        centre_silhouette(x, np.arange(6), 5)


def test_ties_go_to_the_simpler_setting_and_to_kmeans():
    order = [("kmeans", 10), ("kmeans", 20), ("dbscan", 0.2), ("dbscan", 0.3)]
    names = [f"{m}_{v}" for m, v in order]
    pick = lambda *s: choose(dict(zip(names, s, strict=True)), order)
    assert pick(0.5, 0.5, 0.5, 0.5) == {
        "kmeans": "kmeans_10",
        "dbscan": "dbscan_0.2",
        "claim": "kmeans_10",
    }
    assert pick(0.1, 0.2, 0.3, 0.4)["claim"] == "dbscan_0.3"
    assert pick(0.1, 0.45, 0.3, 0.4) == {
        "kmeans": "kmeans_20",
        "dbscan": "dbscan_0.3",
        "claim": "kmeans_20",
    }


def test_settings_of_the_design():
    assert [f"{m}_{v}" for m, v in settings(load_preregistration(DESIGN))] == [
        "kmeans_1000",
        "kmeans_10000",
        "kmeans_50000",
        "dbscan_0.2",
        "dbscan_0.3",
        "dbscan_0.4",
        "dbscan_0.5",
    ]


def test_counts_of_a_clustering():
    assert describe(np.array([0, 0, 0, 1, 2, 2, -1]), 9) == {
        "clusters_of_several": 2,
        "sites_in_them": 5,
        "sites_alone": 4,
        "largest": 3,
    }
    assert describe(np.array([-1]), 1)["largest"] == 0


@pytest.fixture
def design():
    p = load_preregistration(DESIGN)
    return replace(
        p,
        kmeans=KMeansGrid((5, 20), 50, 20, 0),
        dbscan=replace(p.dbscan, distances=(0.2, 0.4)),
    )


def _folder(tmp_path, x=None):
    x = _points(20, 6, 0.03) if x is None else x
    variants = {}
    for variant, rows in (
        ("main", x),
        ("names_only", x[:, ::-1]),
        ("without_ru_only_sites", x[30:]),
    ):
        path = tmp_path / f"inputs_{variant}.npy"
        np.save(path, rows)
        variants[variant] = {
            "rows": len(rows),
            "without_known_ngram": 3,
            "files": {path.name: sha256(path)},
        }
    record = {"design_sha256": sha256(DESIGN), "variants": variants}
    (tmp_path / "inputs.json").write_text(json.dumps(record), encoding="utf-8")
    return tmp_path


def test_the_command_scores_everything_and_chooses(tmp_path, design, capsys):
    folder = _folder(tmp_path)
    choice = run(design, DESIGN, folder)
    out = folder / "fit_main"
    assert list(choice["scores"]) == ["kmeans_5", "kmeans_20", "dbscan_0.2", "dbscan_0.4"]
    x = np.load(folder / "inputs_main.npy")
    for name, score in choice["scores"].items():
        labels = np.load(out / f"{name}.npy")
        assert score == pytest.approx(_slow_score(x, labels, 123), abs=1e-6)
        record = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
        assert record["labels_sha256"] == sha256(out / f"{name}.npy")
        assert record["sites_alone"] + record["sites_in_them"] == 123
    assert choice["claim"] == max(choice["scores"], key=choice["scores"].get)
    assert json.loads((out / "choice.json").read_text(encoding="utf-8")) == choice
    assert "carries the claim" in capsys.readouterr().out


def test_a_second_run_continues(tmp_path, design, monkeypatch):
    folder = _folder(tmp_path)
    first = run(design, DESIGN, folder)
    (folder / "fit_main" / "kmeans_20.json").unlink()
    calls = []
    real = fit.kmeans
    monkeypatch.setattr(fit, "kmeans", lambda *a: calls.append(a[1]) or real(*a))
    monkeypatch.setattr(fit, "dbscan_pairs", lambda *a: calls.append("dbscan"))
    assert run(design, DESIGN, folder) == first
    assert calls == [20]


@pytest.mark.parametrize("damage", ["labels", "inputs"])
def test_old_or_damaged_results_are_not_reused(tmp_path, design, monkeypatch, damage):
    folder = _folder(tmp_path)
    run(design, DESIGN, folder)
    if damage == "labels":
        np.save(folder / "fit_main" / "kmeans_5.npy", np.zeros(120, dtype=np.int64))
    else:
        _folder(tmp_path, _points(20, 6, 0.03, seed=9))
    calls = []
    real = fit.kmeans
    monkeypatch.setattr(fit, "kmeans", lambda *a: calls.append(a[1]) or real(*a))
    run(design, DESIGN, folder)
    assert calls == ([5] if damage == "labels" else [5, 20])


def test_the_checks_run_the_claim_method_only(tmp_path, design, monkeypatch):
    folder = _folder(tmp_path)
    with pytest.raises(TablesError, match="finish the main run first"):
        run(design, DESIGN, folder, variant="names_only")
    main = run(design, DESIGN, folder)
    method = main["claim"].split("_")[0]
    for variant, sites in (("names_only", 123), ("without_ru_only_sites", 93)):
        choice = run(design, DESIGN, folder, variant=variant)
        assert choice["sites"] == sites
        assert list(choice["scores"]) == [n for n in main["scores"] if n.startswith(method)]
        assert choice["claim"] == choice[method]
        assert len(np.load(folder / f"fit_{variant}" / f"{choice['claim']}.npy")) == sites - 3
    path = folder / "fit_main" / "choice.json"
    other = "kmeans_5" if method == "dbscan" else "dbscan_0.2"
    path.write_text(json.dumps({**main, "claim": other}), encoding="utf-8")
    again = run(design, DESIGN, folder, variant="names_only")
    assert all(name.startswith(other.split("_")[0]) for name in again["scores"])
    path.write_text(json.dumps({**main, "design_sha256": "x"}), encoding="utf-8")
    with pytest.raises(TablesError, match="another design"):
        run(design, DESIGN, folder, variant="names_only")


def test_a_dry_run_clusters_nothing(tmp_path, design, monkeypatch, capsys):
    monkeypatch.setattr(fit, "kmeans", None)
    monkeypatch.setattr(fit, "dbscan_pairs", None)
    folder = _folder(tmp_path)
    assert run(design, DESIGN, folder, dry_run=True) is None
    assert not (folder / "fit_main").exists()
    assert "123 sites, 120 rows x 12 columns" in capsys.readouterr().out


def test_wrong_inputs_are_refused(tmp_path, design):
    with pytest.raises(TablesError, match="build the inputs first"):
        run(design, DESIGN, tmp_path)
    folder = _folder(tmp_path, 2 * _points(20, 6, 0.03))
    with pytest.raises(TablesError, match="length one"):
        run(design, DESIGN, folder)
    folder = _folder(tmp_path)
    np.save(folder / "inputs_main.npy", _points(20, 6, 0.03, seed=5))
    with pytest.raises(TablesError, match="differs from its record"):
        run(design, DESIGN, folder)
    folder = _folder(tmp_path)
    other = tmp_path / "other.yaml"
    other.write_text("x: 1\n", encoding="utf-8")
    with pytest.raises(TablesError, match="another design"):
        run(design, other, folder)


def test_every_distance_keeps_its_own_labels(tmp_path, design):
    x = _points(40, 6, 0.09)
    folder = _folder(tmp_path, x)
    run(design, DESIGN, folder)
    saved = {d: np.load(folder / "fit_main" / f"dbscan_{d}.npy") for d in (0.2, 0.4)}
    assert not np.array_equal(saved[0.2], saved[0.4])
    for d, labels in saved.items():
        assert np.array_equal(labels, dbscan_pairs(x, [d])[d])

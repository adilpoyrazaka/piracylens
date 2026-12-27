"""Run every setting of both clustering methods and choose by the score of the design.

The order of the settings is the tie break: KMeans before DBSCAN, and within a method the
simpler setting first. The truth is not read. For each setting the labels and a record are
saved in data/interim/cluster/fit_<variant>/, so an interrupted run continues where it stopped.
Once all settings are done, choice.json holds the scores, the best setting of each method and
the method that carries the claim.

With --checks the two side checks of the design are clustered the same way: the names alone, and
without the sites that only the Russian market reported. Only the method that carries the claim
runs, and its setting is chosen again.

Only counts and scores are printed, no names.

Usage (from the repo root; needs the inputs):
    python -m piracylens.cluster.fit --dry-run
    python -m piracylens.cluster.fit
    python -m piracylens.cluster.fit --checks
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from piracylens.cluster.methods import ALONE, centre_silhouette, dbscan_pairs, kmeans
from piracylens.cluster.preregistration import DEFAULT_PATH, Preregistration, load_preregistration
from piracylens.cluster.tables import TablesError, sha256

DEFAULT_FOLDER = Path("data/interim/cluster")
MAIN = "main"
CHECKS = ("names_only", "without_ru_only_sites")


def settings(design: Preregistration) -> list[tuple[str, float]]:
    """Every setting as (method, value), the preferred one of a tie first."""
    return [("kmeans", k) for k in design.kmeans.clusters] + [
        ("dbscan", d) for d in design.dbscan.distances
    ]


def choose(scores: dict[str, float], order: list[tuple[str, float]]) -> dict[str, str]:
    """The best setting of each method, and which of the two is best overall."""
    best: dict[str, str] = {}
    overall = None
    for method, value in order:
        name = f"{method}_{value}"
        if method not in best or scores[name] > scores[best[method]]:
            best[method] = name
    for name in best.values():
        if overall is None or scores[name] > scores[overall]:
            overall = name
    return {**best, "claim": overall}


def describe(labels: np.ndarray, sites: int) -> dict[str, int]:
    """Counts of one clustering; sites that never became a row count as alone."""
    size = np.bincount(labels[labels != ALONE], minlength=1)
    grouped = int(size[size > 1].sum())
    return {
        "clusters_of_several": int((size > 1).sum()),
        "sites_in_them": grouped,
        "sites_alone": sites - grouped,
        "largest": int(size.max()),
    }


def load_inputs(
    design_path: Path, folder: Path, variant: str = MAIN
) -> tuple[np.ndarray, int, str]:
    """The input rows, the number of all sites and the hash of the rows, after checks."""
    path = folder / "inputs.json"
    if not path.is_file():
        raise TablesError(f"{path} not found: build the inputs first")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["design_sha256"] != sha256(design_path):
        raise TablesError("the inputs were built under another design file")
    info = record["variants"][variant]
    matrix_path = folder / f"inputs_{variant}.npy"
    digest = sha256(matrix_path)
    if digest != info["files"][matrix_path.name]:
        raise TablesError(f"{matrix_path} differs from its record")
    matrix = np.load(matrix_path)
    if np.abs((matrix**2).sum(axis=1) - 1).max() > 1e-4:
        raise TablesError("a row of the inputs does not have length one")
    return matrix, info["rows"] + info["without_known_ngram"], digest


def claim_method(design_path: Path, folder: Path) -> str:
    """The method that carries the claim, once the main run has chosen it."""
    path = folder / f"fit_{MAIN}" / "choice.json"
    if not path.is_file():
        raise TablesError(f"{path} not found: finish the main run first")
    choice = json.loads(path.read_text(encoding="utf-8"))
    if choice["design_sha256"] != sha256(design_path):
        raise TablesError("the main run was made under another design file")
    return choice["claim"].split("_")[0]


def _finished(out: Path, name: str, stamp: dict[str, str]) -> dict | None:
    """The record of a setting that is already done with the same design and inputs."""
    record_path, labels_path = out / f"{name}.json", out / f"{name}.npy"
    if not record_path.is_file() or not labels_path.is_file():
        return None
    record = json.loads(record_path.read_text(encoding="utf-8"))
    same = all(record[key] == value for key, value in stamp.items())
    return record if same and record["labels_sha256"] == sha256(labels_path) else None


def run(
    design: Preregistration,
    design_path: Path = DEFAULT_PATH,
    folder: Path = DEFAULT_FOLDER,
    dry_run: bool = False,
    variant: str = MAIN,
) -> dict | None:
    """Run what is missing, then choose. A dry run only lists what is missing."""
    order = settings(design)
    if variant != MAIN:
        method = claim_method(design_path, folder)
        order = [(m, v) for m, v in order if m == method]
    matrix, sites, digest = load_inputs(design_path, folder, variant)
    stamp = {"design_sha256": sha256(design_path), "inputs_sha256": digest}
    out = folder / f"fit_{variant}"
    done = {}
    for method, value in order:
        record = _finished(out, f"{method}_{value}", stamp)
        if record:
            done[f"{method}_{value}"] = record
    print(f"{variant}: {sites:,} sites, {len(matrix):,} rows x {matrix.shape[1]} columns")
    print(f"settings done: {', '.join(done) or 'none'}")
    if dry_run:
        print("dry run: nothing was clustered")
        return None
    out.mkdir(exist_ok=True)
    print(
        "setting | clusters of 2+ | sites in them | alone | largest | score | seconds", flush=True
    )

    def finish(name: str, labels: np.ndarray, seconds: float) -> None:
        t0 = time.perf_counter()
        score = centre_silhouette(matrix, labels, sites)
        np.save(out / f"{name}.npy", labels)
        done[name] = {
            **stamp,
            "labels_sha256": sha256(out / f"{name}.npy"),
            **describe(labels, sites),
            "score": score,
            "seconds": round(seconds + time.perf_counter() - t0, 1),
        }
        text = json.dumps(done[name], indent=2) + "\n"
        (out / f"{name}.json").write_text(text, encoding="utf-8")
        _print_row(name, done[name])

    for name, record in done.copy().items():
        _print_row(name, record)
    missing = [d for m, d in order if m == "dbscan" and f"dbscan_{d}" not in done]
    if missing:
        print(f"... DBSCAN, {len(missing)} distances in one pass", flush=True)
        t0 = time.perf_counter()
        found = dbscan_pairs(matrix, missing)
        each = (time.perf_counter() - t0) / len(missing)
        for d in missing:
            finish(f"dbscan_{d}", found[d], each)
    for m, k in order:
        if m == "kmeans" and f"kmeans_{k}" not in done:
            print(f"... KMeans with {k:,} clusters", flush=True)
            t0 = time.perf_counter()
            labels = kmeans(matrix, k, design.kmeans)
            finish(f"kmeans_{k}", labels, time.perf_counter() - t0)

    scores = {f"{m}_{v}": done[f"{m}_{v}"]["score"] for m, v in order}
    choice = {**stamp, "sites": sites, "scores": scores, **choose(scores, order)}
    (out / "choice.json").write_text(json.dumps(choice, indent=2) + "\n", encoding="utf-8")
    for method in ("kmeans", "dbscan"):
        if method in choice:
            print(f"best {method}: {choice[method]}")
    if variant == MAIN:
        print(f"carries the claim: {choice['claim']}")
    return choice


def _print_row(name: str, r: dict) -> None:
    print(
        f"{name} | {r['clusters_of_several']:,} | {r['sites_in_them']:,} | {r['sites_alone']:,} | "
        f"{r['largest']:,} | {r['score']:.4f} | {r['seconds']:,.0f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster the sites and choose a setting.")
    parser.add_argument("--design", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--checks", action="store_true", help="cluster the side checks")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        for variant in CHECKS if args.checks else (MAIN,):
            run(load_preregistration(args.design), args.design, args.folder, args.dry_run, variant)
    except TablesError as exc:
        raise SystemExit(f"STOP: {exc}") from exc


if __name__ == "__main__":
    main()

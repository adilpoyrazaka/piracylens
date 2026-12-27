"""The single reading of the truth: do the clusters find more relatives than the name rule?

Compares the method that carries the claim with the name baseline, and describes the other
method and the two side checks. Everything needed is checked before the page addresses are
opened. The truth and the counts per site are saved before any score is computed, and the
command refuses to run once data/interim/cluster/reading.json exists.

For each judged site, precision is the share of its decided cluster mates that have the same
origin, and recall is the share of its same-origin sites that are in its cluster. Both are
averaged over the sites where they exist, and F1 joins the two averages. The interval of the
gain resamples whole address families.

Only counts and scores are printed, no names and no addresses.

Usage (from the repo root; needs the baseline and both runs of the fit command):
    python -m piracylens.cluster.reading --dry-run
    python -m piracylens.cluster.reading
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from piracylens.cluster.fit import CHECKS, MAIN
from piracylens.cluster.preregistration import DEFAULT_PATH, Preregistration, load_preregistration
from piracylens.cluster.tables import TablesError, load_tables, sha256
from piracylens.cluster.truth import (
    ALONE,
    Truth,
    count_mates,
    make_truth,
    read_addresses,
    restrict,
)

DEFAULT_FOLDER = Path("data/interim/cluster")
BASELINE = "baseline"
_CHUNK = 200


@dataclass(frozen=True)
class Counts:
    """Per judged site: decided mates by verdict, undecided mates and all relatives."""

    same: np.ndarray
    different: np.ndarray
    undecided: np.ndarray
    relatives: np.ndarray


def _parts(c: Counts) -> np.ndarray:
    """Per site: precision, whether it exists, recall, whether it exists."""
    decided = c.same + c.different
    zero = np.zeros(len(c.same))
    return np.stack(
        [
            np.divide(c.same, decided, out=zero.copy(), where=decided > 0),
            (decided > 0).astype(float),
            np.divide(c.same, c.relatives, out=zero.copy(), where=c.relatives > 0),
            (c.relatives > 0).astype(float),
        ],
        axis=1,
    )


def _f1(sums: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision, recall and F1 from summed parts; an average over no site counts as zero."""
    p = np.divide(sums[..., 0], sums[..., 1], out=np.zeros(sums.shape[:-1]), where=sums[..., 1] > 0)
    r = np.divide(sums[..., 2], sums[..., 3], out=np.zeros(sums.shape[:-1]), where=sums[..., 3] > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=p + r > 0)
    return p, r, f


def score(c: Counts) -> dict:
    """Scores of one clustering with the counts behind them."""
    p, r, f = _f1(_parts(c).sum(axis=0))
    mates = int((c.same + c.different + c.undecided).sum())
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
        "sites_with_decided_mates": int((c.same + c.different > 0).sum()),
        "sites_with_relatives": int((c.relatives > 0).sum()),
        "undecided_share_of_mates": float(c.undecided.sum() / mates) if mates else 0.0,
    }


def gain(
    model: Counts, base: Counts, family: np.ndarray, resamples: int, seed: int, confidence: float
) -> list[float]:
    """F1 gain over the baseline with its interval; whole families are drawn together."""
    families = int(family.max()) + 1
    both = np.concatenate([_parts(model), _parts(base)], axis=1)
    sums = np.stack([np.bincount(family, both[:, i], families) for i in range(8)], axis=1)
    rng = np.random.default_rng(seed)
    gains = []
    for start in range(0, resamples, _CHUNK):
        draws = min(_CHUNK, resamples - start)
        drawn = np.stack(
            [
                np.bincount(rng.integers(0, families, families), minlength=families)
                for _ in range(draws)
            ]
        ).astype(np.float64)
        total = drawn @ sums
        gains.append(_f1(total[:, :4])[2] - _f1(total[:, 4:])[2])
    tail = 100 * (1 - confidence) / 2
    low, high = np.percentile(np.concatenate(gains), [tail, 100 - tail])
    whole = sums.sum(axis=0)
    point = _f1(whole[:4])[2] - _f1(whole[4:])[2]
    return [float(point), float(low), float(high)]


def verdict(interval: list[float]) -> str:
    """The rule of the design; an interval that touches zero shows no difference."""
    _, low, high = interval
    if low > 0:
        return "beats the baseline"
    if high < 0:
        return "worse than the baseline"
    return "no difference shown"


def _json(path: Path, what: str) -> dict:
    if not path.is_file():
        raise TablesError(f"{path} not found: {what} first")
    return json.loads(path.read_text(encoding="utf-8"))


def load_labels(design_path: Path, folder: Path, sites: int) -> tuple[dict, dict[str, str]]:
    """Labels per site of the population for every clustering, and their settings, checked."""
    design, record = sha256(design_path), sha256(folder / "sites.json")
    base = _json(folder / "baseline.json", "build the baseline")
    path = folder / "baseline.parquet"
    if (
        base["design_sha256"] != design
        or base["sites_record_sha256"] != record
        or sha256(path) != base["files"][path.name]
    ):
        raise TablesError("the baseline does not belong to this design and these sites")
    rows = duckdb.execute(
        f"SELECT family FROM read_parquet('{path}') ORDER BY site_id"
    ).fetchnumpy()
    labels = {BASELINE: np.asarray(rows["family"])}
    inputs = _json(folder / "inputs.json", "build the inputs")
    if inputs["design_sha256"] != design or inputs["sites_record_sha256"] != record:
        raise TablesError("the inputs do not belong to this design and these sites")

    chosen: dict[str, str] = {}
    main = _json(folder / f"fit_{MAIN}" / "choice.json", "finish the main run")
    claim = main["claim"].split("_")[0]
    other = "dbscan" if claim == "kmeans" else "kmeans"
    wanted = [("claim", MAIN, claim), ("other", MAIN, other)]
    wanted += [(variant, variant, claim) for variant in CHECKS]
    for name, variant, method in wanted:
        choice = _json(folder / f"fit_{variant}" / "choice.json", "finish the side checks")
        files = inputs["variants"][variant]["files"]
        if (
            choice["design_sha256"] != design
            or choice["inputs_sha256"] != files[f"inputs_{variant}.npy"]
            or method not in choice
        ):
            raise TablesError(f"{variant}: the clusters do not belong to these inputs")
        chosen[name] = choice[method]
        path = folder / f"fit_{variant}" / f"{choice[method]}.npy"
        fitted = _json(path.with_suffix(".json"), "finish the fit")
        rows_path = folder / f"sites_{variant}.npy"
        if sha256(path) != fitted["labels_sha256"] or sha256(rows_path) != files[rows_path.name]:
            raise TablesError(f"{variant}: a file differs from its record")
        full = np.full(sites, ALONE, dtype=np.int64)
        full[np.load(rows_path)] = np.load(path)
        labels[name] = full
    return labels, chosen


def evaluate(
    truth: Truth, labels: dict[str, np.ndarray], ru_only: np.ndarray
) -> dict[str, tuple[Counts, Counts, np.ndarray]]:
    """Counts of each clustering beside the baseline on the same sites, with the families."""
    out = {}
    base_full = labels[BASELINE]
    for name in ("claim", "other", *CHECKS):
        t = truth
        if name == "without_ru_only_sites":
            t = restrict(truth, ~ru_only[truth.sites])
        pair = [
            Counts(*count_mates(t, full[t.sites]), t.relatives)
            for full in (labels[name], base_full)
        ]
        out[name] = (*pair, t.family)
    return out


def read_once(
    design: Preregistration,
    design_path: Path = DEFAULT_PATH,
    folder: Path = DEFAULT_FOLDER,
    dry_run: bool = False,
    threads: int = 16,
    memory_limit: str = "14GB",
) -> dict | None:
    """Check everything, then read the truth, save, score and report. A dry run only checks."""
    t0 = time.perf_counter()
    report_path = folder / "reading.json"
    if report_path.exists():
        raise TablesError(f"{report_path} exists: the truth has already been read")
    tables = load_tables(design, design_path, folder)
    domains = folder / "site_domains.parquet"
    record = _json(folder / "sites.json", "build the site tables")
    if sha256(domains) != record["files"][domains.name]:
        raise TablesError(f"{domains} differs from its record")
    labels, chosen = load_labels(design_path, folder, len(tables))
    addresses = Path(design.tables["addresses"])
    if not addresses.is_file():
        raise TablesError(f"input not found: {addresses}")
    print("compared: " + ", ".join(f"{name} = {setting}" for name, setting in chosen.items()))
    if dry_run:
        print("dry run: everything is in place, the page addresses were not opened")
        return None

    truth = make_truth(
        *read_addresses(addresses, folder, design.truth, threads, memory_limit), design.truth
    )
    if not len(truth.first):
        raise TablesError("no two sites share enough addresses")
    np.savez_compressed(
        folder / "truth.npz",
        sites=truth.sites,
        first=truth.first,
        second=truth.second,
        family=truth.family,
    )
    counted = evaluate(truth, labels, tables.ru_only)
    np.savez_compressed(
        folder / "reading_counts.npz",
        **{
            f"{name}_{who}_{field}": getattr(c, field)
            for name, (model, base, _) in counted.items()
            for who, c in (("model", model), ("baseline", base))
            for field in ("same", "different", "undecided", "relatives")
        },
    )

    n, sizes = len(truth.sites), np.bincount(truth.family)
    report = {
        "design_sha256": sha256(design_path),
        "chosen": chosen,
        "truth": {
            "judged_sites": n,
            "population": len(tables),
            "same_origin_pairs": len(truth.first),
            "same_origin_share_of_all_pairs": len(truth.first) / (n * (n - 1) / 2),
            "sites_with_relatives": int((truth.relatives > 0).sum()),
            "families_of_several": int((sizes > 1).sum()),
            "largest_family": int(sizes.max()),
            "sha256": sha256(folder / "truth.npz"),
        },
        "results": {},
    }
    b = design.bootstrap
    for name, (model, base, family) in counted.items():
        report["results"][name] = {
            "setting": chosen[name],
            "judged_sites": len(family),
            "model": score(model),
            "baseline": score(base),
            "gain": gain(model, base, family, b.resamples, b.seed, design.confidence),
        }
    report["verdict"] = verdict(report["results"]["claim"]["gain"])
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report_path.chmod(0o444)
    _print(report)
    print(f"saved to {report_path} ({time.perf_counter() - t0:.0f}s)")
    return report


def _print(report: dict) -> None:
    t = report["truth"]
    print(
        f"judged sites {t['judged_sites']:,} of {t['population']:,}; "
        f"{t['sites_with_relatives']:,} have a relative; {t['same_origin_pairs']:,} pairs of the "
        f"same origin; largest family {t['largest_family']:,}"
    )
    print("clustering | precision | recall | F1 | undecided mates")
    for name, r in report["results"].items():
        for who in ("model", "baseline"):
            s = r[who]
            label = f"{name} ({r['setting']})" if who == "model" else "  baseline, same sites"
            print(
                f"{label} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} | "
                f"{100 * s['undecided_share_of_mates']:.1f}%"
            )
        point, low, high = r["gain"]
        print(f"  gain {point:+.3f} [{low:+.3f}, {high:+.3f}]")
    print(f"VERDICT for the claim method: {report['verdict']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Read the truth once and score the clusters.")
    parser.add_argument("--design", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        read_once(load_preregistration(args.design), args.design, args.folder, args.dry_run)
    except TablesError as exc:
        raise SystemExit(f"STOP: {exc}") from exc


if __name__ == "__main__":
    main()

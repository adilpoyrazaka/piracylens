"""Inputs of the clustering: one row of numbers per site, in weighted blocks.

  name          character n-grams of the registered name, reduced to a few hundred numbers
  activity      share of the site's requests in each quarter
  owner_groups  share of the site's requests per owner group
  ending        the most common endings, one column each, and one column for all others

Every block has length one per site and is multiplied by the root of its weight in the design
file. The squared distance of two sites is then the weighted sum of the squared distances of
their blocks. Removal outcomes and page addresses are not read.

Three variants are written to data/interim/cluster/: the main one, and the two checks of the
design (the name block alone, and without the sites that only the Russian market reported).
Each has a matrix inputs_<variant>.npy, whose rows follow sites_<variant>.npy, the site_id of
each row. Sites whose name holds no known n-gram are left out of both and are counted.

Usage (from the repo root; needs the site tables):
    python -m piracylens.cluster.inputs
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from piracylens.cluster.preregistration import (
    BLOCKS,
    DEFAULT_PATH,
    NameBlock,
    Preregistration,
    load_preregistration,
)
from piracylens.cluster.tables import (
    SiteTables,
    TablesError,
    load_tables,
    quarter_count,
    sha256,
)

DEFAULT_FOLDER = Path("data/interim/cluster")
VARIANTS = ("main", "names_only", "without_ru_only_sites")


@dataclass(frozen=True)
class Inputs:
    """The rows of one variant and what is worth knowing about them."""

    sites: np.ndarray
    matrix: np.ndarray
    # Column ranges of the blocks, in the order of the matrix.
    blocks: dict[str, tuple[int, int]]
    ngrams: int
    # Share of the n-gram variation that the reduced name block keeps.
    name_variance_kept: float
    endings: tuple[str, ...]
    without_known_ngram: int


def _unit(rows: np.ndarray) -> np.ndarray:
    """Scale each row to length one; a row of zeros stays as it is."""
    length = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, length, out=np.zeros_like(rows), where=length > 0)


def name_block(names: Sequence[str], rule: NameBlock) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Reduced n-grams of the names, which names have any, the n-grams and the kept share."""
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=rule.ngrams,
        min_df=rule.min_sites,
        lowercase=False,
        dtype=np.float32,
    )
    grams = vectorizer.fit_transform(names)
    svd = TruncatedSVD(rule.components, random_state=rule.seed)
    reduced = svd.fit_transform(grams).astype(np.float32)
    known = np.asarray(grams.getnnz(axis=1) > 0)
    return _unit(reduced), known, grams.shape[1], float(svd.explained_variance_ratio_.sum())


def count_block(
    columns: tuple[np.ndarray, np.ndarray, np.ndarray], rows: int, width: int
) -> np.ndarray:
    """Counts per site and column at length one, which is also the direction of the shares."""
    site, column, requests = columns
    table = sparse.coo_matrix((requests.astype(np.float64), (site, column)), shape=(rows, width))
    return _unit(table.toarray()).astype(np.float32)


def ending_block(endings: Sequence[str], keep: int) -> tuple[np.ndarray, tuple[str, ...]]:
    """One column for each of the most common endings and a last one for all others."""
    ranked = sorted(Counter(endings).items(), key=lambda item: (-item[1], item[0]))
    kept = tuple(ending for ending, _ in ranked[:keep])
    column = {ending: i for i, ending in enumerate(kept)}
    block = np.zeros((len(endings), keep + 1), dtype=np.float32)
    block[np.arange(len(endings)), [column.get(e, keep) for e in endings]] = 1.0
    return block, kept


def make_inputs(design: Preregistration, tables: SiteTables, variant: str) -> Inputs:
    """Build the rows of one variant. N-grams and endings are counted over its own sites."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    used = ~tables.ru_only if variant == "without_ru_only_sites" else np.full(len(tables), True)
    sites = np.flatnonzero(used)
    names = [tables.name[i] for i in sites]
    name, known, ngrams, kept = name_block(names, design.name)
    endings, common = ending_block([tables.ending[i] for i in sites], design.common_endings)
    parts = {
        "name": name,
        "activity": count_block(tables.quarters, len(tables), quarter_count(design))[sites],
        "owner_groups": count_block(tables.groups, len(tables), len(tables.group_names))[sites],
        "ending": endings,
    }
    weights = {"name": 1.0} if variant == "names_only" else design.weights
    blocks, scaled, start = {}, [], 0
    for block in BLOCKS:
        if block in weights:
            blocks[block] = (start, start + parts[block].shape[1])
            start = blocks[block][1]
            scaled.append(parts[block][known] * np.float32(np.sqrt(weights[block])))
    return Inputs(
        sites=sites[known],
        matrix=np.hstack(scaled).astype(np.float32),
        blocks=blocks,
        ngrams=ngrams,
        name_variance_kept=kept,
        endings=common if "ending" in blocks else (),
        without_known_ngram=int((~known).sum()),
    )


def build(
    design: Preregistration, design_path: Path = DEFAULT_PATH, folder: Path = DEFAULT_FOLDER
) -> dict:
    """Write the three variants with their record and print a summary."""
    t0 = time.perf_counter()
    tables = load_tables(design, design_path, folder)
    record_path = folder / "inputs.json"
    record_path.unlink(missing_ok=True)
    record = {
        "design_sha256": sha256(design_path),
        "sites_record_sha256": tables.sites_record_sha256,
        "variants": {},
    }
    print(f"sites {len(tables):,}, owner groups {len(tables.group_names)}")
    print("variant | rows | columns | without a known n-gram | n-grams | name variation kept")
    for variant in VARIANTS:
        x = make_inputs(design, tables, variant)
        if not np.isfinite(x.matrix).all():
            raise TablesError(f"{variant}: the inputs hold a value that is not a number")
        files = {}
        for kind, array in (("sites", x.sites), ("inputs", x.matrix)):
            path = folder / f"{kind}_{variant}.npy"
            np.save(path, array)
            files[path.name] = sha256(path)
        record["variants"][variant] = {
            "rows": len(x.sites),
            "blocks": {block: list(span) for block, span in x.blocks.items()},
            "ngrams": x.ngrams,
            "name_variance_kept": x.name_variance_kept,
            "endings": list(x.endings),
            "without_known_ngram": x.without_known_ngram,
            "files": files,
        }
        print(
            f"{variant} | {len(x.sites):,} | {x.matrix.shape[1]} | {x.without_known_ngram:,} | "
            f"{x.ngrams:,} | {100 * x.name_variance_kept:.1f}%",
            flush=True,
        )
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"written to {folder} ({time.perf_counter() - t0:.1f}s)")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the inputs of the clustering.")
    parser.add_argument("--design", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    args = parser.parse_args()
    try:
        build(load_preregistration(args.design), args.design, args.folder)
    except TablesError as exc:
        raise SystemExit(f"STOP: {exc}") from exc


if __name__ == "__main__":
    main()

"""Name baseline: sites whose names are equal once digits and the ending are gone.

This is the simple rule a clustering method has to beat. It writes
data/interim/cluster/baseline.parquet with one row per site: site_id and family, where family
is -1 for a site that stays alone. Only counts are printed, no names.

Usage (from the repo root; needs the site tables):
    python -m piracylens.cluster.baseline
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path

import duckdb
import numpy as np

from piracylens.cluster.preregistration import DEFAULT_PATH, Preregistration, load_preregistration
from piracylens.cluster.tables import TablesError, load_tables, sha256

DEFAULT_FOLDER = Path("data/interim/cluster")
ALONE = -1
_SIZES = ((2, 2), (3, 5), (6, 20), (21, 100), (101, None))


def name_families(names: Sequence[str]) -> np.ndarray:
    """Family number per name, counting up in order of first appearance; -1 means alone."""
    keys = [re.sub(r"[0-9]", "", name) for name in names]
    members: dict[str, list[int]] = {}
    for i, key in enumerate(keys):
        if key:
            members.setdefault(key, []).append(i)
    families = np.full(len(names), ALONE, dtype=np.int64)
    for number, rows in enumerate(rows for rows in members.values() if len(rows) > 1):
        families[rows] = number
    return families


def size_table(families: np.ndarray) -> list[tuple[str, int, int]]:
    """Families and sites per range of family sizes."""
    sizes = np.bincount(families[families != ALONE]) if (families != ALONE).any() else np.array([])
    out = []
    for low, high in _SIZES:
        chosen = sizes[(sizes >= low) & (sizes <= (high or np.inf))]
        label = f"{low}+" if high is None else str(low) if low == high else f"{low}-{high}"
        out.append((label, len(chosen), int(chosen.sum())))
    return out


def build(
    design: Preregistration, design_path: Path = DEFAULT_PATH, folder: Path = DEFAULT_FOLDER
) -> dict:
    """Write the baseline families with their record and print their sizes."""
    tables = load_tables(design, design_path, folder)
    families = name_families(tables.name)
    path, tmp = folder / "baseline.parquet", folder / "baseline.parquet.tmp"
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE b AS SELECT unnest(?::BIGINT[]) AS site_id, unnest(?::BIGINT[]) AS family",
        [list(range(len(families))), families.tolist()],
    ).fetchall()
    con.execute(
        f"COPY (SELECT * FROM b ORDER BY site_id) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)"
    ).fetchall()
    tmp.replace(path)
    grouped = int((families != ALONE).sum())
    largest = int(np.bincount(families[families != ALONE]).max()) if grouped else 0
    record = {
        "design_sha256": sha256(design_path),
        "sites_record_sha256": tables.sites_record_sha256,
        "sites": len(families),
        "families": int(families.max()) + 1,
        "sites_in_families": grouped,
        "largest_family": largest,
        "files": {path.name: sha256(path)},
    }
    (folder / "baseline.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        f"{record['families']:,} name families hold {grouped:,} of {len(families):,} sites "
        f"({100 * grouped / len(families):.1f}%); the largest has {largest:,}"
    )
    print("family size | families | sites")
    for label, count, sites in size_table(families):
        print(f"{label} | {count:,} | {sites:,}")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Group sites by the simple name rule.")
    parser.add_argument("--design", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    args = parser.parse_args()
    try:
        build(load_preregistration(args.design), args.design, args.folder)
    except TablesError as exc:
        raise SystemExit(f"STOP: {exc}") from exc


if __name__ == "__main__":
    main()

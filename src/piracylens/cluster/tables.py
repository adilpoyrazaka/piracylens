"""Reading the site tables back, with the checks that every later step relies on."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from piracylens.cluster.preregistration import Preregistration


class TablesError(RuntimeError):
    """Raised when the site tables are missing, changed or made under another design."""


@dataclass(frozen=True)
class SiteTables:
    """The population, in the order of site_id, with its two count tables."""

    name: tuple[str, ...]
    ending: tuple[str, ...]
    ru_only: np.ndarray
    requests: np.ndarray
    # Each count table as three equally long columns: site_id, column number, requests.
    quarters: tuple[np.ndarray, np.ndarray, np.ndarray]
    groups: tuple[np.ndarray, np.ndarray, np.ndarray]
    group_names: tuple[str, ...]
    sites_record_sha256: str

    def __len__(self) -> int:
        return len(self.name)


def sha256(path: Path) -> str:
    """SHA-256 of a file."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def quarter_count(design: Preregistration) -> int:
    """Number of quarters from the window start to the data end, both included."""
    first, last = design.window.start, design.window.end
    return (last.year - first.year) * 4 + (last.month - 1) // 3 - (first.month - 1) // 3 + 1


def load_tables(design: Preregistration, design_path: Path, folder: Path) -> SiteTables:
    """Read the site tables after checking them against their record and the design."""
    record_path = folder / "sites.json"
    if not record_path.is_file():
        raise TablesError(f"{record_path} not found: build the site tables first")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record["design_sha256"] != sha256(design_path):
        raise TablesError("the site tables were built under another design file")
    for name in ("sites", "site_quarters", "site_groups"):
        path = folder / f"{name}.parquet"
        if not path.is_file() or sha256(path) != record["files"][path.name]:
            raise TablesError(f"{path} is missing or differs from its record")

    con = duckdb.connect()
    sites = con.execute(
        "SELECT site_id, name, ending, ru_only, requests "
        f"FROM read_parquet('{folder / 'sites.parquet'}') ORDER BY site_id"
    ).fetchall()
    if [row[0] for row in sites] != list(range(len(sites))):
        raise TablesError("site_id must count up from 0 without gaps")
    quarters = con.execute(
        "SELECT site_id, quarter, requests "
        f"FROM read_parquet('{folder / 'site_quarters.parquet'}') ORDER BY 1, 2"
    ).fetchnumpy()
    if quarters["quarter"].min() < 0 or quarters["quarter"].max() >= quarter_count(design):
        raise TablesError("a request lies outside the quarters of the window")
    groups_file = f"read_parquet('{folder / 'site_groups.parquet'}')"
    names = [
        row[0]
        for row in con.execute(
            f"SELECT DISTINCT owner_group FROM {groups_file} ORDER BY 1"
        ).fetchall()
    ]
    groups = con.execute(
        "SELECT site_id, dense_rank() OVER (ORDER BY owner_group) - 1 AS number, requests "
        f"FROM {groups_file} ORDER BY 1, 2"
    ).fetchnumpy()
    return SiteTables(
        name=tuple(row[1] for row in sites),
        ending=tuple(row[2] for row in sites),
        ru_only=np.array([row[3] for row in sites], dtype=bool),
        requests=np.array([row[4] for row in sites], dtype=np.int64),
        quarters=tuple(np.asarray(quarters[c]) for c in ("site_id", "quarter", "requests")),
        groups=tuple(np.asarray(groups[c]) for c in ("site_id", "number", "requests")),
        group_names=tuple(names),
        sites_record_sha256=sha256(record_path),
    )

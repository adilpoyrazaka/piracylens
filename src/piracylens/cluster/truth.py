"""The truth for the site families: which sites share page addresses.

An address is what follows the host name, without the fragment. It is usable if it holds a long
enough number that is not just a year, and enough letters. Two sites have the same origin if
they share enough distinctive addresses, that is, addresses found on few sites. They are
different if they share no usable address at all; every other pair is undecided. Only sites with
enough usable addresses are judged. The numbers are in the design file.

A shared address shows a shared origin or content source, not a shared operator.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from piracylens.cluster import preregistration

ALONE = -1
_ROWS = 2000
_PARTS = 8

_PATH = (
    "regexp_replace(regexp_replace(regexp_replace(u.url, '^[A-Za-z][A-Za-z0-9+.-]*://', ''), "
    "'^[^/?#]*', ''), '#.*$', '')"
)
# Applied twice, because two years with one sign between them share that sign.
_YEAR = "'(^|[^0-9])(19|20)[0-9][0-9]([^0-9]|$)', '\\1 \\3', 'g'"


@dataclass(frozen=True)
class Truth:
    """The judged sites and what is known about their pairs; pairs are positions in `sites`."""

    sites: np.ndarray
    # Usable addresses per judged site, addresses of a single judged site left out.
    addresses: sparse.csr_array
    # Pairs of the same origin, first < second.
    first: np.ndarray
    second: np.ndarray
    # Sites linked by such pairs, directly or through others.
    family: np.ndarray

    @property
    def relatives(self) -> np.ndarray:
        """Number of sites of the same origin, per judged site."""
        n = len(self.sites)
        return np.bincount(self.first, minlength=n) + np.bincount(self.second, minlength=n)


def usable_addresses(addresses: Path, folder: Path, rule: preregistration.Truth) -> str:
    """Query for the site_id and the text of every usable address, repeats included."""
    digits = f"'[0-9]{{{rule.min_digits}}}'"
    return f"""
        SELECT site_id, path
        FROM (
            SELECT s.site_id, {_PATH} AS path
            FROM read_parquet('{addresses}') AS u
            JOIN read_parquet('{folder / "site_domains.parquet"}') AS d
              ON d.domain = lower(trim(u.domain))
            JOIN read_parquet('{folder / "sites.parquet"}') AS s ON s.site = d.site
            WHERE u.url IS NOT NULL
        )
        WHERE regexp_matches(path, {digits})
          AND regexp_matches(
              regexp_replace(regexp_replace(path, {_YEAR}), {_YEAR}), {digits})
          AND regexp_matches(path, '(\\pL[^\\pL]*){{{rule.min_letters}}}')
        """


def read_addresses(
    addresses: Path,
    folder: Path,
    rule: preregistration.Truth,
    threads: int = 16,
    memory_limit: str = "14GB",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Judged sites, and one entry per judged site and address found on two sites or more.

    Returns the site_id of the judged sites and, per entry, the site_id, the address as a hash
    and the number of sites of the whole population that have the address.
    """
    con = duckdb.connect()
    for setting in (
        f"SET threads = {threads}",
        f"SET memory_limit = '{memory_limit}'",
        f"SET temp_directory = '{folder / 'duckdb_tmp'}'",
        "SET enable_progress_bar = false",
        "SET preserve_insertion_order = false",
    ):
        con.execute(setting).fetchall()
    con.execute(
        "CREATE TABLE listed AS SELECT site_id, hash(path) AS address "
        f"FROM ({usable_addresses(addresses, folder, rule)})"
    ).fetchall()
    con.execute("CREATE TABLE once (site_id BIGINT, address UBIGINT, sites BIGINT)").fetchall()
    # In parts to limit memory; all copies of an address fall in the same part.
    for part in range(_PARTS):
        con.execute(
            f"""
            INSERT INTO once
            SELECT site_id, address, count(*) OVER (PARTITION BY address)
            FROM (SELECT DISTINCT site_id, address FROM listed WHERE address % {_PARTS} = {part})
            """
        ).fetchall()
    con.execute(
        "CREATE TABLE judged AS SELECT site_id FROM once GROUP BY site_id "
        f"HAVING count(*) >= {rule.min_addresses}"
    ).fetchall()
    sites = con.execute("SELECT site_id FROM judged ORDER BY site_id").fetchnumpy()["site_id"]
    entries = con.execute(
        "SELECT site_id, address, sites FROM once SEMI JOIN judged USING (site_id) "
        "WHERE sites > 1 ORDER BY site_id, address"
    ).fetchnumpy()
    return (
        np.asarray(sites),
        np.asarray(entries["site_id"]),
        np.asarray(entries["address"]),
        np.asarray(entries["sites"]),
    )


def _products(table: sparse.csr_array) -> Iterator[tuple[int, sparse.csr_array]]:
    """Shared columns of every row with every row, some rows at a time."""
    other = table.T.tocsr()
    for start in range(0, table.shape[0], _ROWS):
        yield start, (table[start : start + _ROWS] @ other).tocsr()


def make_truth(
    judged: np.ndarray,
    site: np.ndarray,
    address: np.ndarray,
    sites_with_it: np.ndarray,
    rule: preregistration.Truth,
) -> Truth:
    """Find the pairs of the same origin and the families they form."""
    n = len(judged)
    row = np.searchsorted(judged, site)
    names, column = np.unique(address, return_inverse=True)
    # Large enough for any number of shared addresses.
    ones = np.ones(len(row), dtype=np.int32)
    table = sparse.csr_array((ones, (row, column)), shape=(n, len(names)))
    low, high = rule.distinctive_sites
    some = (sites_with_it >= low) & (sites_with_it <= high)
    distinctive = sparse.csr_array((ones[some], (row[some], column[some])), shape=(n, len(names)))
    first, second = [np.empty(0, dtype=np.int64)], [np.empty(0, dtype=np.int64)]
    for start, product in _products(distinctive):
        pairs = product.tocoo()
        a, b = pairs.row.astype(np.int64) + start, pairs.col.astype(np.int64)
        same = (pairs.data >= rule.min_shared) & (a < b)
        first.append(a[same])
        second.append(b[same])
    a, b = np.concatenate(first), np.concatenate(second)
    graph = sparse.coo_array((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n))
    return Truth(judged, table, a, b, connected_components(graph, directed=False)[1])


def restrict(truth: Truth, keep: np.ndarray) -> Truth:
    """The truth for some of the judged sites only; their pairs stay as they were judged."""
    position = np.cumsum(keep) - 1
    both = keep[truth.first] & keep[truth.second]
    return Truth(
        sites=truth.sites[keep],
        addresses=truth.addresses[np.flatnonzero(keep)],
        first=position[truth.first[both]],
        second=position[truth.second[both]],
        family=np.unique(truth.family[keep], return_inverse=True)[1],
    )


def count_mates(truth: Truth, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per judged site, its judged cluster mates by verdict: same, different, undecided.

    `labels` belong to the judged sites; -1 means in no cluster.
    """
    n = len(truth.sites)
    used = labels != ALONE
    size = np.bincount(labels[used]) if used.any() else np.zeros(1, dtype=np.int64)
    mates = np.where(used, size[np.where(used, labels, 0)] - 1, 0)
    together = used[truth.first] & (labels[truth.first] == labels[truth.second])
    same = np.bincount(truth.first[together], minlength=n)
    same = same + np.bincount(truth.second[together], minlength=n)
    # A column per address and cluster, so only sites of one cluster can share a column.
    entry = truth.addresses.tocoo()
    inside = used[entry.row]
    row, address = entry.row[inside], entry.col[inside].astype(np.int64)
    key = address * (int(labels.max(initial=0)) + 1) + labels[row]
    names, column = np.unique(key, return_inverse=True)
    table = sparse.csr_array(
        (np.ones(len(row), dtype=np.int32), (row, column)), shape=(n, max(len(names), 1))
    )
    sharing = np.zeros(n, dtype=np.int64)
    for start, product in _products(table):
        sharing[start : start + product.shape[0]] = np.diff(product.indptr)
    # A site with any entry also shares with itself.
    sharing -= np.diff(table.indptr) > 0
    return same, mates - sharing, sharing - same

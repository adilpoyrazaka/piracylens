"""The two clustering methods and the score that chooses between their settings.

Rows are sites at length one. A label of -1 means that a site is in no cluster.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import MiniBatchKMeans

from piracylens.cluster.preregistration import KMeansGrid

ALONE = -1
# Rows handled at once; every row is compared with up to all others.
_ROWS = 512
_EDGE_ROWS = 64
_EDGE_BUFFER = 5_000_000


def renumber(labels: np.ndarray) -> np.ndarray:
    """Number the clusters 0, 1, ... in order of first appearance; -1 stays."""
    out = np.full(len(labels), ALONE, dtype=np.int64)
    used = labels != ALONE
    _, first, inverse = np.unique(labels[used], return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first)] = np.arange(len(first))
    out[used] = rank[inverse]
    return out


def kmeans(matrix: np.ndarray, clusters: int, grid: KMeansGrid) -> np.ndarray:
    """MiniBatch KMeans with one start; everything the design leaves open is library default."""
    model = MiniBatchKMeans(
        n_clusters=clusters,
        batch_size=grid.batch_size,
        max_iter=grid.max_iter,
        random_state=grid.seed,
        n_init=1,
    )
    return renumber(model.fit_predict(matrix))


def _merge(component: np.ndarray, pairs: list[np.ndarray]) -> np.ndarray:
    """Join the components that the pairs connect."""
    if not pairs:
        return component
    a, b = np.concatenate(pairs, axis=1)
    n = len(component)
    graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n))
    return connected_components(graph, directed=False)[1][component]


def dbscan_pairs(matrix: np.ndarray, distances: Sequence[float]) -> dict[float, np.ndarray]:
    """DBSCAN with a minimum of two sites, for several distances in one pass.

    With a minimum of two, every site that has a neighbour is a core site. The clusters are then
    exactly the groups of sites linked by chains of neighbours, and only sites without any
    neighbour stay out. This gives the result of the library's DBSCAN without keeping all
    neighbour lists in memory. All rows must have length one.
    """
    n = len(matrix)
    component = {d: np.arange(n) for d in distances}
    waiting: dict[float, list[np.ndarray]] = {d: [] for d in distances}
    # For rows of length one the squared distance is 2 - 2 * product.
    least = {d: np.float32(1 - d * d / 2) for d in distances}
    for start in range(0, n, _ROWS):
        products = matrix[start : start + _ROWS] @ matrix[start:].T
        for low in range(0, len(products), _EDGE_ROWS):
            part = products[low : low + _EDGE_ROWS]
            row, column = np.nonzero(part >= min(least.values()))
            value = part[row, column]
            row, column = row + start + low, column + start
            keep = row < column
            row, column, value = row[keep], column[keep], value[keep]
            for d in distances:
                near = value >= least[d]
                a, b = component[d][row[near]], component[d][column[near]]
                new = a != b
                if new.any():
                    waiting[d].append(np.unique(np.stack([a[new], b[new]]), axis=1))
        for d in distances:
            if sum(p.shape[1] for p in waiting[d]) > _EDGE_BUFFER:
                component[d] = _merge(component[d], waiting[d])
                waiting[d] = []
    out = {}
    for d in distances:
        labels = _merge(component[d], waiting[d])
        size = np.bincount(labels)
        out[d] = renumber(np.where(size[labels] > 1, labels, ALONE))
    return out


def centre_silhouette(matrix: np.ndarray, labels: np.ndarray, sites: int) -> float:
    """Mean over all sites of (other - own) / larger, from distances to cluster centres.

    `own` is the distance of a site to the centre of its cluster, `other` the distance to the
    nearest centre of another cluster. Sites in no cluster and sites alone in their cluster
    count as zero. So do sites that never became a row, through `sites`, the number of all.
    """
    if sites < len(matrix):
        raise ValueError("there are more rows than sites")
    rows = np.flatnonzero(labels != ALONE)
    if not len(rows):
        return 0.0
    label = labels[rows]
    size = np.bincount(label)
    if len(size) < 2:
        return 0.0
    order = np.argsort(label, kind="stable")
    starts = np.concatenate([[0], np.cumsum(size)[:-1]])
    centres = np.empty((len(size), matrix.shape[1]), dtype=np.float64)
    for low in range(0, len(size), 1000):
        chosen = order[starts[low] : starts[min(low + 1000, len(size) - 1)]]
        if low + 1000 >= len(size):
            chosen = order[starts[low] :]
        block = matrix[rows[chosen]].astype(np.float64)
        centres[low : low + 1000] = np.add.reduceat(
            block, starts[low : low + 1000] - starts[low], axis=0
        )
    centres = (centres / size[:, None]).astype(np.float32)
    lengths = (centres**2).sum(axis=1)

    shared = np.flatnonzero(size[label] > 1)
    total = 0.0
    for low in range(0, len(shared), _ROWS * 4):
        chosen = shared[low : low + _ROWS * 4]
        points, own_label = matrix[rows[chosen]], label[chosen]
        squared = points @ centres.T
        squared *= -2
        squared += lengths
        squared += (points**2).sum(axis=1, keepdims=True)
        at = np.arange(len(chosen))
        squared[at, own_label] = np.inf
        other = np.sqrt(np.maximum(squared.min(axis=1), 0).astype(np.float64))
        # Measured directly, because the short way loses digits when a site sits on its centre.
        own = np.linalg.norm((points - centres[own_label]).astype(np.float64), axis=1)
        larger = np.maximum(own, other)
        total += np.divide(other - own, larger, out=np.zeros_like(own), where=larger > 0).sum()
    return float(total / sites)

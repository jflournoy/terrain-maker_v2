"""
Least-cost drainage: one tree of flow paths over a surface, without filling it.

Filling pits erases the ground inside them, which is wrong when the pits are real. The clear
case is a ridge network: turn the terrain upside down and every summit becomes a pit, so
filling flattens exactly the crests being mapped. Here the search floods inward from the
outlets, always advancing over the lowest cell at the rim, and each cell drains to the cell
it was reached from (the method of Metz et al. 2011, as in GRASS r.watershed). A path leaves
a pit by the lowest way out, following the thalweg, or on inverted terrain the crest.

Every array of cells here uses flat (row * width + col) indices.

Resolution: the search visits every cell, so run it at flow resolution. Peak memory is
about 60 bytes per cell.
"""

import heapq
from typing import List, NamedTuple, Tuple

import numpy as np

from terrain_maker.terrain._memory import check_memory
from terrain_maker.terrain._numba_compat import jit


class DrainageTree(NamedTuple):
    """Flow paths over a grid.

    parent: The cell each cell drains to; -1 at outlets, -2 where not active.
    order: Active cells, each after the cell it drains to.
    shape: Grid shape.
    """

    parent: np.ndarray
    order: np.ndarray
    shape: Tuple[int, int]


@jit(nopython=True, cache=True)
def _flood(z, seeds, active, w, h):  # pragma: no cover - compiled
    parent = np.full(z.size, -2, dtype=np.int64)
    order = np.empty(z.size, dtype=np.int64)
    heap = [(z[seeds[0]], np.int64(0), np.int64(seeds[0]))]
    heap.pop()
    count = np.int64(0)
    for s in seeds:
        parent[s] = -1
        heapq.heappush(heap, (z[s], count, np.int64(s)))
        count += 1
    n = 0
    while len(heap) > 0:
        _, _, i = heapq.heappop(heap)
        order[n] = i
        n += 1
        r, c = i // w, i % w
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            r2, c2 = r + dr, c + dc
            if r2 < 0 or c2 < 0 or r2 >= h or c2 >= w:
                continue
            j = r2 * w + c2
            if parent[j] != -2 or not active[j]:
                continue
            parent[j] = i
            heapq.heappush(heap, (z[j], count, np.int64(j)))
            count += 1
    return parent, order[:n]


@jit(nopython=True, cache=True)
def _sum_upstream(parent, order, total):  # pragma: no cover - compiled
    for k in range(len(order) - 1, -1, -1):
        i = order[k]
        if parent[i] >= 0:
            total[parent[i]] += total[i]


@jit(nopython=True, cache=True)
def _downstream(parent, order, w, cell, root, dist):  # pragma: no cover - compiled
    for i in order:
        p = parent[i]
        if p < 0:
            root[i] = i
            dist[i] = 0.0
        else:
            root[i] = root[p]
            diagonal = (i // w != p // w) and (i % w != p % w)
            dist[i] = dist[p] + (cell * 1.4142135623730951 if diagonal else cell)


@jit(nopython=True, cache=True)
def _main_child(parent, order, area, keep):  # pragma: no cover - compiled
    child = np.full(parent.size, -1, dtype=np.int64)
    for i in order:
        p = parent[i]
        if p >= 0 and keep[i] and (child[p] < 0 or area[i] > area[child[p]]):
            child[p] = i
    return child


@jit(nopython=True, cache=True)
def _highest_on_path(parent, order, level):  # pragma: no cover - compiled
    for i in order:
        p = parent[i]
        if p >= 0 and level[p] > level[i]:
            level[i] = level[p]


def drainage_tree(surface, outlets, active=None) -> DrainageTree:
    """Drain every active cell to one of the outlets.

    For ridgelines, pass the negated elevation, with the highest summit as the outlet.

    Args:
        surface: 2D array; paths prefer low values.
        outlets: Boolean mask of the cells where paths end.
        active: Boolean mask of cells to drain (default: all). NaN cells must be inactive.

    Returns:
        DrainageTree. Active cells that no path connects to an outlet keep parent -2.
    """
    z = np.asarray(surface, dtype=np.float32)
    if z.ndim != 2 or np.shape(outlets) != z.shape:
        raise ValueError(f"surface {z.shape} and outlets {np.shape(outlets)} must be the same 2D shape")
    active = np.ones(z.shape, dtype=bool) if active is None else np.asarray(active, dtype=bool)
    if active.shape != z.shape:
        raise ValueError(f"active {active.shape} must match surface {z.shape}")
    if np.isnan(z[active]).any():
        raise ValueError("surface has NaN in active cells")
    seeds = np.flatnonzero(np.asarray(outlets, dtype=bool) & active)
    if len(seeds) == 0:
        raise ValueError("No active outlet cells")
    check_memory(z.size, 60, "least-cost drainage")
    h, w = z.shape
    parent, order = _flood(z.ravel(), seeds, active.ravel(), w, h)
    return DrainageTree(parent, order, (h, w))


def upstream_total(tree: DrainageTree, weights=None) -> np.ndarray:
    """Sum of weights (default 1 per cell) over each cell and everything draining through it."""
    size = tree.shape[0] * tree.shape[1]
    total = np.zeros(size)
    if weights is None:
        total[tree.order] = 1.0
    else:
        if np.shape(weights) != tree.shape:
            raise ValueError(f"weights {np.shape(weights)} must match the grid {tree.shape}")
        total[tree.order] = np.asarray(weights, dtype=float).ravel()[tree.order]
    _sum_upstream(tree.parent, tree.order, total)
    return total.reshape(tree.shape)


def downstream_path(tree: DrainageTree, cell_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """The outlet cell each cell drains to (-1 if none), and the path length to it in metres."""
    size = tree.shape[0] * tree.shape[1]
    root = np.full(size, -1, dtype=np.int64)
    dist = np.full(size, np.nan)
    _downstream(tree.parent, tree.order, tree.shape[1], float(cell_m), root, dist)
    return root.reshape(tree.shape), dist.reshape(tree.shape)


def flood_level(surface, tree: DrainageTree) -> np.ndarray:
    """The lowest water level at which water standing at the outlets reaches each cell.

    That is the highest point on the easiest way in: the cell's own height, unless a barrier
    such as a levee or a dune stands higher. Pass a tree built from the same surface, with the
    open water as outlets. Cells the tree does not reach are infinite.
    """
    level = np.array(surface, dtype=np.float64)
    if level.shape != tree.shape:
        raise ValueError(f"surface {level.shape} must match the tree's grid {tree.shape}")
    flat = level.ravel()
    _highest_on_path(tree.parent, tree.order, flat)
    flat[tree.parent == -2] = np.inf
    return flat.reshape(tree.shape)


def trace_channels(tree: DrainageTree, area, min_area: float, min_cells: int = 1) -> List[np.ndarray]:
    """Channel lines wherever area reaches min_area, as cell indices running upstream.

    Each line follows the largest tributary to its head. A tributary's line starts on the
    cell where it joins, so lines connect when drawn.

    Args:
        area: Result of upstream_total.
        min_area: Smallest area that counts as a channel.
        min_cells: Leave out lines shorter than this.

    Returns:
        List of index arrays, larger rivers first.
    """
    flat = np.asarray(area).ravel()
    keep = flat >= min_area
    child = _main_child(tree.parent, tree.order, flat, keep)
    cells = tree.order[keep[tree.order]]
    parent = tree.parent[cells]
    starts = cells[(parent < 0) | (child[np.maximum(parent, 0)] != cells)]
    lines = []
    for s in starts[np.argsort(-flat[starts], kind="stable")]:
        line = [tree.parent[s]] if tree.parent[s] >= 0 else []
        i = s
        while i >= 0:
            line.append(i)
            i = child[i]
        if len(line) >= max(min_cells, 2):
            lines.append(np.array(line))
    return lines

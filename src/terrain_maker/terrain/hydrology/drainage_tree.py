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
from scipy import ndimage

from terrain_maker.terrain._memory import check_memory
from terrain_maker.terrain._numba_compat import jit
from terrain_maker.terrain.hydrology.routing import D8_DIRECTIONS


class DrainageTree(NamedTuple):
    """Flow paths over a grid.

    parent: The cell each cell drains to; -1 at outlets, -2 where not active.
    order: Active cells, each after the cell it drains to.
    shape: Grid shape.
    """

    parent: np.ndarray
    order: np.ndarray
    shape: Tuple[int, int]

    def flow_direction(self) -> np.ndarray:
        """The tree as a D8 grid, for accumulation.accumulate and the rest of the D8 pipeline.

        Outlets and inactive cells are 0, so pass zero weights where cells are inactive.
        """
        width = self.shape[1]
        step = self.parent - np.arange(self.parent.size)
        code = np.zeros(self.parent.size, dtype=np.uint8)
        for (dr, dc), d8 in D8_DIRECTIONS.items():
            code[(self.parent >= 0) & (step == dr * width + dc)] = d8
        if (code[self.parent >= 0] == 0).any():
            raise ValueError("A flow step does not lead to a neighbouring cell")
        return code.reshape(self.shape)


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


def drain_to_water(dem, water) -> DrainageTree:
    """Drain all the land in a DEM to open water, or off the edge of the grid.

    Args:
        dem: 2D heights.
        water: Boolean mask of the sea and of any lake that water does not leave.

    Returns:
        DrainageTree whose outlets are the water cells along the shore and the land cells on
        the edge. The rest of the water takes no part.
    """
    water = np.asarray(water, dtype=bool)
    land = ~water
    shore = water & ndimage.binary_dilation(land, np.ones((3, 3)))
    edge = np.ones(water.shape, dtype=bool)
    edge[1:-1, 1:-1] = False
    return drainage_tree(dem, shore | (edge & land), land | shore)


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
        area: Result of accumulate(tree.flow_direction()).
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


@jit(nopython=True, cache=True)
def _separated_area(parent, dist, area, first, second):  # pragma: no cover - compiled
    out = np.empty(first.size, dtype=np.float64)
    for k in range(first.size):
        a, b = first[k], second[k]
        gathered_a, gathered_b = area[a], area[b]
        while a != b:
            # Step the one farther from its outlet; an outlet can go no further
            if parent[a] >= 0 and (parent[b] < 0 or dist[a] >= dist[b]):
                gathered_a = area[a]
                a = parent[a]
            elif parent[b] >= 0:
                gathered_b = area[b]
                b = parent[b]
            else:
                gathered_a, gathered_b = area[a], area[b]
                break
        out[k] = min(gathered_a, gathered_b)
    return out


def basin_divides(tree: DrainageTree, area, min_area: float, smooth: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """The ridgelines that part one basin from the next.

    A line runs between two neighbouring cells whose water meets only after each side has
    gathered at least min_area, or never meets. Larger basins therefore have fewer, more
    important lines around them, and every line encloses something.

    Args:
        area: Upstream area of each cell (accumulation.accumulate), on the tree's grid.
        min_area: Smallest basin that gets an outline, in the units of area.
        smooth: Rounds of smoothing that take the cell corners out of the lines.

    Returns:
        (n, 2, 2) line segments as (col, row) in cell-corner coordinates, and for each the area
        of the smaller of the two basins it parts.
    """
    h, w = tree.shape
    area = np.asarray(area, dtype=np.float64).ravel()
    if area.size != h * w:
        raise ValueError(f"area has {area.size} cells and the tree {h * w}")
    _, dist = downstream_path(tree, 1.0)
    dist, cells = np.asarray(dist).ravel(), np.arange(h * w).reshape(h, w)
    segments, sizes = [], []
    for a, b, start, end in ((cells[:, :-1], cells[:, 1:], (1, 0), (1, 1)), (cells[:-1], cells[1:], (0, 1), (1, 1))):
        a, b = a.ravel(), b.ravel()
        # Cells that drain straight into each other are on one stream, and inactive ones on none
        apart = (tree.parent[a] != -2) & (tree.parent[b] != -2) & (tree.parent[a] != b) & (tree.parent[b] != a)
        a, b = a[apart], b[apart]
        size = _separated_area(tree.parent, dist, area, a, b)
        keep = size >= min_area
        corner = np.column_stack([a[keep] % w, a[keep] // w])
        segments.append(np.stack([corner + start, corner + end], axis=1))
        sizes.append(size[keep])
    segments, sizes = np.concatenate(segments), np.concatenate(sizes)
    ids = segments[..., 1] * (w + 1) + segments[..., 0]
    points, index = np.unique(ids, return_inverse=True)
    index = index.reshape(-1, 2)
    at = np.column_stack([points % (w + 1), points // (w + 1)]).astype(np.float64)
    degree = np.bincount(index.ravel(), minlength=len(points))
    for _ in range(smooth):
        total = np.zeros_like(at)
        np.add.at(total, index[:, 0], at[index[:, 1]])
        np.add.at(total, index[:, 1], at[index[:, 0]])
        at = np.where(degree[:, None] > 1, 0.5 * at + 0.5 * total / degree[:, None], at)
    return at[index], sizes

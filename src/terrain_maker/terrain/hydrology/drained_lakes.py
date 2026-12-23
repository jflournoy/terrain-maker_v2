"""
Valleys under reservoirs: rebuild the ground that a dam has flooded.

A DEM has a flat surface where a reservoir is. What is known is the shore around it, the river
below the dam, and often an old survey of the valley. The river bed is laid from the foot of the
dam up into every arm of the lake, and the walls are filled in between the bed and the shore, with
their slope put where the old map drew its contours: close lines are steep ground, and ground with
no lines is a flat floor. Without a map, slopes are even.
"""

from typing import List, NamedTuple

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
from skimage.graph import MCP_Geometric


class DrainedValley(NamedTuple):
    """The ground without a reservoir.

    dem: The DEM, with the valley in place of the water.
    beds: River beds as (n, 2) arrays of row and column, each from its head down.
    level: Height of the water that was taken off.
    foot: Height of the river below the dam.
    """

    dem: np.ndarray
    beds: List[np.ndarray]
    level: float
    foot: float


def drain_lake(dem, lake, cell: float, contours=None, river=None, *, dam_reach: float = 200.0,
               dam_width: float = 160.0, min_arm: float = 500.0) -> DrainedValley:
    """Take one reservoir off a DEM.

    Args:
        dem: Heights. The lake may be flat, or partly drawn down; what is inside it is not used.
        lake: Mask of the one lake, not touching the edge of the grid.
        cell: Cell size in metres.
        contours: Optional contour ink of an old survey, 0-1 (scanned_maps.contour_ink), on the grid.
        river: Optional ink of rivers on the same map, 0-1, which the bed follows.
        dam_reach: How far from the water the river below the dam is looked for (m). Too far, and a steep
            gorge below the dam makes the valley too deep.
        dam_width: Width of the gap cut through the dam (m).
        min_arm: Side arms of the lake shorter than this (m) get no bed of their own.

    Raises:
        ValueError: If the lake is empty, in pieces, on the edge, or no lower ground is near it.
    """
    dem, lake = np.asarray(dem, np.float64), np.asarray(lake, bool)
    if not lake.any() or ndimage.label(lake, np.ones((3, 3)))[1] != 1:
        raise ValueError("lake must be one connected body of water")
    if lake[[0, -1]].any() or lake[:, [0, -1]].any():
        raise ValueError("The lake touches the edge of the grid; use a larger one")
    shore = ndimage.binary_dilation(lake, np.ones((3, 3))) & ~lake
    level = float(np.median(dem[shore]))
    away, near = ndimage.distance_transform_edt(~lake, return_indices=True)
    below = np.where((away > 0) & (away * cell <= dam_reach), dem, np.inf)
    foot = np.unravel_index(below.argmin(), below.shape)
    if not below[foot] < level - 1:
        raise ValueError(f"No ground within {dam_reach:g} m of the lake is below its level of {level:.0f} m")
    # Open the dam: a straight gap from its foot to the water
    a, b = np.array(foot, float), np.array([near[0][foot], near[1][foot]], float)
    row, col = np.mgrid[:dem.shape[0], :dem.shape[1]]
    along = np.clip(((row - a[0]) * (b - a)[0] + (col - a[1]) * (b - a)[1]) / ((b - a) ** 2).sum(), 0, 1)
    off = np.hypot(row - a[0] - along * (b - a)[0], col - a[1] - along * (b - a)[1])
    wet = lake | (off * cell <= max(dam_width / 2, cell))
    wet[[0, -1]] = wet[:, [0, -1]] = False

    ink = np.zeros(dem.shape) if contours is None else np.clip(contours, 0, 1)
    blue = np.zeros(dem.shape) if river is None else np.clip(river, 0, 1)
    middle = ndimage.distance_transform_edt(wet) * cell
    cost = np.where(wet, (0.15 + 3 * ink + 60.0 / middle.clip(cell)) * (1 - 0.85 * blue), -1)

    # Beds: the longest first, then every arm that is still far from one
    height = np.full(dem.shape, np.nan)
    height[foot] = below[foot]
    beds, starts = [], [foot]
    while True:
        reach, _ = MCP_Geometric(np.where(wet, 1.0, -1), fully_connected=True).find_costs(starts)
        reach = np.where(wet & np.isfinite(reach), reach, -1)
        head = np.unravel_index(reach.argmax(), reach.shape)
        if reach[head] * cell < (min_arm if beds else cell):
            break
        search = MCP_Geometric(cost, fully_connected=True)
        search.find_costs(starts, [head])
        path = np.array(search.traceback(head))                 # from a cell with a known height, up
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
        up = height[tuple(path[0])] + (level - height[tuple(path[0])]) * run / run[-1]
        fresh = np.isnan(height[tuple(path.T)])
        height[tuple(path[fresh].T)] = up[fresh]
        beds.append(path[::-1])
        starts += [tuple(p) for p in path[fresh]]

    # Walls: heights that vary most where there is most ink, between the beds and the shore
    known = ~wet | np.isfinite(height)
    fixed = np.where(np.isfinite(height), height, dem)
    index = np.full(dem.shape, -1)
    index[~known] = np.arange((~known).sum())
    ease = 1 / (0.12 + ndimage.gaussian_filter(ink, 12 / cell))
    size = int((~known).sum())
    diagonal, right = np.zeros(size), np.zeros(size)
    rows, cols, values = [], [], []
    here = np.nonzero(~known)
    me = index[here]
    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        there = here[0] + dr, here[1] + dc
        weight = 2 / (1 / ease[here] + 1 / ease[there])
        diagonal += weight
        other = index[there]
        np.add.at(right, me[other < 0], (weight * fixed[there])[other < 0])
        rows.append(me[other >= 0])
        cols.append(other[other >= 0])
        values.append(-weight[other >= 0])
    out = np.where(known, fixed, 0)
    if size:
        matrix = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), (size, size))
        out[here] = spsolve(matrix + sparse.diags(diagonal), right)
    return DrainedValley(out.astype(np.float32), beds, level, float(below[foot]))

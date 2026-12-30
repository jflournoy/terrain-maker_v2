"""Unroll a winding path into a straight or straighter one, with the land on both sides of it."""

import logging
from typing import NamedTuple, Optional

import numpy as np
import shapely
from rasterio import Affine
from rasterio.features import rasterize
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator

EASED = 2                      # how far folds are eased, in the steps between known points
logger = logging.getLogger(__name__)


class Unrolled(NamedTuple):
    """A strip of land along a path, laid out straight, or straighter than it is.

    Attributes:
        dem: Heights, with a column for each step along the path from its start on the left, and a row for each
            step across, from the land on the walker's left at the top to that on the right at the bottom.
            NaN where there is no elevation, and outside a strip that keeps its small bends.
        transform: Affine of the strip in the units of the path. In a straight strip x is the way walked, and y
            the distance from the path, which runs along y = 0.
        layers: {name: array on dem's grid}.
        x, y: Where each cell lies in the CRS of the path.
        path: (n, 2) points of the path on the strip, one for each cell's length walked.
    """

    dem: np.ndarray
    transform: Affine
    layers: dict
    x: np.ndarray
    y: np.ndarray
    path: np.ndarray

    def upright(self) -> "Unrolled":
        """The strip turned to run from its start at the bottom up to its end; the walker's left is on the left.

        A straight path runs up along x = 0, and y is the way walked.
        """
        cell, start, left = self.transform.a, self.transform.c, self.transform.f
        dem, x, y = (np.rot90(grid) for grid in (self.dem, self.x, self.y))
        return Unrolled(dem, Affine(cell, 0, -left, 0, -cell, start + len(dem) * cell),
                        {name: np.rot90(layer) for name, layer in self.layers.items()}, x, y,
                        np.column_stack([-self.path[:, 1], self.path[:, 0]]))


def unroll_path(dem, transform: Affine, path, half_width: float, *, cell: Optional[float] = None,
                smooth: float = 0.0, ease: float = 1.0, keep: float = 0.0, beyond: float = 0.0,
                layers=None) -> Unrolled:
    """Unroll the land along a path, ready for terrain_from_grid.

    Each cell is taken straight out from the path. Straight out from every small bend, the land beyond would be
    crossed over and over, so the farther a cell is from the path, the smoother the course it is measured from:
    beside the path the strip is true to it, and farther out it follows the path's general direction.

    With keep, only the long, slow turns are taken out: the path goes one way on the whole, and still wanders.

    Args:
        dem: Heights on a projected grid.
        transform: Affine of dem.
        path: (n, 2) points x, y in dem's CRS, in the order walked. For a walk out and back, pass one way.
        half_width: How far to go to each side, in the CRS's units.
        cell: Size of the strip's cells. Default: that of dem.
        smooth: How far to smooth the path itself, in the CRS's units. A recorded walk wanders by its GPS error,
            and every wiggle would twist the land beside it; 25 m suits one.
        ease: How smooth the course is at a distance, as a share of the distance. Raise it if much of the strip
            is folded, which is logged.
        keep: Turns over up to about this distance are kept, in the CRS's units: 0 for a straight strip, and
            infinity for the land as it lies. The path's end is then straight ahead of its start.
        beyond: How much land to show past each end, in the CRS's units, straight on from the path.
        layers: {name: array on dem's grid} to unroll as well, such as water.

    Returns:
        Unrolled. Pass its dem, transform and layers to terrain_from_grid, with the CRS of dem for its units.

    Raises:
        ValueError: If the path has no length, leaves the elevation, half_width is not at least a cell, or keep or
            beyond is negative.
    """
    cell = cell or abs(transform.a)
    if half_width < cell:
        raise ValueError(f"half_width {half_width} is less than a cell of {cell}")
    if keep < 0:
        raise ValueError(f"keep {keep} is negative")
    if beyond < 0:
        raise ValueError(f"beyond {beyond} is negative")
    more = round(beyond / cell)
    course = _straight_on(_even_steps(np.asarray(path, float), cell), more)
    across = half_width - cell * (np.arange(round(2 * half_width / cell)) + 0.5)
    spread = np.maximum(ease * np.abs(across), smooth) / cell
    x, y = _straight_out(course, across, spread)
    laid = Affine(cell, 0, -more * cell, 0, -cell, half_width)
    on_strip = np.column_stack([cell * (np.arange(len(course)) - more + 0.5), np.zeros(len(course))])
    if keep:
        on_strip = _one_way(_middle(course, smooth / cell), keep / cell)
        x, y, laid = _onto_grid(*_straight_out(on_strip, across, spread), x, y, cell, max(1, int(smooth / cell / 2)))

    logger.info(f"Unrolled {len(course) * cell:,.0f} by {2 * half_width:,.0f}; {_folded(x, y):.1%} of it is folded")

    def taken(grid, x, y):
        col, row = ~transform * (x, y)
        return ndimage.map_coordinates(np.asarray(grid, float), [row - 0.5, col - 0.5], order=1,
                                       cval=np.nan).astype(np.float32)

    if np.isnan(taken(dem, *_middle(course, smooth / cell).T)).any():
        raise ValueError("The path goes where dem has no elevation")
    layers = {name: taken(layer, x, y) for name, layer in (layers or {}).items()}
    return Unrolled(taken(dem, x, y), laid, layers, x, y, on_strip[more:len(on_strip) - more])


def _even_steps(path, step):
    """The path as points a step apart."""
    if path.ndim != 2 or path.shape[1] != 2:
        raise ValueError(f"path needs shape (n, 2), not {path.shape}")
    way = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    if way[-1] < 2 * step:
        raise ValueError(f"The path is {way[-1]:g} long, less than two cells")
    at = np.arange(step / 2, way[-1], step)
    return np.column_stack([np.interp(at, way, path[:, axis]) for axis in (0, 1)])


def _straight_on(course, more):
    """The course with so many steps more at each end, in the way that it goes over as many steps there."""
    if not more:
        return course
    span, steps = min(more, len(course) - 1), np.arange(1, more + 1)[:, None]
    before, after = (course[0] - course[span]) / span, (course[-1] - course[-1 - span]) / span
    before, after = (way / np.linalg.norm(way) * np.linalg.norm(course[1] - course[0]) for way in (before, after))
    return np.vstack([course[0] + before * steps[::-1], course, course[-1] + after * steps])


def _straight_out(course, across, spread):
    """x and y of the points at each distance across from a course smoothed over spread steps, a value for each."""
    count = len(course)
    # Turned about its ends, the course goes on beyond them in the same direction
    longer = np.vstack([2 * course[0] - course[:0:-1], course, 2 * course[-1] - course[-2::-1]])
    # Less a straight line, it closes on itself, as a Fourier transform takes it to
    line = np.linspace(longer[0], longer[-1], len(longer))
    waves = np.fft.rfft(longer - line, axis=0)
    kept = np.exp(-2 * (np.pi * np.maximum(spread, 1)[:, None] * np.fft.rfftfreq(len(longer))) ** 2)
    smooth = np.fft.irfft(waves * kept[..., None], len(longer), axis=1) + line
    ahead = np.gradient(smooth, axis=1)[:, count - 1:2 * count - 1]
    ahead /= np.linalg.norm(ahead, axis=2, keepdims=True)
    middle = smooth[:, count - 1:2 * count - 1]
    return middle[..., 0] - across[:, None] * ahead[..., 1], middle[..., 1] + across[:, None] * ahead[..., 0]


def _middle(course, spread):
    """A course smoothed over spread steps."""
    return np.column_stack([part[0] for part in _straight_out(course, np.zeros(1), np.array([spread]))])


def _one_way(course, spread):
    """The course less its turning over more than spread steps, its end straight ahead of its start along x."""
    ahead = np.gradient(course, axis=0) @ [1, 1j]
    heading = np.unwrap(np.angle(ahead))
    if np.isfinite(spread):
        heading -= _trend(heading, spread)
    way = np.cumsum(np.abs(ahead) * np.exp(1j * heading))
    way = (way - way[0]) * np.exp(-1j * np.angle(way[-1] - way[0]))
    return np.column_stack([way.real, way.imag])


def _trend(values, spread):
    """A line fitted around each value, the others weighted by a normal curve; it holds up at the ends too."""
    def around(part):
        return ndimage.gaussian_filter1d(part, spread, mode="constant")

    at = np.linspace(-1, 1, len(values))
    weight = around(np.ones(len(values)))
    middle, level = around(at) / weight, around(values) / weight
    slope = (around(at * values) / weight - middle * level) / (around(at ** 2) / weight - middle ** 2)
    return level + slope * (at - middle)


def _onto_grid(across, up, x, y, cell, every):
    """x and y, known at the points of a strip that is not straight, on a grid over it; and the grid's Affine.

    They change so slowly that one point in every so many each way will do. Where the strip folds back over itself,
    beside a sharp bend, the ground is eased into what is around it.
    """
    rim = [np.r_[side[0], side[1:, -1], side[-1, -2::-1], side[-2:0:-1, 0]] for side in (across, up)]
    outline = shapely.make_valid(shapely.Polygon(np.column_stack(rim)))
    left, bottom, right, top = outline.bounds
    grid = Affine(cell, 0, left, 0, -cell, top)
    shape = int(np.ceil((top - bottom) / cell)), int(np.ceil((right - left) / cell))
    inside = rasterize([outline], out_shape=shape, transform=grid).astype(bool)
    few = np.ix_(*(np.unique(np.r_[0:count:every, count - 1]) for count in x.shape))
    known = LinearNDInterpolator(np.column_stack([across[few].ravel(), up[few].ravel()]),
                                 np.column_stack([x[few].ravel(), y[few].ravel()]))
    row, col = np.nonzero(inside)
    found = np.full((2, *shape), np.nan)
    found[:, row, col] = known(*(grid * (col + 0.5, row + 0.5))).T
    folds = np.zeros(shape, bool)
    turned = _turned_over(across, up)
    col, row = (np.floor(part[turned]).astype(int) for part in ~grid * (across, up))
    folds[row.clip(0, shape[0] - 1), col.clip(0, shape[1] - 1)] = True
    return *_eased(found, folds, EASED * every), grid


def _eased(layers, where, spread):
    """Layers smoothed over spread cells around where, and as they are away from it."""
    def around(part):
        return ndimage.gaussian_filter(part, spread, mode="constant")

    if not where.any():
        return layers
    known = np.isfinite(layers[0])
    share = ndimage.gaussian_filter(ndimage.binary_dilation(where, iterations=round(2 * spread)).astype(float), spread)
    weight = np.where(known, around(known.astype(float)), 1)
    return [np.where(known, (1 - share) * layer + share * around(np.where(known, layer, 0)) / weight, np.nan)
            for layer in layers]


def _turned_over(x, y):
    """Where the strip is laid back over itself."""
    (x_down, x_along), (y_down, y_along) = np.gradient(x), np.gradient(y)
    return x_along * y_down - x_down * y_along > 0


def _folded(x, y):
    """The share of the strip that is laid back over itself."""
    return float(_turned_over(x, y)[np.isfinite(x)].mean())

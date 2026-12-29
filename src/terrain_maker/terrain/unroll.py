"""Unroll a winding path into a straight one, with the land on both sides of it."""

import logging
from typing import NamedTuple, Optional

import numpy as np
from rasterio import Affine
from scipy import ndimage

logger = logging.getLogger(__name__)


class Unrolled(NamedTuple):
    """A strip of land along a path, laid out straight.

    Attributes:
        dem: Heights, with a column for each step along the path from its start on the left, and a row for each
            step across, from the land on the walker's left at the top to that on the right at the bottom.
            NaN where there is no elevation.
        transform: Affine of the strip in the units of the path: x is the way walked, and y the distance from
            the path, which runs along y = 0.
        layers: {name: array on dem's grid}.
        x, y: Where each cell lies in the CRS of the path.
    """

    dem: np.ndarray
    transform: Affine
    layers: dict
    x: np.ndarray
    y: np.ndarray

    def upright(self) -> "Unrolled":
        """The strip turned to run from its start at the bottom up to its end; the walker's left is on the left.

        The path runs up along x = 0, and y is the way walked.
        """
        cell, half_width, long = self.transform.a, self.transform.f, self.dem.shape[1] * self.transform.a
        dem, x, y = (np.rot90(grid) for grid in (self.dem, self.x, self.y))
        return Unrolled(dem, Affine(cell, 0, -half_width, 0, -cell, long),
                        {name: np.rot90(layer) for name, layer in self.layers.items()}, x, y)


def unroll_path(dem, transform: Affine, path, half_width: float, *, cell: Optional[float] = None,
                smooth: float = 0.0, ease: float = 1.0, layers=None) -> Unrolled:
    """Unroll the land along a path, ready for terrain_from_grid.

    Each cell is taken straight out from the path. Straight out from every small bend, the land beyond would be
    crossed over and over, so the farther a cell is from the path, the smoother the course it is measured from:
    beside the path the strip is true to it, and farther out it follows the path's general direction.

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
        layers: {name: array on dem's grid} to unroll as well, such as water.

    Returns:
        Unrolled. Pass its dem, transform and layers to terrain_from_grid, with the CRS of dem for its units.

    Raises:
        ValueError: If the path has no length, leaves the elevation, or half_width is not at least a cell.
    """
    cell = cell or abs(transform.a)
    if half_width < cell:
        raise ValueError(f"half_width {half_width} is less than a cell of {cell}")
    course = _even_steps(np.asarray(path, float), cell)
    across = half_width - cell * (np.arange(round(2 * half_width / cell)) + 0.5)
    x, y = _straight_out(course, across, np.maximum(ease * np.abs(across), smooth) / cell)

    folded = _folded(x, y)
    logger.info(f"Unrolled {len(course) * cell:,.0f} by {2 * half_width:,.0f}; {folded:.1%} of it is folded")
    col, row = ~transform * (x, y)
    cells = np.array([row - 0.5, col - 0.5])

    def taken(grid):
        return ndimage.map_coordinates(np.asarray(grid, float), cells, order=1, cval=np.nan).astype(np.float32)

    strip = taken(dem)
    if np.isnan(strip[np.abs(across) <= cell]).any():
        raise ValueError("The path goes where dem has no elevation")
    layers = {name: taken(layer) for name, layer in (layers or {}).items()}
    return Unrolled(strip, Affine(cell, 0, 0, 0, -cell, half_width), layers, x, y)


def _even_steps(path, step):
    """The path as points a step apart."""
    if path.ndim != 2 or path.shape[1] != 2:
        raise ValueError(f"path needs shape (n, 2), not {path.shape}")
    way = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    if way[-1] < 2 * step:
        raise ValueError(f"The path is {way[-1]:g} long, less than two cells")
    at = np.arange(step / 2, way[-1], step)
    return np.column_stack([np.interp(at, way, path[:, axis]) for axis in (0, 1)])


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


def _folded(x, y):
    """The share of the strip that is laid back over itself."""
    (x_down, x_along), (y_down, y_along) = np.gradient(x), np.gradient(y)
    return float((x_along * y_down - x_down * y_along > 0).mean())

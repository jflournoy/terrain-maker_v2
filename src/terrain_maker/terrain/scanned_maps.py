"""
Old paper maps on modern terrain: put scanned, georeferenced sheets on a grid, find how far the
survey sits from the ground, and move it into place.

A scan's georeferencing places the sheet's corners, not its features. Surveys from before the
1927 datum are often 100-300 m off, by an amount that changes across the sheet. The contours
themselves show the error: they crowd together where the ground is steep, so the density of
contour ink can be matched to the slope of a modern DEM.
"""

from typing import NamedTuple, Sequence, Tuple

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from scipy import ndimage
from skimage.graph import MCP_Geometric


class Sheet(NamedTuple):
    """A scanned map: its GeoTIFF, and the (south, west, north, east) degrees of its frame."""

    path: str
    bounds: Tuple[float, float, float, float]


class Shifts(NamedTuple):
    """How far a map must move, in each window: center (x, y), east and north, and correlation."""

    x: np.ndarray
    y: np.ndarray
    east: np.ndarray
    north: np.ndarray
    correlation: np.ndarray


def load_sheets(sheets: Sequence[Sheet], transform, shape, crs: str, move=None) -> np.ndarray:
    """The sheets, cut at their frames and joined, as (row, col, RGB) floats 0-1 on a grid.

    Args:
        transform, shape, crs: The grid.
        move: Optional (east, north) arrays on the grid, in CRS units: how far to move the map.

    Returns:
        RGB; NaN where no sheet reaches.
    """
    out = np.full((*shape, 3), np.nan, np.float32)
    row, col = np.mgrid[:shape[0], :shape[1]]
    x, y = transform * (col + 0.5, row + 0.5)
    if move is not None:
        x, y = x - move[0], y - move[1]
    for sheet in sheets:
        with rasterio.open(sheet.path) as src:
            if src.count < 3:
                raise ValueError(f"{sheet.path} has {src.count} band(s); an RGB scan is needed")
            frame_crs = CRS.from_user_input(src.crs).geodetic_crs
            lon, lat = Transformer.from_crs(crs, frame_crs, always_xy=True).transform(x, y)
            south, west, north, east = sheet.bounds
            inside = (lat >= south) & (lat < north) & (lon >= west) & (lon < east)
            if not inside.any():
                raise ValueError(f"{sheet.path} does not reach the grid")
            sx, sy = Transformer.from_crs(crs, src.crs, always_xy=True).transform(x[inside], y[inside])
            c, r = ~src.transform * (sx, sy)
            for band in range(3):
                out[inside, band] = ndimage.map_coordinates(
                    src.read(band + 1).astype(np.float32), [r - 0.5, c - 0.5], order=1, mode="nearest") / 255
    return out


def paper_color(rgb, cells: int = 400, step: int = 20) -> np.ndarray:
    """The color of the bare paper around each cell: a high percentile over a window cells wide."""
    small = rgb[::step, ::step]
    missing = ~np.isfinite(small).all(axis=2)
    paper = []
    for band in range(3):
        values = np.where(missing, np.nanmedian(small[..., band]), small[..., band])
        top = ndimage.percentile_filter(values, 75, size=max(3, cells // step))
        top = ndimage.gaussian_filter(top, cells / step / 4)
        at = [np.arange(n) / step for n in rgb.shape[:2]]
        paper.append(ndimage.map_coordinates(top, np.meshgrid(*at, indexing="ij"), order=1, mode="nearest"))
    return np.stack(paper, axis=-1).astype(np.float32)


def split_tint(rgb, block: int, window: int = 7, level: float = 0.7) -> Tuple[np.ndarray, np.ndarray]:
    """Part a printed map's lines from the flat colors under them, such as woods, water and built-up areas.

    Printings of one map series differ in their flat colors, so replace those to make their sheets match:
    the map is lines * tint.

    Args:
        rgb: A sheet from load_sheets, finer than the result by a factor of block. NaN is left out.
        block: Cells a side to join into one. Their lighter part shows the color between the lines.
        window: Side in joined cells of the median that removes what is left of lines and letters.
        level: Which share of a block's cells is darker than its flat color.

    Returns:
        (lines, tint), each RGB 0-1 on the coarser grid; NaN where the sheet does not reach.
    """
    rows, cols = (n // block for n in rgb.shape[:2])
    cells = rgb[:rows * block, :cols * block].reshape(rows, block, cols, block, 3).swapaxes(1, 2)
    cells = cells.reshape(rows, cols, block * block, 3)
    missing = ~np.isfinite(cells).all(axis=(2, 3))
    if missing.all():
        raise ValueError("The sheet does not reach the grid")
    k = min(int(level * block * block), block * block - 1)
    tint = np.partition(cells, k, axis=2)[:, :, k]
    near = ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True)
    tint = ndimage.median_filter(tint[tuple(near)], size=(window, window, 1))
    lines = np.clip(cells / np.maximum(tint, 0.02)[:, :, None], 0, 1).mean(axis=2)
    lines[missing] = tint[missing] = np.nan
    return lines, tint


def contour_ink(rgb, paper) -> np.ndarray:
    """How much brown contour ink each cell has: it takes blue light out but leaves red."""
    density = np.log((paper + 0.02) / (np.nan_to_num(rgb, nan=1.0) + 0.02))
    brown = np.clip(density[..., 2] - 0.6 * density[..., 0], 0, 1) * (density[..., 0] < 0.5)
    return np.where(np.isfinite(rgb).all(axis=2), brown, 0)


def water_ink(rgb, paper) -> np.ndarray:
    """How much blue ink each cell has (coastlines, streams, marsh): it takes red light out but leaves blue."""
    density = np.log((paper + 0.02) / (np.nan_to_num(rgb, nan=1.0) + 0.02))
    return np.where(np.isfinite(rgb).all(axis=2), np.clip(density[..., 0] - density[..., 2], 0, 1), 0)


def mapped_water(ink, seeds: Sequence[Tuple[int, int]], cell: float, inside=None,
                 threshold: float = 0.04, gap: float = 40.0, marsh_width: float = 200.0):
    """Open water and marsh drawn on an old map, from its blue ink.

    Open water is flooded from seeds up to the inked coastline; marsh is wide patches of blue ink.

    Args:
        ink: Blue ink (water_ink).
        seeds: (row, col) cells known to be open water, at least one in each body of water.
        cell: Cell size in metres.
        inside: Mask of the cells the map covers. Default: all.
        gap: Openings in the coastline up to twice this wide (m) are closed.
        marsh_width: Patches of ink narrower than this (m) are lines, not marsh.

    Returns:
        (water, marsh) masks.
    """
    inside = np.ones(ink.shape, bool) if inside is None else np.asarray(inside, bool)
    steps = max(1, round(gap / cell))
    coast = ndimage.gaussian_filter(ink, 12 / cell) > threshold
    coast = ndimage.binary_closing(coast, iterations=steps) | ~inside
    bodies, _ = ndimage.label(ndimage.binary_erosion(~coast, iterations=steps))
    found = [bodies[row, col] for row, col in seeds]
    if 0 in found:
        raise ValueError(f"Seeds on ink, or within {gap:g} m of it: {[s for s, k in zip(seeds, found) if k == 0]}")
    # Grow back what the erosion took, and on to the middle of the coastline
    water = ndimage.binary_dilation(np.isin(bodies, found), iterations=steps + max(1, round(32 / cell))) & inside
    # Marsh symbols are close-set dashes: join them, and what is still narrow is a line
    patches = ndimage.binary_closing(ndimage.gaussian_filter(ink, 8 / cell) > 1.5 * threshold,
                                     iterations=max(1, round(32 / cell)))
    marsh = ndimage.binary_opening(patches, iterations=max(1, round(marsh_width / 2 / cell))) & inside & ~water
    return water, marsh


def measure_shifts(ink, dem, transform, window: int = 300, max_shift: float = 480.0,
                   min_relief: float = 0.03) -> Shifts:
    """Match contour ink to the slope of dem, window by window.

    Args:
        ink: Contour ink on dem's grid (contour_ink).
        window: Side of each window in cells; about 2.5 km works well.
        max_shift: Largest shift looked for, in CRS units.
        min_relief: Windows whose slope varies less than this have nothing to match.
    """
    cell = transform.a
    steep = np.hypot(*np.gradient(ndimage.gaussian_filter(dem, 16 / cell), cell))

    def detail(a, sigma_m):
        a = ndimage.gaussian_filter(a, sigma_m / cell)
        return a - ndimage.gaussian_filter(a, 320 / cell)

    ink, steep = detail(ink, 24), detail(np.minimum(steep, 0.6), 16)
    taper, reach = np.outer(np.hanning(window), np.hanning(window)), int(max_shift / cell)
    if reach >= window // 2:
        raise ValueError(f"window {window} is too small to look for shifts of {max_shift}")
    found = []
    for r in range(0, dem.shape[0] - window + 1, window // 2):
        for c in range(0, dem.shape[1] - window + 1, window // 2):
            a, b = ink[r:r + window, c:c + window], steep[r:r + window, c:c + window]
            if (a == 0).mean() > 0.05 or b.std() < min_relief:
                continue
            a, b = (a - a.mean()) * taper, (b - b.mean()) * taper
            match = np.fft.irfft2(np.fft.rfft2(b) * np.conj(np.fft.rfft2(a)), s=a.shape)
            match = np.fft.fftshift(match) / np.sqrt((a ** 2).sum() * (b ** 2).sum())
            mid = window // 2
            match = match[mid - reach:mid + reach + 1, mid - reach:mid + reach + 1]
            i, j = np.unravel_index(match.argmax(), match.shape)
            x, y = transform * (c + mid, r + mid)
            found.append((x, y, (j - reach) * cell, (reach - i) * cell, match.max()))
    if not found:
        raise ValueError("No window has enough relief to match")
    return Shifts(*np.array(found).T)


def fit_shift(shifts: Shifts, transform, shape, min_correlation: float = 0.35, max_residual: float = 80.0,
              degree: int = 1):
    """A smooth (east, north) shift for every cell, from the windows that agree with each other.

    Returns:
        (east, north) arrays on the grid, and the residual (RMS, CRS units) of the windows used.
    """
    x0, y0 = shifts.x.mean(), shifts.y.mean()
    size = max(np.ptp(shifts.x), np.ptp(shifts.y), 1.0) / 2

    def terms(x, y):
        x, y = (x - x0) / size, (y - y0) / size
        return np.stack([x ** i * y ** j for i in range(degree + 1) for j in range(degree + 1 - i)], axis=-1)

    move = np.stack([shifts.east, shifts.north], axis=1)
    use = shifts.correlation >= min_correlation
    use &= np.hypot(*(move - np.median(move[use], axis=0)).T) < 2 * max_residual
    for _ in range(5):
        if use.sum() < 3 * terms(x0, y0).size:
            raise ValueError(f"Only {use.sum()} windows agree; too few to fit a shift")
        fit = np.linalg.lstsq(terms(shifts.x, shifts.y)[use], move[use], rcond=None)[0]
        off = np.hypot(*(move - terms(shifts.x, shifts.y) @ fit).T)
        use = (shifts.correlation >= min_correlation) & (off < max_residual)
    row, col = np.mgrid[:shape[0], :shape[1]]
    east, north = np.moveaxis(terms(*(transform * (col + 0.5, row + 0.5))) @ fit, -1, 0)
    return (east.astype(np.float32), north.astype(np.float32)), float(np.sqrt((off[use] ** 2).mean()))


def follow_line(ink, points: Sequence[Tuple[int, int]], reach: int = 5, gap_cost: float = 8.0) -> np.ndarray:
    """
    Follow a line drawn on a map, such as a road, through points along it.

    Args:
        ink: How much ink there is in each cell, 0 to 1.
        points: (row, col) of points on or near the line, in order.
        reach: How far from each point the ink is looked for (cells).
        gap_cost: What a cell of blank paper costs, where one of full ink costs 1.

    Returns:
        The (row, col) of each cell on the line, in order.
    """
    ink = np.asarray(ink, dtype=np.float32)
    if len(points) < 2:
        raise ValueError(f"A line needs at least two points, got {len(points)}")
    on_ink = []
    for row, col in points:
        if not (0 <= row < ink.shape[0] and 0 <= col < ink.shape[1]):
            raise ValueError(f"The point ({row}, {col}) is outside the map, which is {ink.shape}")
        top, left = max(row - reach, 0), max(col - reach, 0)
        near = ink[top:row + reach + 1, left:col + reach + 1]
        if near.max() <= 0:
            raise ValueError(f"There is no ink within {reach} cells of ({row}, {col})")
        r, c = np.unravel_index(near.argmax(), near.shape)
        on_ink.append((int(top + r), int(left + c)))
    cost = 1 / (1 / gap_cost + (1 - 1 / gap_cost) * np.clip(ink, 0, 1))
    line = [np.array(on_ink[:1])]
    for start, end in zip(on_ink[:-1], on_ink[1:]):
        search = MCP_Geometric(cost)
        search.find_costs([start], [end])
        line.append(np.array(search.traceback(end))[1:].reshape(-1, 2))
    return np.vstack(line)

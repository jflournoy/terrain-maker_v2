"""
Flow lines as smooth vector strokes, for drawing over a rendered or shaded map.

line_layers.py widens lines on the mesh grid instead, which suits lines a few cells wide that
the light should fall on. These strokes stay crisp at any width, down to hairlines.
"""

from typing import NamedTuple

import numpy as np
from scipy import ndimage

from terrain_maker.terrain.hydrology.drainage_tree import DrainageTree, trace_channels


class FlowLines(NamedTuple):
    """Segments of channel lines.

    segments: (N, 2, 2) end points as (column, row), cell centers at +0.5; downstream end first.
    cell: Flat index of the cell at each segment's upstream end, to look up its area or color.
    """

    segments: np.ndarray
    cell: np.ndarray


def flow_lines(tree: DrainageTree, area, min_area: float, dem=None, *, smooth_cells: float = 1.6,
               min_cells: int = 5, flat_relief_m=((10.0, 20.0), (25.0, 4.0))) -> FlowLines:
    """Smoothed channel lines wherever area reaches min_area.

    On flats, routed paths run in straight parallel lines that mean nothing. Pass dem to ask
    for more area there.

    Args:
        tree, area: A drainage tree and its upstream_total.
        dem: Heights in metres, or None to treat all ground alike.
        smooth_cells: Gaussian smoothing along each line, which hides the grid's staircase.
        min_cells: Leave out lines shorter than this.
        flat_relief_m: (relief, factor) pairs, flattest first: where heights within 4 cells
            vary by no more than relief, a line needs factor * min_area.
    """
    w = tree.shape[1]
    flat = np.asarray(area).ravel()
    need = np.full(flat.shape, float(min_area))
    if dem is not None:
        rough = (ndimage.maximum_filter(dem, 9) - ndimage.minimum_filter(dem, 9)).ravel()
        for relief, factor in sorted(flat_relief_m, reverse=True):
            need[rough <= relief] = factor * min_area
    segments, cells = [], []
    for line in trace_channels(tree, area, min_area, min_cells + 1):
        keep = flat[line] >= need[line]
        if not keep[1:].any():
            continue
        line = line[: len(line) - keep[::-1].argmax()]
        if len(line) < min_cells:
            continue
        xy = np.column_stack([line % w, line // w]) + 0.5
        smooth = ndimage.gaussian_filter1d(xy, smooth_cells, axis=0, mode="nearest")
        smooth[0] = xy[0]  # stay joined to the river it runs into
        segments.append(np.stack([smooth[:-1], smooth[1:]], axis=1))
        cells.append(line[1:])
    if not segments:
        raise ValueError(f"No channel reaches an area of {min_area}")
    return FlowLines(np.concatenate(segments), np.concatenate(cells))


def line_crossings(lines: FlowLines, path, size, min_gap: float) -> np.ndarray:
    """Where a path, such as a road, crosses flow lines.

    A road beside a winding stream can cross it many times; within min_gap along the path only
    the crossing with the largest size is kept.

    Args:
        lines: Result of flow_lines.
        path: (N, 2) points as (column, row), cell centers at +0.5 like lines.segments.
        size: Array over the grid, e.g. peak flow, that ranks crossings.
        min_gap: Smallest distance along the path between kept crossings, in cells.

    Returns:
        Indices into lines.segments, in order along the path.
    """
    import shapely

    path = np.asarray(path, dtype=float)
    streams = shapely.linestrings(lines.segments)
    road = shapely.linestrings(np.stack([path[:-1], path[1:]], axis=1))
    at, hit = shapely.STRtree(streams).query(road, predicate="intersects")
    if len(hit) == 0:
        return np.empty(0, dtype=np.int64)
    start = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    point = shapely.centroid(shapely.intersection(road[at], streams[hit]))
    along = start[at] + np.hypot(shapely.get_x(point) - path[at, 0], shapely.get_y(point) - path[at, 1])
    rank = np.asarray(size).ravel()[lines.cell[hit]]
    kept = []
    for k in np.argsort(-rank, kind="stable"):
        if all(abs(along[k] - along[m]) >= min_gap for m in kept):
            kept.append(k)
    kept = np.array(kept)
    return hit[kept[np.argsort(along[kept])]]


def nearest_line(segments_px, half_widths_px, size, reach_px: float = 1.5):
    """The line that claims each pixel, and how far away its center is.

    A pixel goes to the line with the smallest distance / (half width + reach_px), so a wide
    river keeps its whole width where a small stream runs beside it.

    Args:
        segments_px: (N, 2, 2) end points in pixels.
        half_widths_px: (N,) half widths in pixels.
        size: Image (width, height).

    Returns:
        (distance in pixels, index of the segment), both (height, width).
    """
    from PIL import Image, ImageDraw

    from terrain_maker.terrain._memory import EDT_DISTANCES_AND_INDICES, check_memory

    segments, half = np.asarray(segments_px, dtype=float), np.asarray(half_widths_px, dtype=float)
    check_memory(size[0] * size[1], EDT_DISTANCES_AND_INDICES + 24, "nearest flow line")
    best = np.full(size[::-1], np.inf)
    distance, index = np.full(size[::-1], np.inf), np.zeros(size[::-1], dtype=np.int64)
    # Lines within a quarter of each other's width share one distance transform
    level = np.round(np.log(half + reach_px) / np.log(1.25)).astype(int)
    for k in np.unique(level):
        ids = Image.new("I", size, 0)
        draw = ImageDraw.Draw(ids)
        for m in np.flatnonzero(level == k):
            draw.line([tuple(q) for q in segments[m]], fill=int(m) + 1)
        ids = np.asarray(ids)
        if not ids.any():
            continue
        far, (r, c) = ndimage.distance_transform_edt(ids == 0, return_indices=True)
        owner = ids[r, c] - 1
        score = far / (half[owner] + reach_px)
        closer = score < best
        best[closer], distance[closer], index[closer] = score[closer], far[closer], owner[closer]
    return distance, index


def draw_segments(image, segments_px, widths_px, colors, *, shade: float = 0.0):
    """Draw round-capped segments over a PIL image, the widest on top.

    Args:
        image: PIL image.
        segments_px: (N, 2, 2) end points in pixels.
        widths_px: (N,) line widths in pixels; fractions below 1 draw fainter.
        colors: (N, 3 or 4) floats in 0-1.
        shade: 0-1, how much the lines darken where the image below is dark, so they sit in
            the relief instead of floating over it.

    Returns:
        A new RGB image.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure
    from PIL import Image

    xy, widths = np.asarray(segments_px, dtype=float), np.asarray(widths_px, dtype=float)
    colors = np.array(colors, dtype=float)
    mid = xy.mean(axis=1)
    inside = ((mid >= 0) & (mid < np.array(image.size) - 1)).all(axis=1)
    xy, widths, colors, mid = xy[inside], widths[inside], colors[inside], mid[inside].astype(int)
    if shade > 0:
        lum = ndimage.gaussian_filter(np.asarray(image.convert("L")) / 255.0, 3)
        light = np.clip(lum[mid[:, 1], mid[:, 0]] / np.median(lum[lum > 0.2]), 0, 1.2)
        colors[:, :3] = np.clip(colors[:, :3] * (1 - shade + shade * light[:, None]), 0, 1)
    dpi = 200
    fig = Figure(figsize=(image.width / dpi, image.height / dpi), dpi=dpi)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    order = np.argsort(widths, kind="stable")
    ax.add_collection(LineCollection(xy[order], linewidths=widths[order] * 72 / dpi,
                                     colors=colors[order], capstyle="round"))
    ax.set_xlim(0, image.width)
    ax.set_ylim(image.height, 0)
    ax.axis("off")
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    over = Image.fromarray(np.asarray(canvas.buffer_rgba())).resize(image.size)
    return Image.alpha_composite(image.convert("RGBA"), over).convert("RGB")

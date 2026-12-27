"""
Terrain-aware road generalization for drawing roads on maps.

Surveyed road geometry looks wrong at map scale: it wiggles where nothing on the map
explains the wiggle. Uniform smoothing fixes that and breaks something else, because it
also irons out the bends that a canyon or a pass forced on the road.

This module smooths by an amount that depends on the terrain. Each stretch of road is
scored for how far the ground dictates its line (canyon walls, a hillside bench, a ridge
top, a pass). Open ground gets long, calm curves; dictated stretches keep their shape, and
their bends can be exaggerated a little so the reason for them reads at a glance. Where a
road winds up a grade, the surveyed line itself is the story, so nearly all of it is kept.

All coordinates are in a projected CRS in metres, shared by the roads and the DEM.

Typical use::

    from terrain_maker.terrain.road_styling import (
        find_passes, resample_line, route_centerlines, stylize_network)

    lines = [resample_line(l, 50) for route in routes for l in route_centerlines(route)]
    roads = stylize_network(lines, dem_m, dem_transform)
    passes = find_passes(lines[0], dem_m, dem_transform)
"""

import logging

import numpy as np
from scipy import ndimage, signal, sparse
from scipy.sparse.linalg import spsolve

logger = logging.getLogger(__name__)


def resample_line(xy, spacing_m):
    """Points at even spacing (as near spacing_m as divides the length) along a line."""
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2:
        raise ValueError(f"A line needs an (n >= 2, 2) array of points, got shape {xy.shape}")
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    if s[-1] == 0:
        raise ValueError("Line has zero length")
    at = np.linspace(0, s[-1], max(2, int(round(s[-1] / spacing_m)) + 1))
    keep = np.r_[True, np.diff(s) > 0]
    return np.column_stack([np.interp(at, s[keep], xy[keep, k]) for k in (0, 1)])


def _farthest_path(graph, nodes):
    """Longest of the shortest paths in one connected component (double sweep)."""
    from scipy.sparse.csgraph import dijkstra

    d = dijkstra(graph, indices=nodes[0], directed=False)
    start = nodes[np.argmax(d[nodes])]
    d, prev = dijkstra(graph, indices=start, directed=False, return_predecessors=True)
    path = [nodes[np.argmax(d[nodes])]]
    while path[-1] != start:
        path.append(prev[path[-1]])
    return np.array(path), float(d[path[0]])


def route_centerlines(lines, *, merge_m=60.0, cell_m=20.0, min_length_m=2000.0):
    """Collapse one route's carriageways into single centerlines.

    Segments closer than 2 x merge_m fuse into one line. Where the carriageways separate
    by more than that (through different canyons, say), the second one is returned as its
    own line when it is at least min_length_m long.

    Args:
        lines: Coordinate arrays (n, 2) in metres, all from the same route.
        merge_m: Half the largest gap to close between carriageways; one value, or one per
            line. Keep it small for undivided roads, or tight switchbacks fuse.
        cell_m: Working raster cell; the result is accurate to about one cell.
        min_length_m: Drop pieces shorter than this (ramps, interchange loops).

    Returns:
        List of (n, 2) arrays, longest first.
    """
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely import LineString, union_all
    from skimage.morphology import skeletonize

    from terrain_maker.terrain._memory import check_memory

    if len(lines) == 0:
        raise ValueError("No lines given")
    merge = np.broadcast_to(np.asarray(merge_m, dtype=float), len(lines))
    shape = union_all([LineString(l).buffer(m) for l, m in zip(lines, merge)])
    left, bottom, right, top = shape.bounds
    left, top = left - 2 * cell_m, top + 2 * cell_m
    w = int(np.ceil((right - left) / cell_m)) + 2
    h = int(np.ceil((top - bottom) / cell_m)) + 2
    check_memory(w * h, 16, "route centerline raster")
    mask = rasterize([shape], out_shape=(h, w), transform=from_origin(left, top, cell_m, cell_m))
    skel = skeletonize(mask.astype(bool))

    rows, cols = np.nonzero(skel)
    index = np.full(skel.shape, -1)
    index[rows, cols] = np.arange(len(rows))
    i, j, wt = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r2, c2 = rows + dr, cols + dc
        ok = (r2 < h) & (c2 >= 0) & (c2 < w)
        nb = index[r2[ok], c2[ok]]
        i.append(np.nonzero(ok)[0][nb >= 0])
        j.append(nb[nb >= 0])
        wt.append(np.full((nb >= 0).sum(), np.hypot(dr, dc) * cell_m))
    n = len(rows)
    graph = sparse.csr_matrix((np.concatenate(wt), (np.concatenate(i), np.concatenate(j))), (n, n))

    out, alive = [], np.ones(n, dtype=bool)
    while alive.any():
        ids = np.nonzero(alive)[0]
        sub = graph[ids][:, ids]
        count, label = sparse.csgraph.connected_components(sub, directed=False)
        found = False
        for k in range(count):
            nodes = np.nonzero(label == k)[0]
            if len(nodes) * cell_m * np.sqrt(2) < min_length_m:
                alive[ids[nodes]] = False
                continue
            path, length = _farthest_path(sub, nodes)
            if length < min_length_m:
                alive[ids[nodes]] = False
                continue
            alive[ids[path]] = False
            found = True
            p = ids[path]
            out.append((length, np.column_stack([left + (cols[p] + 0.5) * cell_m,
                                                 top - (rows[p] + 0.5) * cell_m])))
        if not found:
            break
    return [xy for _, xy in sorted(out, key=lambda t: -t[0])]


def _sample(dem, transform, x, y):
    col, row = ~transform * (np.asarray(x), np.asarray(y))
    col, row = col - 0.5, row - 0.5
    h, w = dem.shape
    if (col < -0.5).any() or (row < -0.5).any() or (col > w - 0.5).any() or (row > h - 0.5).any():
        raise ValueError("Road (plus its side profiles) leaves the DEM; clip the road or pad the DEM")
    return ndimage.map_coordinates(dem, [row, col], order=1, mode="nearest")


def _side_relief(xy, dem, transform, reach_m, step_m=50.0):
    """Road elevation, and greatest rise and fall within reach on each side of it."""
    t = np.gradient(ndimage.gaussian_filter1d(
        xy, 150.0 / np.hypot(*np.diff(xy, axis=0).T).mean(), axis=0, mode="nearest"), axis=0)
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    normal = np.column_stack([-t[:, 1], t[:, 0]])
    z = _sample(dem, transform, *xy.T)
    off = np.arange(step_m, reach_m + step_m / 2, step_m)
    rise, fall = [], []
    for side in (1, -1):
        p = xy[:, None, :] + side * off[None, :, None] * normal[:, None, :]
        dz = _sample(dem, transform, p[..., 0], p[..., 1]) - z[:, None]
        rise.append(np.maximum(dz.max(axis=1), 0))
        fall.append(np.maximum(-dz.min(axis=1), 0))
    return z, rise, fall


def terrain_control(xy, dem, transform, *, reach_m=600.0, relief_m=(25.0, 100.0), blend_m=600.0):
    """How far the ground dictates the road at each point, from 0 (open) to 1 (dictated).

    A road is dictated where ground rises on both sides (canyon, pass), falls on both
    sides (ridge), or rises on one and falls on the other (hillside bench).

    Args:
        xy: Evenly spaced road points (n, 2), from resample_line.
        dem: Elevation in metres; transform is its affine in the road's CRS.
        reach_m: How far to look on each side.
        relief_m: Relief at which control starts, and at which it is complete.
        blend_m: Distance along the road over which control fades in and out.
    """
    _, (rl, rr), (fl, fr) = _side_relief(xy, dem, transform, reach_m)
    relief = np.max([np.minimum(rl, rr), np.minimum(fl, fr),
                     np.minimum(rl, fr), np.minimum(rr, fl)], axis=0)
    lo, hi = relief_m
    c = np.clip((relief - lo) / (hi - lo), 0, 1)
    spacing = np.hypot(*(np.diff(xy, axis=0).T)).mean()
    return ndimage.gaussian_filter1d(c, blend_m / 2 / spacing, mode="nearest")


def climb_winding(xy, dem, transform, *, window_m=1500.0, turn_deg_km=(70.0, 160.0),
                  climb_m_km=(12.0, 30.0)):
    """How far each point is part of a winding climb, from 0 to 1.

    Both must hold over the window: the road turns a lot for its length, and it gains or
    loses height steadily. City grids turn without climbing; straight grades climb without
    turning; neither scores.

    Args:
        xy: Evenly spaced road points (n, 2), from resample_line.
        window_m: Length of road over which turning and climbing are averaged.
        turn_deg_km: Turning, in degrees per km, where the score starts and is complete.
            Freeways run about 20-60; mountain grades 100-300.
        climb_m_km: Height change, in metres per km, where it starts and is complete.
    """
    spacing = np.hypot(*np.diff(xy, axis=0).T).mean()
    # Raster centerlines carry one-cell jitter, which would count as turning
    line = ndimage.gaussian_filter1d(xy, 40.0 / spacing, axis=0, mode="nearest")
    d = np.gradient(line, axis=0)
    turn = np.abs(np.gradient(np.unwrap(np.arctan2(d[:, 1], d[:, 0]))))
    z = ndimage.gaussian_filter1d(_sample(dem, transform, *xy.T), 150.0 / spacing, mode="nearest")
    climb = np.abs(np.gradient(z))

    def score(per_step, limits):
        per_km = ndimage.gaussian_filter1d(per_step, window_m / 4 / spacing, mode="nearest") * 1000 / spacing
        return np.clip((per_km - limits[0]) / (limits[1] - limits[0]), 0, 1)

    return score(np.degrees(turn), turn_deg_km) * score(climb, climb_m_km)


def _whittaker(xy, wavelength_m, spacing, pinned):
    """Second-difference penalized smoother with a wavelength per point.

    Points where pinned is True do not move.

    Wiggles at wavelength_m keep half their amplitude, shorter ones less, longer ones more.
    """
    n = len(xy)
    lam = (np.asarray(wavelength_m) / (2 * np.pi * spacing)) ** 4
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    fidelity = np.ones(n)
    fidelity[pinned] = 1e7
    A = sparse.diags(fidelity) + D.T @ sparse.diags(lam[1:-1]) @ D
    return np.column_stack([spsolve(A.tocsc(), fidelity * xy[:, k]) for k in (0, 1)])


def stylize_road(xy, control, winding=None, *, open_m=8000.0, dictated_m=900.0, detail_m=250.0,
                 round_m=1200.0, exaggerate=0.35, max_shift_m=400.0, pins=None):
    """Smooth a road hard on open ground and lightly where the terrain dictates it.

    Args:
        xy: Evenly spaced road points (n, 2), from resample_line.
        control: Per-point values from terrain_control.
        winding: Per-point values from climb_winding. None means no winding climbs.
        open_m, dictated_m: Smoothing wavelength where control is 0 and where it is 1:
            bends of that length keep half their amplitude, shorter ones lose more.
        detail_m: Smoothing wavelength where winding is 1; short, to show the surveyed line.
        round_m: Final light smoothing outside winding climbs, so no corner is left sharp.
        exaggerate: Extra amplitude, as a fraction, for bends the terrain dictates.
        max_shift_m: No point moves farther than this from the surveyed road (on top of any
            shift carried from pins). Smoothing relaxes around any point that would.
        pins: Optional (mask, targets): points held at given positions, for junctions and
            shared stretches. Unset ends are pinned where they are.

    Returns:
        (n, 2) array, one point per input point.
    """
    xy, control = np.asarray(xy, dtype=float), np.asarray(control, dtype=float)
    if len(xy) != len(control):
        raise ValueError(f"{len(xy)} points but {len(control)} control values")
    if len(xy) < 5:
        return xy.copy()
    if control.min() < 0 or control.max() > 1:
        raise ValueError("control must lie in [0, 1]")
    winding = np.zeros(len(xy)) if winding is None else np.asarray(winding, dtype=float)
    if len(winding) != len(xy) or winding.min() < 0 or winding.max() > 1:
        raise ValueError("winding needs one value in [0, 1] per point")
    step = np.hypot(*np.diff(xy, axis=0).T)
    spacing = step.mean()
    pinned, target = np.zeros(len(xy), dtype=bool), xy.copy()
    if pins is not None:
        pinned |= pins[0]
        # Carry each pin's displacement along the road, fading, so it is not a jump
        idx = np.nonzero(pinned)[0]
        if len(idx):
            nearest = ndimage.distance_transform_edt(~pinned, return_distances=False,
                                                     return_indices=True)[0]
            fade = np.exp(-0.5 * ((np.arange(len(xy)) - nearest) * spacing / (open_m / 3)) ** 2)
            target = xy + fade[:, None] * (pins[1] - xy)[nearest]
    pinned[[0, -1]] = True
    log_wave = (1 - control) * np.log(open_m) + control * np.log(dictated_m)
    log_wave = (1 - winding) * log_wave + winding * np.log(detail_m)
    rounding = round_m ** (1 - winding) * detail_m ** winding
    trend = _whittaker(target, np.full(len(xy), open_m), spacing, pinned)
    for _ in range(60):
        smooth = _whittaker(target, np.exp(log_wave), spacing, pinned)
        out = smooth + exaggerate * control[:, None] * (smooth - trend)
        out = _whittaker(out, rounding, spacing, pinned)
        shift = np.hypot(*(out - target).T)
        if shift.max() <= max_shift_m:
            return out
        over = np.clip(shift / max_shift_m - 0.95, 0, 1)
        relax = ndimage.gaussian_filter1d((over > 0).astype(float), open_m / 8 / spacing, mode="nearest")
        log_wave = log_wave - 0.35 * relax / relax.max()
        if exaggerate:
            control = control * (1 - 0.3 * relax / relax.max())
    raise RuntimeError(f"Could not keep the road within {max_shift_m} m of its surveyed line "
                       f"(still {shift.max():.0f} m); raise max_shift_m or lower open_m")


def stylize_network(roads, dem, transform, *, join_m=1000.0, beside_m=125.0, shared_m=500.0, **style):
    """Style several roads so that junctions still meet and shared stretches coincide.

    Roads are styled in the order given, most important first. Each later road is pinned to
    the earlier ones where it ends on them, and where it runs along them for shared_m or more.

    Args:
        roads: Evenly spaced point arrays, from resample_line.
        join_m: An end this close to an earlier road is extended to meet it. Mapped routes
            often stop short of a junction because the last stretch is a ramp.
        beside_m: Largest gap at which two roads count as running together.
        shared_m: Shortest stretch of running together that is worth pinning.
        style: Passed to stylize_road.

    Returns:
        List of dicts with "surveyed" (with any extension), "styled", "control" and
        "winding", in input order.
    """
    from scipy.spatial import cKDTree

    done = []
    for xy in roads:
        spacing = np.hypot(*np.diff(xy, axis=0).T).mean()
        if done:
            before = np.vstack([d["surveyed"] for d in done])
            after = np.vstack([d["styled"] for d in done])
            tree = cKDTree(before)
            for end in (0, -1):
                gap, near = tree.query(xy[end])
                if spacing < gap < join_m:
                    bridge = resample_line([xy[end], before[near]], spacing)[1:]
                    xy = np.vstack([bridge[::-1], xy] if end == 0 else [xy, bridge])
        control = terrain_control(xy, dem, transform)
        mask, targets = np.zeros(len(xy), dtype=bool), xy.copy()
        if done:
            for road in done:
                # One road at a time, so a shared stretch never strays to a side road
                gap, near = cKDTree(road["surveyed"]).query(xy)
                runs, count = ndimage.label((gap < beside_m) & ~mask)
                for k in range(1, count + 1):
                    run = runs == k
                    if run.sum() * spacing >= shared_m:
                        mask |= run
                        targets[run] = road["styled"][near[run]]
            for end in (0, -1):
                gap, near = tree.query(xy[end])
                if not mask[end] and gap <= spacing:
                    mask[end] = True
                    targets[end] = after[near]
        winding = climb_winding(xy, dem, transform)
        done.append({"surveyed": xy, "control": control, "winding": winding,
                     "styled": stylize_road(xy, control, winding, pins=(mask, targets), **style)})
    return done


def road_coverage(lines, widths_m, transform, shape, *, supersample=4, cap="round"):
    """Fraction of each grid cell covered by roads, for coloring roads on the mesh.

    Args:
        lines: Road point arrays (n, 2) in the grid's CRS.
        widths_m: Drawn width of each: one value, or one per point to taper along the road.
        transform, shape: The grid, usually the DEM's.
        supersample: Sub-cells per side; edges are smooth to 1 / supersample**2.
        cap: "round" or "flat" ends, for lines of one width; tapered ones are always round.

    Returns:
        float32 array in [0, 1].
    """
    from rasterio import Affine
    from rasterio.features import rasterize
    from shapely import LineString

    from terrain_maker.terrain._memory import check_memory

    if len(lines) != len(widths_m):
        raise ValueError(f"{len(lines)} lines but {len(widths_m)} widths")
    if len(lines) == 0:
        return np.zeros(shape, dtype=np.float32)
    h, w = shape
    check_memory(h * w * supersample ** 2, 1, "road coverage raster")
    shapes = []
    for xy, width in zip(lines, widths_m):
        width = np.broadcast_to(np.asarray(width, dtype=float), len(xy))
        if np.ptp(width) == 0:
            shapes.append(LineString(xy).buffer(width[0] / 2, cap_style=cap))
        else:
            shapes += [LineString(xy[k:k + 2]).buffer((width[k] + width[k + 1]) / 4)
                       for k in range(len(xy) - 1)]
    fine = rasterize(shapes, out_shape=(h * supersample, w * supersample),
                     transform=transform * Affine.scale(1 / supersample), dtype="uint8")
    return fine.reshape(h, supersample, w, supersample).mean(axis=(1, 3), dtype=np.float32)


def grade_roads(dem, transform, lines, *, width_m=150.0, shoulder_m=120.0, max_cut_m=20.0):
    """Cut and fill the terrain so roads lie on a level bench, as built roads do.

    The bench catches the light in a render, so a road across a slope reads as part of it.

    Args:
        dem: Elevation in metres. It is not modified.
        lines: Road point arrays (n, 2) in the DEM's CRS. Pieces that meet end to end are
            graded as one road.
        width_m: Width of the flat bench.
        shoulder_m: Distance beyond its edge over which the ground returns to natural.
        max_cut_m: Largest change in height. Generalized roads stray from the real
            roadbed, and without a limit they would trench through spurs.

    Returns:
        New elevation array, same shape.
    """
    from rasterio.features import rasterize
    from scipy.spatial import cKDTree
    from shapely import LineString, MultiLineString, get_coordinates, line_merge

    if len(lines) == 0:
        return dem.copy()
    joined = line_merge(MultiLineString([LineString(xy) for xy in lines]))
    lines = [get_coordinates(part) for part in getattr(joined, "geoms", [joined])]
    # A step longer than a cell would show as ridges across the shoulder
    step = min(20.0, np.hypot(transform.a, transform.d), np.hypot(transform.b, transform.e))
    points, heights, along, climb = [], [], [], []
    for xy in lines:
        fine = resample_line(xy, step)
        points.append(fine)
        heights.append(ndimage.gaussian_filter1d(_sample(dem, transform, *fine.T), 150.0 / step,
                                                 mode="nearest"))
        run = np.gradient(fine, axis=0)
        length = np.maximum(np.hypot(*run.T), 1e-9)
        along.append(run / length[:, None])
        climb.append(np.gradient(heights[-1]) / length)
    points, heights, along, climb = np.vstack(points), np.concatenate(heights), np.vstack(along), np.concatenate(climb)
    reach = width_m / 2 + shoulder_m
    near = rasterize([LineString(l).buffer(reach) for l in lines],
                     out_shape=dem.shape, transform=transform, dtype="uint8").astype(bool)
    rows, cols = np.nonzero(near)
    x, y = transform * (cols + 0.5, rows + 0.5)
    cells = np.column_stack([x, y])
    gap, at = cKDTree(points).query(cells)
    # Read the road's height beside each cell, between its points rather than at the nearest one
    past = np.clip(((cells - points[at]) * along[at]).sum(axis=1), -step / 2, step / 2)
    level = heights[at] + past * climb[at]
    t = np.clip(1 - (gap - width_m / 2) / shoulder_m, 0, 1)
    change = np.clip(level - dem[near], -max_cut_m, max_cut_m)
    out = dem.copy()
    out[near] += (t * t * (3 - 2 * t) * change).astype(dem.dtype)
    return out


def find_passes(xy, dem, transform, *, reach_m=1200.0, min_climb_m=60.0, min_wall_m=40.0):
    """Points where the road tops a climb with higher ground on both sides.

    Args:
        reach_m: How far to look for the higher ground.
        min_climb_m: Least climb from both directions (topographic prominence along the road).
        min_wall_m: Least rise of the ground above the road on each side.

    Returns:
        List of dicts: index into xy, x, y, elevation_m, climb_m, wall_m; highest climb first.
    """
    z, (rl, rr), _ = _side_relief(xy, dem, transform, reach_m)
    spacing = np.hypot(*np.diff(xy, axis=0).T).mean()
    profile = ndimage.gaussian_filter1d(z, 200.0 / spacing, mode="nearest")
    peaks, info = signal.find_peaks(profile, prominence=min_climb_m)
    out = []
    for i, climb in zip(peaks, info["prominences"]):
        wall = min(rl[i], rr[i])
        if wall >= min_wall_m:
            out.append({"index": int(i), "x": float(xy[i, 0]), "y": float(xy[i, 1]),
                        "elevation_m": float(z[i]), "climb_m": float(climb), "wall_m": float(wall)})
    return sorted(out, key=lambda p: -p["climb_m"])

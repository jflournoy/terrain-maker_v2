"""The beds of Michigan's inland lakes, from the depths the state has measured and drawn by hand since the 1930s.

The state's maps give contours and the deepest points. The shore is today's: each old map is first bent
a little, so that its shore lies on today's, and the bed is then the smoothest that keeps to them all.
"""

import json
from typing import NamedTuple
from urllib.parse import urlencode

import numpy as np
import shapely
from pyproj import Transformer
from scipy import ndimage, sparse
from scipy.interpolate import RBFInterpolator
from scipy.sparse.linalg import spsolve
from shapely.geometry import shape as as_shape

from region import Grid
from terrain_maker.terrain.data_loading import download_file

SERVICE = "https://services3.arcgis.com/Jdnp1TjADvSDxMAX/arcgis/rest/services/DNRHydrologyOPENDATA/FeatureServer"
DEEPEST, CONTOURS = 0, 1   # its layers
MOST = 2000                # records it sends at once
FOOT = 0.3048
CELL_M = 12.0              # the bed is worked out on cells of this size, and finer ones in a small lake
# 0 for a bed that bends like a steel sheet, 1 for one stretched like a drum. Of the values tried, this
# foretold contours that were left out best, by a little
TENSION = 0.02
ASTRAY_M = 250.0           # the farthest that an old shore is taken to be from today's


class Survey(NamedTuple):
    """What was measured in one lake: feet of depth, and lines or points in the map's CRS."""

    name: str
    shore: list
    contours: list         # (feet, line)
    deepest: list          # (feet, point)


def lake_depths(grid, crs, box, folder, lakes):
    """Depth in metres of every cell in a surveyed lake, 0 elsewhere.

    box is the (south, west, north, east) to download, folder where the downloads are kept, and lakes
    the shapes of today's.
    """
    depth = np.zeros(grid.shape, np.float32)
    for survey in surveys(crs, box, folder):
        lines = shapely.union_all([line for _, line in survey.contours])
        lake = max(lakes, key=lambda shape: shapely.intersection(shape, lines).length)
        if not lake.intersects(lines):
            lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(*lines.centroid.coords[0])
            if box[0] <= lat <= box[2] and box[1] <= lon <= box[3]:
                raise ValueError(f"No lake of today lies where {survey.name} was surveyed")
            continue                   # it is past the edge of the map
        depth = np.maximum(depth, lake_bed(lake, bend(survey, lake), grid))
    return depth


def surveys(crs, box, folder):
    """Every lake surveyed in a box."""
    project = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    found = {}
    for layer, kind in ((CONTOURS, "contours"), (DEEPEST, "deepest")):
        for feature in _features(layer, box, folder / f"lake_{kind}_{'_'.join(map(str, box))}.json"):
            of, shape = feature["properties"], shapely.transform(as_shape(feature["geometry"]), project, interleaved=False)
            lake = found.setdefault(of["NewKey"], Survey(of.get("Name") or of.get("LakeName"), [], [], []))
            if layer == DEEPEST:
                lake.deepest.append((of["MaxDepth"], shape))
            elif of["MinDepth"] == 0:
                lake.shore.append(shape)
            else:
                lake.contours.append((of["MinDepth"], shape))
    if not found:
        raise ValueError(f"Michigan has no surveyed lake in {box}")
    return [lake for lake in found.values() if lake.contours]


def _features(layer, box, path):
    south, west, north, east = box
    query = urlencode({"where": "1=1", "geometry": f"{west},{south},{east},{north}", "inSR": 4326, "outSR": 4326,
                       "geometryType": "esriGeometryEnvelope", "outFields": "*", "f": "geojson"})
    features = json.loads(download_file(f"{SERVICE}/{layer}/query?{query}", path).read_text()).get("features")
    if features is None or len(features) >= MOST:
        raise RuntimeError(f"Not all of the lake depths in {box} came; see {path}")
    return features


def bend(survey, lake):
    """The survey, moved so that its shore lies on that of today's lake."""
    if not survey.shore:
        return survey
    old = shapely.get_coordinates([shapely.segmentize(line, 50) for line in survey.shore])[::2]
    old = np.unique(old.round(1), axis=0)
    today = lake.boundary

    def to_shore(points):
        along = shapely.line_locate_point(today, shapely.points(points))
        off = shapely.get_coordinates(shapely.line_interpolate_point(today, along)) - points
        return off, np.hypot(*off.T) < ASTRAY_M

    # First the survey is slid as a whole: each step goes about half of what is left
    slide = np.zeros(2)
    for _ in range(12):
        off, near = to_shore(old + slide)
        if not near.any():
            raise ValueError(f"The old shore of {survey.name} is nowhere near today's")
        slide += off[near].mean(axis=0)
    off, near = to_shore(old + slide)
    move = RBFInterpolator(old[near], slide + off[near], neighbors=min(40, near.sum()), smoothing=near.sum(),
                           kernel="linear")

    def moved(shape):
        return shapely.transform(shapely.segmentize(shape, 30), lambda xy: xy + move(xy))

    return survey._replace(contours=[(feet, moved(line)) for feet, line in survey.contours],
                           deepest=[(feet, shapely.transform(at, lambda xy: xy + move(xy))) for feet, at in survey.deepest])


def lake_bed(lake, survey, grid):
    """Depth in metres of one lake: the smoothest bed through its shore, its contours and its deepest points."""
    depth = np.zeros(grid.shape, np.float32)
    row, col = (np.array(v) for v in zip(*[(~grid.tf * (x, y))[::-1] for x, y in _corners(lake)]))
    rows = slice(max(0, int(row.min()) - 3), min(grid.shape[0], int(row.max()) + 4))
    cols = slice(max(0, int(col.min()) - 3), min(grid.shape[1], int(col.max()) + 4))
    if rows.start >= rows.stop or cols.start >= cols.stop:
        return depth                   # the lake is off the grid
    west, south, east, north = lake.bounds
    cell = min(CELL_M, np.sqrt(lake.area) / 80)
    tf = grid.tf.translation(west - 3 * cell, north + 3 * cell) * grid.tf.scale(cell, -cell)
    coarse = Grid(tf, (int((north - south) / cell) + 6, int((east - west) / cell) + 6))
    feet = _smoothest(coarse.burn([lake]), _measured(survey, coarse))
    feet = ndimage.gaussian_filter(feet, 1.0)      # contours that crowd together leave steps
    fine = grid.window(rows, cols)
    at = [v - 0.5 for v in (~tf * fine.centers())[::-1]]
    depth[rows, cols] = FOOT * ndimage.map_coordinates(feet, at, order=1, mode="nearest") * fine.burn([lake])
    return depth


def _corners(lake):
    west, south, east, north = lake.bounds
    return (west, south), (east, north)


def _measured(survey, grid):
    """Feet of depth in the cells where it was measured, NaN in the rest."""
    known = np.full(grid.shape, np.nan)
    for feet, line in survey.contours + survey.deepest:
        known[grid.burn([line])] = feet
    return known


def _smoothest(inside, known):
    """A surface that is 0 outside, and keeps to what is known inside."""
    wet = inside | ndimage.binary_dilation(inside)
    number = np.full(inside.shape, -1)
    number[wet] = np.arange(wet.sum())
    here = number[inside]
    # At each cell of the lake, how far its depth is from the mean of its four neighbors
    row, col = np.nonzero(inside)
    beside = np.stack([number[row + r, col + c] for r, c in ((0, 1), (0, -1), (1, 0), (-1, 0))])
    each = np.arange(len(here))
    curve = sparse.csr_matrix((np.r_[np.full(len(here), -4.0), np.ones(4 * len(here))],
                               (np.r_[each, np.tile(each, 4)], np.r_[here, beside.ravel()])), (len(here), wet.sum()))
    stretch = sparse.csr_matrix((np.ones(len(here)), (here, each)), (wet.sum(), len(here))) @ -curve
    cost = (1 - TENSION) * curve.T @ curve + TENSION * (stretch + stretch.T) / 2
    value = np.where(inside, known, 0.0)[wet]
    fixed = np.isfinite(value)
    cost = cost.tocsr()
    value[~fixed] = spsolve(cost[~fixed][:, ~fixed].tocsc(), -cost[~fixed][:, fixed] @ value[fixed])
    surface = np.zeros(inside.shape)
    surface[wet] = np.clip(value, 0, np.nanmax(np.where(inside, known, 0)))
    return surface

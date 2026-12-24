"""The beds of Michigan's inland lakes, from the depth contours the state has surveyed since the 1930s."""

import json
from urllib.parse import urlencode

import numpy as np
from pyproj import Transformer
from scipy import ndimage
from shapely.geometry import shape as as_shape
from shapely.ops import transform

from terrain_maker.terrain.data_loading import download_file

SERVICE = "https://gisp.mcgi.state.mi.us/maps/rest/services/BaseMap/Bathymetry/MapServer"
LAYERS = range(2, 8)       # the lakes, by size
MOST = 1000                # records the service sends at once
FOOT = 0.3048
SMOOTH_M = 40.0            # takes the creases out of the bed along the contours


def lake_depths(grid, crs, box, folder):
    """Depth in metres of every cell in a surveyed lake, 0 elsewhere.

    box is the (south, west, north, east) to download, and folder where the downloads are kept.
    """
    depth = np.zeros(grid.shape, np.float32)
    for bands in surveyed(crs, box, folder).values():
        depth = np.maximum(depth, lake_bed(bands, grid))
    return depth


def surveyed(crs, box, folder):
    """The bands of depth of each lake, by the lake's number: (least feet, most feet, shape)."""
    south, west, north, east = box
    project = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    lakes = {}
    for layer in LAYERS:
        query = urlencode({"where": "1=1", "geometry": f"{west},{south},{east},{north}", "inSR": 4326, "outSR": 4326,
                           "geometryType": "esriGeometryEnvelope", "outFields": "ID,LAKE,MIN_DEPTH,MAX_DEPTH",
                           "f": "geojson"})
        name = f"depths_{layer}_{south}_{west}_{north}_{east}.json"
        found = json.loads(download_file(f"{SERVICE}/{layer}/query?{query}", folder / name).read_text())
        if "features" not in found or len(found["features"]) >= MOST:
            raise RuntimeError(f"Not all of the lake depths in {box} came; see {folder / name}")
        for feature in found["features"]:
            of = feature["properties"]
            band = of["MIN_DEPTH"], of["MAX_DEPTH"], transform(project, as_shape(feature["geometry"]))
            lakes.setdefault(of["ID"], []).append(band)
    if not lakes:
        raise ValueError(f"Michigan has no surveyed lake in {box}")
    return lakes


def lake_bed(bands, grid):
    """Depth in metres of one lake: between two contours, the bed slopes evenly from one to the other."""
    least, most = np.zeros((2, *grid.shape), np.float32)
    for low, high, shape in bands:
        here = grid.burn([shape])
        least[here], most[here] = low, high
    if not most.any():
        return most                    # the lake is off the grid
    rows, cols = ndimage.find_objects((most > 0).astype(int))[0]
    rows, cols = (slice(max(0, s.start - 1), s.stop + 1) for s in (rows, cols))
    least, most = least[rows, cols], most[rows, cols]
    feet = least.copy()
    for low, high in {(low, high) for low, high, _ in bands if low < high}:
        here, above, below = (least == low) & (most == high), most <= low, least >= high
        if here.any() and above.any() and below.any():
            up, down = grid.distance(above)[here], grid.distance(below)[here]
            feet[here] += (high - low) * up / (up + down)
    depth = np.zeros(grid.shape, np.float32)
    depth[rows, cols] = FOOT * ndimage.gaussian_filter(feet, SMOOTH_M / grid.cell) * (most > 0)
    return depth


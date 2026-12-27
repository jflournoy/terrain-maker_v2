#!/usr/bin/env python
"""
Canoe Lake: the lakes and bare ridges of Algonquin Park, Ontario, around where its canoe routes start.

A tilted block of terrain from Canada's lidar, which sees the ground under the forest, with every lake,
river and stream in the park's southwest.

    python examples/posters/canoe_lake.py
    python examples/posters/canoe_lake.py --width 1600 --cell 24 --samples 16      # a draft
    python examples/posters/canoe_lake.py --compose-only
    python examples/posters/canoe_lake.py --trip trip.json --words "June 2025"     # a trip of your own

A trip is a JSON list of recordings in order, each with its "start" time and its "line" of (lat, lon).
The map is then framed around it, with a campsite sign at each night's camp.
"""

import itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import shapely
from PIL import Image
from pyproj import Transformer
from rasterio import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling
from scipy import ndimage
from skimage.graph import route_through_array

from lake_country import render_block, water
from poster_style import TODAY, Page, poster_parser, rocks_of, save_print
from region import DATA, Grid, overture
from terrain_maker.terrain.map_render import ViewImage, cut_out
from terrain_maker.terrain.overture import project_shapes
from terrain_maker.terrain.rock_ages import NORTH_AMERICA
from trips import BLACK, SIGN_RED, lay_sign, leg_lines, on_picture, read_trip, tent, way_cover

LIDAR = "https://canelevation-dem.s3.ca-central-1.amazonaws.com/hrdem-mosaic-2m/8_2-mosaic-2m-dtm.tif"
UTM = "EPSG:32617"
CANOE_LAKE = (45.555, -78.715)
WIDE_M, TALL_M = 34_700, 35_000
DATA_BOX = (45.38, -79.02, 45.76, -78.38)       # what is downloaded of the water
FOLDER = DATA / "canoe_lake"
WATER = UTM, DATA_BOX, FOLDER / "water"
EXAGGERATION = 3.5
CREDIT = "Heights \N{MULTIPLICATION SIGN}3.5. Natural Resources Canada lidar, Overture Maps."

TRIP_ROOM = 1.33              # the map's height, in heights of the trip


def main():
    parser = poster_parser(__doc__, __file__, width=5400, cell=10.0, samples=48)
    parser.add_argument("--trip", type=Path, help="JSON file of a trip to draw and to frame the map around")
    parser.add_argument("--words", default="", help="words at the mark on the line of time")
    args = parser.parse_args()
    trip = read_trip(args.trip) if args.trip else []
    grid = frame(trip, args.cell)
    path = args.output_dir / "render.png"
    if not args.compose_only:
        cover = water(grid, *WATER) | (way_cover(whole_way(trip, grid), grid) if trip else {})
        render_block(path, lidar_ground(grid), grid, UTM, cover,
                     width=args.width, exaggeration=EXAGGERATION, samples=args.samples)
    image = Image.open(path)
    if trip:
        lay_camps(image, trip, grid, ViewImage.load(path.with_suffix(".view.json")))
    picture, _ = cut_out(image)
    page = Page((24, 20), picture, "Canoe Lake", CANOE_LAKE, TODAY, args.words,
                rocks=rocks_of(DATA_BOX, source=NORTH_AMERICA))
    save_print(page.finish(CREDIT), args.output_dir / "canoe_lake.png")


def utm(lat, lon):
    return Transformer.from_crs("EPSG:4326", UTM, always_xy=True).transform(lon, lat)


def frame(trip, cell):
    """The map's grid: around Canoe Lake, or closer in around a trip."""
    (x, y), tall = utm(*CANOE_LAKE), TALL_M
    if trip:
        xy = np.column_stack(utm(*np.vstack([leg["line"] for leg in trip]).T))
        (x, y), tall = (xy.min(axis=0) + xy.max(axis=0)) / 2, TRIP_ROOM * np.ptp(xy[:, 1])
    wide = tall * WIDE_M / TALL_M
    return Grid(Affine(cell, 0, x - wide / 2, 0, -cell, y + tall / 2), (round(tall / cell), round(wide / cell)))


def whole_way(trip, grid):
    """The way paddled and carried, with likely lines where the recordings leave gaps."""
    legs = leg_lines(trip, UTM)
    return legs + [between(a[-1], b[0], grid) for a, b in zip(legs, legs[1:]) if np.hypot(*(b[0] - a[-1])) > grid.cell]


def lay_camps(image, trip, grid, view):
    """A campsite sign at each night's camp."""
    legs = leg_lines(trip, UTM)
    days = [leg["start"][:10] for leg in trip]
    camps = [leg[-1] for leg, day, after in zip(legs, days, days[1:]) if day != after]
    for foot in on_picture(camps, lidar_ground(grid), grid, view):
        lay_sign(image, foot, SIGN_RED, tent, BLACK)


def between(start, end, grid):
    """A likely way between two recordings: by water and mapped portages where it can."""
    pad = 60
    (c0, r0), (c1, r1) = (~grid.tf * tuple(point) for point in (start, end))
    rows = slice(max(0, int(min(r0, r1)) - pad), int(max(r0, r1)) + pad)
    cols = slice(max(0, int(min(c0, c1)) - pad), int(max(c0, c1)) + pad)
    part = grid.window(rows, cols)
    wet, trail = water(part, *WATER), part.lines(portages(), 3 * part.cell)
    cost = np.select([wet["lakes"] > 0.5, wet["rivers"] > 0.3, trail > 0.3], [1.0, 1.5, 1.5], 12.0)
    way, _ = route_through_array(cost, *((int(r) - rows.start, int(c) - cols.start) for r, c in ((r0, c0), (r1, c1))))
    middle = np.column_stack(part.tf * (np.array(way)[:, 1] + 0.5, np.array(way)[:, 0] + 0.5))
    return np.vstack([start, ndimage.gaussian_filter1d(middle, 6, axis=0, mode="nearest")[6:-6], end])


def portages():
    """Trails and footways as lines."""
    table = overture(DATA_BOX, "transportation", "segment", ["geometry", "class"], FOLDER / "trails")
    shapes = [project_shapes(row["geometry"], UTM) for row in table.to_pylist() if row["class"] in ("footway", "path")]
    if not shapes:
        raise RuntimeError("Overture has no trails here")
    return [shapely.get_coordinates(shape) for shape in shapes]


def lidar_ground(grid):
    """Heights of the bare ground in metres."""
    path = FOLDER / "ground_{0.c:.0f}_{0.f:.0f}_{0.a:g}m_{1[1]}x{1[0]}.tif".format(*grid)
    if not path.exists():
        ground = read_lidar(*grid)
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", driver="GTiff", height=ground.shape[0], width=ground.shape[1], count=1,
                           dtype="float32", crs=UTM, transform=grid.tf, compress="deflate") as dst:
            dst.write(ground, 1)
    with rasterio.open(path) as src:
        return src.read(1)


def read_lidar(tf, shape, side=500):
    """The lidar on a UTM grid, read in squares of so many cells, many at a time."""
    ground = np.empty(shape, np.float32)

    def read(corner):
        row, col = corner
        part = ground[row:row + side, col:col + side]
        with rasterio.open(f"/vsicurl/{LIDAR}") as src, WarpedVRT(
                src, crs=UTM, transform=tf * Affine.translation(col, row), width=part.shape[1], height=part.shape[0],
                resampling=Resampling.average, nodata=np.nan, dtype="float32") as warped:
            part[:] = warped.read(1)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(read, itertools.product(range(0, shape[0], side), range(0, shape[1], side))))
    if np.isnan(ground).any():
        raise RuntimeError(f"The lidar has gaps here: {np.isnan(ground).mean():.1%} of the ground")
    return ground


if __name__ == "__main__":
    main()

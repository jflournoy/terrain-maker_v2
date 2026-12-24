#!/usr/bin/env python
"""
Canoe Lake: the lakes and bare ridges of Algonquin Park, Ontario, around where its canoe routes start.

A tilted block of terrain from Canada's lidar, which sees the ground under the forest, with every lake,
river and stream in the park's southwest.

    python examples/posters/canoe_lake.py
    python examples/posters/canoe_lake.py --width 1600 --cell 24 --samples 16      # a draft
    python examples/posters/canoe_lake.py --compose-only
    python examples/posters/canoe_lake.py --trip trip.json --dates "June 2025"     # a trip of your own

A trip is a JSON list of recordings in order, each with its "start" time and its "line" of (lat, lon).
The map is then framed around it, with a dot at each night's camp.
"""

import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import seaborn as sns
import shapely
from PIL import Image
from pyproj import Transformer
from rasterio import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling
from scipy import ndimage
from skimage.graph import route_through_array

from poster_style import Page, lay_bands, poster_parser, save_print
from region import DATA, HEIGHT_UNIT, Grid, overture
from terrain_maker.terrain.color_mapping import paint
from terrain_maker.terrain.map_render import ViewImage, cut_out, render_perspective, terrain_from_grid
from terrain_maker.terrain.overture import project_shapes

LIDAR = "https://canelevation-dem.s3.ca-central-1.amazonaws.com/hrdem-mosaic-2m/8_2-mosaic-2m-dtm.tif"
UTM = "EPSG:32617"
CANOE_LAKE = (45.555, -78.715)
WIDE_M, TALL_M = 38_000, 35_000
DATA_BOX = (45.38, -79.02, 45.76, -78.38)       # what is downloaded of the water
FOLDER = DATA / "canoe_lake"
EXAGGERATION = 3.5
CREDIT = "Heights \N{MULTIPLICATION SIGN}3.5. Natural Resources Canada lidar, Overture Maps."

MAKO, LAND = sns.color_palette("mako", as_cmap=True), sns.color_palette("rocket", as_cmap=True)
LAKE_RGB, LAND_PART = MAKO(.88)[:3], (.25, .85)       # pale water in autumn hills
RIVER_M, STREAM_M, STREAM_OPACITY = 45.0, 22.0, 0.4
TRIP_ROOM = 1.47              # the map's height, in heights of the trip
TRIP_WIDTH = 1 / 560          # of the line, in widths of the picture
TRIP_RGB, TRIP_EDGE_RGB = (40, 110, 255), (255, 255, 255)   # blue on white, clear of the hills to color-blind eyes too


def main():
    parser = poster_parser(__doc__, __file__, width=5400, cell=10.0, samples=48)
    parser.add_argument("--trip", type=Path, help="JSON file of a trip to draw and to frame the map around")
    parser.add_argument("--dates", default="", help="words beside the title")
    args = parser.parse_args()
    trip = json.loads(args.trip.read_text()) if args.trip else []
    grid = frame(trip, args.cell)
    path = args.output_dir / "render.png"
    if not args.compose_only:
        render(path, grid, args)
    image = Image.open(path)
    if trip:
        draw_trip(image, trip, grid, ViewImage.load(path.with_suffix(".view.json")))
    picture, _ = cut_out(image, threshold=48)      # near the brightness of the block's side, for a clean edge
    page = Page((24, 20), picture, "Canoe Lake, Algonquin", args.dates)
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


def render(path, grid, args):
    ground = lidar_ground(grid)
    terrain = terrain_from_grid(ground, grid.tf, UTM, colors, water(grid), target_vertices=int(1.05 * ground.size))
    rows, cols = grid.shape
    render_perspective(terrain, path, args.width, round(args.width * .95), look_at=grid.tf * (cols / 2, rows / 2),
                       pitch=56, distance=2.5 * cols * grid.cell, focal_length=74, exaggeration=EXAGGERATION,
                       samples=args.samples, sun_elevation=34, sun_azimuth=305, sun_intensity=.10, sky_strength=.16,
                       boundary_extension=True)


def draw_trip(image, trip, grid, view):
    """The way paddled and carried, as a blue line with a white edge, and a dot at each night's camp."""
    ground = lidar_ground(grid)

    def pixels(xy):
        col, row = ~grid.tf * np.transpose(xy)
        height = ndimage.map_coordinates(ground, [row - 0.5, col - 0.5], order=1, mode="nearest") * HEIGHT_UNIT
        return view.xyz(*np.transpose(xy), height)

    legs = [np.column_stack(utm(*np.transpose(leg["line"]))) for leg in trip]
    joined = [between(a[-1], b[0], grid) for a, b in zip(legs, legs[1:]) if np.hypot(*(b[0] - a[-1])) > grid.cell]
    # Smoothed over about 60 m, for the GPS wanders
    even = [shapely.get_coordinates(shapely.segmentize(shapely.LineString(xy), 30)) for xy in legs + joined]
    lines = [pixels(np.vstack([xy[0], ndimage.gaussian_filter1d(xy, 2, axis=0, mode="nearest")[1:-1], xy[-1]]))
             for xy in even]
    days = [leg["start"][:10] for leg in trip]
    camps = pixels([leg[-1] for leg, day, after in zip(legs, days, days[1:]) if day != after])
    thick = image.width * TRIP_WIDTH
    dots = [[camp, camp + (0.01, 0)] for camp in camps]
    lay_bands(image, lines, 1.6 * thick, 0.9, color=TRIP_EDGE_RGB, shadow=0.5, round_ends=True)
    lay_bands(image, dots, 4.6 * thick, 1.0, color=TRIP_EDGE_RGB, shadow=0.5, round_ends=True)
    lay_bands(image, lines, thick, 1.0, color=TRIP_RGB, round_ends=True)
    lay_bands(image, dots, 3.4 * thick, 1.0, color=TRIP_RGB, round_ends=True)


def between(start, end, grid):
    """A likely way between two recordings: by water and mapped portages where it can."""
    pad = 60
    (c0, r0), (c1, r1) = (~grid.tf * tuple(point) for point in (start, end))
    rows = slice(max(0, int(min(r0, r1)) - pad), int(max(r0, r1)) + pad)
    cols = slice(max(0, int(min(c0, c1)) - pad), int(max(c0, c1)) + pad)
    part = grid.window(rows, cols)
    wet, trail = water(part), part.lines(portages(), 3 * part.cell)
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


def water(grid):
    """How much of each cell is lake, river and stream."""
    table = overture(DATA_BOX, "base", "water", ["geometry", "subtype"], FOLDER / "water")
    lakes, rivers, streams = [], [], []
    for row in table.to_pylist():
        shape = project_shapes(row["geometry"], UTM)
        if row["subtype"] == "physical":
            continue                                   # bays, capes and falls: the names of parts of others
        if "Polygon" in shape.geom_type:
            lakes.append(shape)
        elif "Line" in shape.geom_type:
            parts = [shapely.get_coordinates(part) for part in shapely.get_parts(shape)]
            (rivers if row["subtype"] == "river" else streams).extend(parts)
    return {"lakes": ndimage.gaussian_filter(grid.burn(lakes).astype(np.float32), 0.6),
            "rivers": grid.lines(rivers, max(RIVER_M, 1.3 * grid.cell)),
            "streams": STREAM_OPACITY * grid.lines(streams, max(STREAM_M, 1.3 * grid.cell))}


def colors(z, lakes, rivers, streams):
    low, high = np.nanpercentile(z, [0.5, 99.8])
    start, end = LAND_PART
    rgb = LAND(start + (end - start) * np.clip((z - low) / (high - low), 0, 1))[..., :3]
    for cover in (streams, rivers, lakes):
        rgb = paint(rgb, cover, LAKE_RGB)
    return (255 * np.clip(rgb, 0, 1)).astype(np.uint8)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Canoe Lake: the lakes and bare ridges of Algonquin Park, Ontario, around where its canoe routes start.

A tilted block of terrain from Canada's lidar, which sees the ground under the forest, with every lake,
river and stream in the park's southwest.

    python examples/posters/canoe_lake.py
    python examples/posters/canoe_lake.py --width 1600 --cell 24 --samples 16      # a draft
    python examples/posters/canoe_lake.py --compose-only
"""

import itertools
from concurrent.futures import ThreadPoolExecutor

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

from poster_style import Page, poster_parser, save_print
from region import DATA, Grid, overture
from terrain_maker.terrain.color_mapping import paint
from terrain_maker.terrain.map_render import cut_out, render_perspective, terrain_from_grid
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


def main():
    args = poster_parser(__doc__, __file__, width=5000, cell=10.0, samples=48).parse_args()
    path = args.output_dir / "render.png"
    if not args.compose_only:
        render(path, args)
    picture, _ = cut_out(Image.open(path))
    save_print(Page((24, 20), picture, "Canoe Lake, Algonquin").finish(CREDIT), args.output_dir / "canoe_lake.png")


def render(path, args):
    ground, grid = lidar_ground(args.cell)
    terrain = terrain_from_grid(ground, grid.tf, UTM, colors, water(grid), target_vertices=int(1.05 * ground.size))
    rows, cols = grid.shape
    render_perspective(terrain, path, args.width, round(args.width * .95), look_at=grid.tf * (cols / 2, rows / 2),
                       pitch=56, distance=2.3 * WIDE_M, focal_length=74, exaggeration=EXAGGERATION,
                       samples=args.samples, sun_elevation=34, sun_azimuth=305, sun_intensity=.10, sky_strength=.16,
                       boundary_extension=True)


def lidar_ground(cell):
    """Heights of the bare ground in metres around Canoe Lake, and their grid."""
    path = FOLDER / f"ground_{cell:g}m.tif"
    x, y = Transformer.from_crs("EPSG:4326", UTM, always_xy=True).transform(*CANOE_LAKE[::-1])
    grid = Grid(Affine(cell, 0, x - WIDE_M / 2, 0, -cell, y + TALL_M / 2), (round(TALL_M / cell), round(WIDE_M / cell)))
    if not path.exists():
        ground = read_lidar(*grid)
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", driver="GTiff", height=ground.shape[0], width=ground.shape[1], count=1,
                           dtype="float32", crs=UTM, transform=grid.tf, compress="deflate") as dst:
            dst.write(ground, 1)
    with rasterio.open(path) as src:
        if src.shape != grid.shape or not src.transform.almost_equals(grid.tf, 1e-3):
            raise ValueError(f"{path} covers another area; delete it to fetch this one")
        return src.read(1), grid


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

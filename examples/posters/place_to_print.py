#!/usr/bin/env python
"""
Any place on Earth as a print: give a title, and the south, west, north and east edges in degrees.

    python examples/posters/place_to_print.py "Grand Canyon" 35.96 -112.36 36.34 -111.82
    python examples/posters/place_to_print.py "Birch Shores" 46.091 -86.052 46.342 -85.668 \\
        --exaggeration 10 --look michigan --michigan-depths
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj.aoi import AreaOfInterest
from pyproj.database import query_utm_crs_info
from rasterio.warp import Resampling

from lake_country import LOOKS, lake_shapes, render_block, water, wetlands
from michigan_lakes import lake_depths
from poster_style import OUTPUT, TODAY, Page, rocks_of, save_print
from region import Grid
from terrain_maker.terrain.elevation_tiles import tile_dem
from terrain_maker.terrain.map_render import ViewImage, cut_out
from terrain_maker.terrain.rock_ages import NORTH_AMERICA, STATE_MAPS
from trips import BLACK, LINE_WIDTH, WHITE, cabin, lay_sign, leg_lines, on_picture, read_trip, way_cover

GEOLOGY = {"states": STATE_MAPS, "north-america": NORTH_AMERICA}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("title")
for edge in ("south", "west", "north", "east"):
    parser.add_argument(edge, type=float)
parser.add_argument("--width", type=int, default=5000, help="of the render, in pixels")
parser.add_argument("--inches", nargs=2, type=float, default=(20, 16), help="size of the print")
parser.add_argument("--exaggeration", type=float, default=1.5, help="of the heights; flat country needs more")
parser.add_argument("--look", choices=LOOKS, default="autumn", help="the colors")
parser.add_argument("--michigan-depths", action="store_true", help="show the beds of the lakes Michigan has surveyed")
parser.add_argument("--trip", type=Path, help="JSON file of a trip to draw; trips.py says what is in it")
parser.add_argument("--cabin", nargs=2, type=float, metavar=("LAT", "LON"), help="a place to mark")
parser.add_argument("--words", default="", help="words at the mark on the line of time")
parser.add_argument("--rocks", choices=GEOLOGY, default="states",
                    help="the geologic map: of the 48 states, or for a place outside them, of North America")
parser.add_argument("--compose-only", action="store_true", help="lay out the page again without rendering")
args = parser.parse_args()
edges = south, west, north, east = args.south, args.west, args.north, args.east
middle = (south + north) / 2, (west + east) / 2
folder = OUTPUT / args.title.lower().replace(" ", "_")
waters, lands = (folder / "_".join([kind, *(f"{edge:g}" for edge in edges)]) for kind in ("water", "land"))   # kept

# The ground, in metres, on a grid with three cells to every four pixels of the render
utm = f"EPSG:{query_utm_crs_info('WGS 84', AreaOfInterest(west, south, east, north))[0].code}"
cell = 111_000 * np.cos(np.radians(middle[0])) * (east - west) / (0.75 * args.width)
dem, transform, crs = tile_dem(edges, 14, utm, cell, folder / "tiles", resampling=Resampling.cubic)
grid = Grid(transform, dem.shape)

path = folder / "render.png"
if not args.compose_only:
    # Color the land by height, lay the lakes, rivers and wetlands on it, and look at it from the south
    cover = water(grid, crs, edges, waters) | {"wetlands": wetlands(grid, crs, edges, lands)}
    if args.michigan_depths:
        cover["depth"] = lake_depths(grid, crs, edges, folder, lake_shapes(crs, edges, waters))
    if args.trip:
        cover |= way_cover(leg_lines(read_trip(args.trip), crs), grid, 0.7 * LINE_WIDTH)
    render_block(path, dem, grid, crs, cover, width=args.width, exaggeration=args.exaggeration, look=args.look)

# What is yours
image, view = Image.open(path), ViewImage.load(path.with_suffix(".view.json"))
if args.cabin:
    place = leg_lines([{"line": [args.cabin]}], crs)[0]
    lay_sign(image, on_picture(place, dem, grid, view)[0], WHITE, cabin, BLACK)

picture, _ = cut_out(image)
page = Page(args.inches, picture, args.title, middle, TODAY, args.words,
            rocks=rocks_of(edges, source=GEOLOGY[args.rocks]))
sources = "Terrain Tiles, Overture Maps" + (", State of Michigan" if args.michigan_depths else "")
credit = f"Heights \N{MULTIPLICATION SIGN}{args.exaggeration:g}. {sources}."
save_print(page.finish(credit), folder / f"{folder.name}.png")

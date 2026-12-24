#!/usr/bin/env python
"""
Any place on Earth as a print: give a title, and the south, west, north and east edges in degrees.

    python examples/posters/place_to_print.py "Mount Rainier" 46.72 -121.95 46.99 -121.50
    python examples/posters/place_to_print.py "Birch Shores" 46.15 -85.94 46.32 -85.59 --exaggeration 8
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj.aoi import AreaOfInterest
from pyproj.database import query_utm_crs_info

from lake_country import colors, water
from poster_style import OUTPUT, TODAY, Page, save_print
from region import Grid
from terrain_maker.terrain.elevation_tiles import tile_dem
from terrain_maker.terrain.map_render import render_map, terrain_from_grid

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("title")
for edge in ("south", "west", "north", "east"):
    parser.add_argument(edge, type=float)
parser.add_argument("--width", type=int, default=4500, help="of the render, in pixels")
parser.add_argument("--inches", nargs=2, type=float, default=(20, 16), help="size of the print")
parser.add_argument("--exaggeration", type=float, default=1.5, help="of the heights; flat country needs more")
args = parser.parse_args()
edges = south, west, north, east = args.south, args.west, args.north, args.east
middle = (south + north) / 2, (west + east) / 2
folder = OUTPUT / args.title.lower().replace(" ", "_")

# The ground, in metres, on a grid with as many cells across as the render has pixels
utm = f"EPSG:{query_utm_crs_info('WGS 84', AreaOfInterest(west, south, east, north))[0].code}"
cell = 111_000 * np.cos(np.radians(middle[0])) * (east - west) / args.width
dem, transform, crs = tile_dem(edges, 13, utm, cell, folder / "tiles")

# Color the land by height and lay the water on it, light it from the northwest, and look straight down
wet = water(Grid(transform, dem.shape), utm, edges, folder / "water")
terrain = terrain_from_grid(dem, transform, crs, colors, wet, target_vertices=dem.size)
render_map(terrain, folder / "render.png", args.width, round(args.width * dem.shape[0] / dem.shape[1]),
           exaggeration=args.exaggeration, sun_elevation=45)

page = Page(args.inches, Image.open(folder / "render.png"), args.title, middle, TODAY)
credit = f"Heights \N{MULTIPLICATION SIGN}{args.exaggeration:g}. Terrain Tiles, Overture Maps."
save_print(page.finish(credit), folder / f"{folder.name}.png")

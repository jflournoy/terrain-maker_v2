#!/usr/bin/env python
"""
Any place on Earth as a print: give a title, and the south, west, north and east edges in degrees.

    python examples/posters/place_to_print.py "Mount Rainier" 46.72 -121.95 46.99 -121.50
"""

import argparse
from pathlib import Path

from PIL import Image
from pyproj.aoi import AreaOfInterest
from pyproj.database import query_utm_crs_info

from poster_style import OUTPUT, Page, save_print
from terrain_maker.terrain.color_mapping import elevation_colormap
from terrain_maker.terrain.elevation_tiles import tile_dem
from terrain_maker.terrain.map_render import render_map, terrain_from_grid

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("title")
for edge in ("south", "west", "north", "east"):
    parser.add_argument(edge, type=float)
parser.add_argument("--width", type=int, default=4500, help="of the render, in pixels")
parser.add_argument("--inches", nargs=2, type=float, default=(20, 16), help="size of the print")
args = parser.parse_args()
edges = south, west, north, east = args.south, args.west, args.north, args.east
folder = OUTPUT / args.title.lower().replace(" ", "_")

# The ground, in metres, on a grid with as many cells across as the render has pixels
utm = query_utm_crs_info("WGS 84", AreaOfInterest(west, south, east, north))[0]
cell = 111_000 * (north - south) / args.width
dem, transform, crs = tile_dem(edges, 13, f"EPSG:{utm.code}", cell, folder / "tiles")

# Color by height, light it from the northwest, and look straight down
terrain = terrain_from_grid(dem, transform, crs, lambda z: elevation_colormap(z, "mako", gamma=0.6),
                            target_vertices=dem.size)
render_map(terrain, folder / "render.png", args.width, round(args.width * dem.shape[0] / dem.shape[1]),
           exaggeration=1.5, sun_elevation=45)

page = Page(args.inches, Image.open(folder / "render.png"), args.title)
save_print(page.finish("Terrain Tiles."), folder / f"{Path(folder).name}.png")

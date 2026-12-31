#!/usr/bin/env python
"""
The Mist Trail looking back: from over the top of Nevada Fall, down past Vernal Fall to Happy Isles and Yosemite Valley.

    python examples/posters/mist_trail_back.py
    python examples/posters/mist_trail_back.py --measure heart.csv                # as in mist_trail.py
    python examples/posters/mist_trail_back.py --width 1000 --cell 8 --samples 8  # a draft
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
from rasterio import Affine

import mist_trail as mist
from poster_style import TODAY, Page, poster_parser, rocks_of, save_print
from region import UTM, Grid, utm
from terrain_maker.terrain.clear_water import fill_river
from terrain_maker.terrain.elevation_tiles import raster_dem
from terrain_maker.terrain.map_render import ViewImage, cut_out, render_perspective

INCHES = (16, 20)
SHAPE = 1.05                   # height of the picture over its width
ELEVATION_SCALE = 1e-4         # heights in the mesh, as terrain_from_grid makes it
EXAGGERATION = 1.6
BACK_M, UP_M = 150, 900       # the eye: behind the top of Nevada Fall, and over it
CLEAR_M = 25                   # metres that the ground may hide of a place that is named
AIM = "Vernal Fall"            # what lies in the middle of the picture
LENS_MM = 21
BEHIND_M, AHEAD_M, ASIDE_M = 500, 4100, 2300       # land behind the end of the trail, past its start, and to each side
WAY_M, EDGE_M = 20, 42
LIGHT = dict(sun_elevation=50, sun_azimuth=128, sun_intensity=.25, sky_strength=.12, material="matte")


class Camera(NamedTuple):
    look_at: tuple
    heading: float
    pitch: float
    distance: float


def main():
    parser = poster_parser(__doc__, __file__, width=4600, cell=2, samples=64)
    parser.add_argument("--measure", type=Path, help="as in mist_trail.py")
    args = parser.parse_args()
    path = args.output_dir / "back.png"
    walk = mist.WALKS["nevada-fall"]
    way = mist.trail_through([mist.PLACES[stop] for stop in walk.stops])
    grid = grid_back(way, args.cell)
    ground = raster_dem(mist.LIDAR, *grid, UTM, path=mist.FOLDER / f"lidar_back_{args.cell:g}m.tif").data
    if not args.compose_only:
        render(path, ground, grid, way, args)
    picture, corner = cut_out(Image.open(path))
    page = Page(INCHES, picture, "The Mist Trail", mist.PLACES[walk.stops[-1]], TODAY,
                f"looking back from {walk.stops[-1]}", below=mist.ARROW_ROOM if args.measure else 0, corner=corner,
                rocks=rocks_of(mist.BOX))
    name_places(page, ViewImage.load(path.with_suffix(".view.json")), ground, grid, walk.stops)
    if args.measure:
        mist.key_to(page, mist.read_measure(args.measure).words, left=0, above=-.2)
    save_print(page.finish(mist.CREDIT + f" Heights drawn {EXAGGERATION:g} times."),
               args.output_dir / "mist_trail_back.png")


def name_places(page, view, ground, grid, stops):
    """The name of each place that no mountain hides, over it."""
    heights = ground * ELEVATION_SCALE
    for stop in stops:
        place = utm(*mist.PLACES[stop])
        height = height_at(heights, grid, place)
        if not view.visible(*place, height, heights, grid.tf, clearance=CLEAR_M * ELEVATION_SCALE):
            continue
        at = view.xyz(*place, height) + page.origin
        beside = stop == stops[-1]                     # the trail comes up to the last one from the right
        page.draw.text(tuple(at - ((page.inch(.14), 0) if beside else (0, page.inch(.16)))), stop, font=page.type(.17),
                       fill=mist.PALE, anchor="rm" if beside else "mb", stroke_width=page.inch(.008),
                       stroke_fill=mist.NIGHT)


if __name__ == "__main__":
    main()

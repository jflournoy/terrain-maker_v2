#!/usr/bin/env python
"""
The Mist Trail seen along its length: from over Nevada Fall down to Yosemite Valley, or up from the valley floor.

The ground that hides the trail is see-through there. Or the trail is partly unrolled, to run straight down the picture.

    python examples/posters/mist_trail_back.py
    python examples/posters/mist_trail_back.py --unrolled --solid
    python examples/posters/mist_trail_back.py --unrolled --up                    # from Happy Isles instead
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
from terrain_maker.terrain.map_render import ViewImage, cut_out, in_front_of, render_perspective
from terrain_maker.terrain.unroll import unroll_path

INCHES = (16, 20)
ELEVATION_SCALE = 1e-4         # heights in the mesh, as terrain_from_grid makes it
EXAGGERATION = 1.5
CLEAR_M = 25                   # metres that the ground may hide of a place that is named
BEHIND_M, AHEAD_M, ASIDE_M = 1000, 4100, 2300      # land behind the end of the trail, past its start, aside
KEEP_M, STRIP_M = 350, 2300    # unrolled: the bends that stay, and the land to each side
DOWN_VALLEY = (37.7385, -119.6030), (37.7435, -119.5895), (37.7405, -119.5750)      # the strip goes on along the river
ASTRAY_M = 120                 # a trail is never so far from its course less its small bends
WAY_M, EDGE_M = 20, 42
WINDOW, CLEAREST, OVER_M = .022, .8, 8             # of see-through ground: radians to each side, and how clear
LIGHT = dict(sun_elevation=50, sun_intensity=.25, sky_strength=.12, material="matte")


class View(NamedTuple):
    """The eye, behind one end of the trail and over it, and the place that lies in the middle of the picture."""

    back_m: float
    up_m: float
    aim: str
    lens_mm: float
    shape: float               # height of the picture over its width
    sun_azimuth: float


ACROSS = View(1100, 620, "Vernal Fall", 26, 1.05, 128)
UNROLLED = View(1300, 1700, "Happy Isles", 24, 1.1, 128)
UP = View(1300, 350, "Nevada Fall", 22, 1.3, 150)                  # along the unrolled trail from its start


class Camera(NamedTuple):
    look_at: tuple
    heading: float
    pitch: float
    distance: float


class Scene(NamedTuple):
    ground: np.ndarray
    grid: Grid
    layers: dict               # the water and the trail
    way: np.ndarray
    places: dict
    view: View


def main():
    parser = poster_parser(__doc__, __file__, width=4600, cell=2, samples=64)
    parser.add_argument("--measure", type=Path, help="as in mist_trail.py")
    parser.add_argument("--unrolled", action="store_true", help="take the long turns out of the trail")
    parser.add_argument("--up", action="store_true", help="look up the unrolled trail from its start")
    parser.add_argument("--solid", action="store_true", help="let the ground hide the trail")
    args = parser.parse_args()
    if args.up and not args.unrolled:
        parser.error("--up needs --unrolled")
    path = args.output_dir / (("up" if args.up else "back") + ("_unrolled" if args.unrolled else "") + ".png")
    stops = mist.WALKS["nevada-fall"].stops
    scene = scene_of(stops, args)
    if not args.compose_only:
        render(path, scene, args)
    picture, corner = cut_out(Image.open(path))
    end, words = (stops[0], "looking up from") if args.up else (stops[-1], "looking back from")
    page = Page(INCHES, picture, "The Mist Trail", mist.PLACES[end], TODAY, f"{words} {end}",
                below=mist.ARROW_ROOM if args.measure else 0, corner=corner, rocks=rocks_of(mist.BOX))
    name_places(page, ViewImage.load(path.with_suffix(".view.json")), scene, args)
    if args.measure:
        mist.key_to(page, mist.read_measure(args.measure).words, left=0, above=-.2)
    save_print(page.finish(mist.CREDIT + f" Heights drawn {EXAGGERATION:g} times."),
               args.output_dir / f"mist_trail_{path.stem}.png")


def scene_of(stops, args):
    way = mist.trail_through([mist.PLACES[stop] for stop in stops])
    grid = grid_back(way, args.cell)
    ground = raster_dem(mist.LIDAR, *grid, UTM, path=mist.FOLDER / f"lidar_behind_{args.cell:g}m.tif").data
    layers = mist.waters(grid, np.zeros(grid.shape))
    walked = np.append(0, np.hypot(*np.diff(way, axis=0).T).cumsum())
    places = np.array([utm(*mist.PLACES[stop]) for stop in stops])
    if args.unrolled:
        course = np.vstack([[utm(*at) for at in DOWN_VALLEY], way, utm(*mist.PLACES["Little Yosemite\nValley"])])
        strip = unroll_path(ground, grid.tf, course, STRIP_M, smooth=mist.SMOOTH, keep=KEEP_M, layers=layers).upright()
        before = np.hypot(*np.diff(course[:len(DOWN_VALLEY) + 1], axis=0).T).sum()
        on_strip = mist.on_strip(strip, way)
        step = ((before + walked) / args.cell).astype(int)
        astray = np.hypot(*(on_strip - strip.path[step]).T) > ASTRAY_M         # on a second copy of its land
        way = np.column_stack([np.interp(walked, walked[~astray], part[~astray]) for part in on_strip.T])
        places = mist.on_strip(strip, places)
        ground, grid, layers = strip.dem, Grid(strip.transform, strip.dem.shape), strip.layers
        if args.up:                                    # the land behind the eye would only take memory
            rows = slice(0, int((~strip.transform * (0, way[0, 1] - UP.back_m - 200))[1]))
            ground, layers = ground[rows], {name: layer[rows] for name, layer in layers.items()}
            grid = Grid(strip.transform, ground.shape)
    layers |= mist.trail_cover(grid, way, WAY_M, EDGE_M)           # laid once the land is unrolled, which can copy it
    layers["river"] = layers["river"] * (layers["edge"] < .5)
    if args.measure:
        layers["measure"] = mist.beside(grid, way, walked, *mist.read_measure(args.measure)[1:])
    return Scene(ground, grid, layers, way, dict(zip(stops, places)),
                 UP if args.up else UNROLLED if args.unrolled else ACROSS)


def name_places(page, view, scene, args):
    """The name of each place that no solid mountain hides: to its right, but of the nearest to its left."""
    heights, nearest = scene.ground * ELEVATION_SCALE, list(scene.places)[0 if args.up else -1]
    for stop, place in scene.places.items():
        height = height_at(heights, scene.grid, place)
        if args.solid and not view.visible(*place, height, heights, scene.grid.tf, clearance=CLEAR_M * ELEVATION_SCALE):
            continue
        x, y = view.xyz(*place, height) + page.origin
        side, anchor = (-1, "rm") if stop == nearest else (1, "lm")
        x += side * page.inch(.5 if args.up else .3)
        page.draw.text((x, y), stop, font=page.type(.17), fill=mist.PALE, anchor=anchor,
                       stroke_width=page.inch(.008), stroke_fill=mist.NIGHT)


def grid_back(way, cell):
    """North up, the land that the picture can show."""
    ahead = (way[0] - way[-1]) / np.hypot(*(way[0] - way[-1]))
    aside = np.array([-ahead[1], ahead[0]])
    corners = np.array([way[-1] - BEHIND_M * ahead + side * ASIDE_M * aside for side in (-1, 1)]
                       + [way[0] + AHEAD_M * ahead + side * ASIDE_M * aside for side in (-1, 1)])
    (left, bottom), (right, top) = corners.min(axis=0), corners.max(axis=0)
    return Grid(Affine(cell, 0, left, 0, -cell, top), (round((top - bottom) / cell), round((right - left) / cell)))


def height_at(ground, grid, point):
    row, col, _ = grid.locate(*np.atleast_2d(point).T)
    return float(ground[row[0], col[0]])


def camera_from(eye, aim):
    """The camera at one point that faces another; both are x, y and height as drawn."""
    ahead = np.subtract(aim, eye)
    heading, distance = np.degrees(np.arctan2(ahead[0], ahead[1])), np.linalg.norm(ahead)
    return Camera(tuple(aim), heading, -np.degrees(np.arcsin(ahead[2] / distance)), distance)


def render(path, scene, args):
    ground, grid, layers, way, places, view = scene
    bed, water = fill_river(ground, layers["river"] > .5, grid.tf, shine=0 if args.up else 1)
    near, far = (way[0], way[-1]) if args.up else (way[-1], way[0])
    eye = (*(near + view.back_m * (near - far) / np.hypot(*(near - far))),
           EXAGGERATION * (height_at(ground, grid, near) + view.up_m))
    aim = places[view.aim]
    camera = camera_from(eye, (*aim, EXAGGERATION * height_at(ground, grid, aim)))
    if not args.solid:
        clear = clear_before(way, eye, EXAGGERATION * ground, grid)
        layers = layers | {"clear": clear * (1 - layers["way"]), "edge": layers["edge"] * (clear < .1)}
    lines = {name: layers[name] for name in ("edge", "way", "measure", "clear") if name in layers}
    wet = {name: layers[name] for name in ("river", "streams")}
    render_perspective(mist.land(bed, grid.tf, wet, lines), path, args.width, round(view.shape * args.width),
                       **camera._asdict(), focal_length=view.lens_mm, exaggeration=EXAGGERATION, samples=args.samples,
                       water=water, see_through=not args.solid, sun_azimuth=view.sun_azimuth, **LIGHT)


def clear_before(way, eye, heights, grid):
    """How clear the ground must be to show the trail through it."""
    walked = np.append(0, np.hypot(*np.diff(way, axis=0).T).cumsum())
    along = np.arange(0, walked[-1], 5)
    points = np.column_stack([np.interp(along, walked, part) for part in way.T])
    row, col, _ = grid.locate(*points.T)
    line = np.column_stack([points, heights[row, col]])
    before = in_front_of(line, eye, heights, grid.tf, width=WINDOW, margin=OVER_M)
    return CLEAREST * np.clip(2 * before, 0, 1)        # its rim fades over half the width


if __name__ == "__main__":
    main()

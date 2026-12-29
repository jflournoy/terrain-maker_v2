#!/usr/bin/env python
"""
The Mist Trail unrolled: from Happy Isles past Vernal and Nevada Falls to the top of Half Dome, straight up the page.

Every bend of the trail is straightened and the land beside it comes along, so the walker's left is always on the left.

    python examples/posters/mist_trail.py
    python examples/posters/mist_trail.py --width 900 --cell 12 --samples 12      # a draft
"""

from itertools import pairwise

import networkx as nx
import numpy as np
import shapely
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from PIL import Image

from lake_country import Look, colors, mako, paint, water
from poster_style import MUTED, TODAY, Page, poster_parser, rocks_of, save_print
from region import DATA, UTM, Grid, elevation, overture, utm
from terrain_maker.terrain.map_render import OverheadImage, cut_out, render_overhead, terrain_from_grid
from terrain_maker.terrain.overture import project_shapes
from terrain_maker.terrain.unroll import unroll_path

BOX = (37.69, -119.60, 37.785, -119.48)
STOPS = {"Happy Isles": (37.7325, -119.5580), "Vernal Fall": (37.7275, -119.5436), "Half Dome": (37.7461, -119.5331)}
NAMES = STOPS | {"Nevada Fall": (37.7248, -119.5325), "Little Yosemite\nValley": (37.7318, -119.5155)}
FOLDER = DATA / "mist_trail"
HALF_WIDTH = 1_300             # metres of land on each side
SMOOTH = 40.0                  # metres over which the trail's small wiggles are ignored
WAY_M, EDGE_M = 16, 34         # widths the trail and its dark edge are drawn at
EXAGGERATION = 1.0
DISTANCE = 1.1                 # of the camera, in lengths of the strip
INCHES = (10, 30)
GRANITE = LinearSegmentedColormap.from_list("granite", [
    "#1d1b4b", "#453781", "#8c4a86", "#cf6f72", "#f2ab74", "#fdeac0"])
LOOK = Look(GRANITE, (0, 1), .9, mako(.60, .30), to_rgb("#1d1b4b"), 1.2, (255, 205, 30))
EDGE = to_rgb("#120f2e")
CREDIT = "Terrain Tiles, Overture Maps."


def main():
    args = poster_parser(__doc__, __file__, width=3300, cell=4.0, samples=48).parse_args()
    path = args.output_dir / "render.png"
    way = trail_through(STOPS.values())
    walked = np.append(0, np.hypot(*np.diff(way, axis=0).T).cumsum())
    if not args.compose_only:
        ground, grid = elevation(BOX, args.cell, FOLDER / f"ground_{args.cell:g}m.tif")
        strip = unroll_path(ground, grid.tf, way, HALF_WIDTH, smooth=SMOOTH,
                            layers=water(grid, UTM, BOX, FOLDER / "water")).upright()
        render(path, strip, args)
    picture, corner = cut_out(Image.open(path))
    page = Page(INCHES, picture, "The Mist Trail", STOPS["Happy Isles"], TODAY,
                f"to Half Dome, {walked[-1] / 1609.344:.1f} miles, unrolled", corner=corner, rocks=rocks_of(BOX))
    name_places(page, OverheadImage.load(path.with_suffix(".overhead.npz")), way, walked)
    save_print(page.finish(CREDIT), args.output_dir / "mist_trail.png")


def trail_through(stops):
    """The shortest way on foot from stop to stop, in UTM metres."""
    ways = nx.Graph()
    for row in overture(BOX, "transportation", "segment", ["geometry", "class"], FOLDER / "trails").to_pylist():
        if row["class"] in ("footway", "path", "steps"):
            line = shapely.get_coordinates(project_shapes(row["geometry"], UTM)).round(1)
            ways.add_weighted_edges_from((tuple(a), tuple(b), np.hypot(*(b - a))) for a, b in pairwise(line))
    ways = ways.subgraph(max(nx.connected_components(ways), key=len))
    places = np.array(ways.nodes)
    near = [tuple(places[np.argmin(np.hypot(*(places - utm(*stop)).T))]) for stop in stops]
    legs = [nx.shortest_path(ways, start, end, "weight") for start, end in pairwise(near)]
    return np.array(legs[0] + [point for leg in legs[1:] for point in leg[1:]])


def name_places(page, view, way, walked):
    """The name of each place beside the strip, level with where the trail comes nearest to it."""
    face = page.type(.15)
    for name, place in NAMES.items():
        along = walked[np.argmin(np.hypot(*(way - utm(*place)).T))]
        _, y = np.ravel(view.xy(0, along)) + page.origin
        page.draw.text((page.left - page.inch(.12), y), name, font=face, fill=MUTED, anchor="rm", align="right")


def render(path, strip, args):
    grid = Grid(strip.transform, strip.dem.shape)
    walked = [np.array([[0, 0], [0, strip.dem.shape[0] * grid.cell]])]
    cover = strip.layers | {"edge": grid.lines(walked, EDGE_M), "way": grid.lines(walked, WAY_M)}

    def painted(z, *layers):
        *wet, edge, way = layers
        rgb = paint(colors(LOOK, z, **dict(zip(strip.layers, wet))) / 255, .85 * edge, EDGE)
        return (255 * paint(rgb, way, np.array(LOOK.way) / 255)).astype(np.uint8)

    terrain = terrain_from_grid(strip.dem, strip.transform, UTM, painted, cover,
                                target_vertices=int(1.05 * strip.dem.size))
    render_overhead(terrain, path, args.width, exaggeration=EXAGGERATION, distance=DISTANCE, samples=args.samples,
                    sun_intensity=.12)


if __name__ == "__main__":
    main()

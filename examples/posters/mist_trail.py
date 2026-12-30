#!/usr/bin/env python
"""
The Mist Trail partly unrolled: from Happy Isles past Vernal and Nevada Falls to the top of Half Dome, up the page.

The long turn around Half Dome is taken out and the small bends stay. The land beside the trail comes along, so the
walker's left is always on the left. It is cut out as a solid block, seen from a little to the right, and its wall
shows how far the land stands above the valley floor. A small map has the trail as it really runs.

    python examples/posters/mist_trail.py
    python examples/posters/mist_trail.py --width 900 --cell 12 --samples 12      # a draft
    python examples/posters/mist_trail.py --keep 0                               # quite straight
"""

from itertools import pairwise

import networkx as nx
import numpy as np
import shapely
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from PIL import Image

from lake_country import Look, colors, mako, paint, water
from poster_style import TODAY, Page, poster_parser, rocks_of, save_print
from region import DATA, UTM, Grid, elevation, overture, utm
from terrain_maker.terrain.map_render import OverheadImage, cut_out, render_overhead, solid_block, terrain_from_grid
from terrain_maker.terrain.overture import project_shapes
from terrain_maker.terrain.unroll import unroll_path

BOX = (37.69, -119.60, 37.785, -119.48)
STOPS = {"Happy Isles": (37.7325, -119.5580), "Vernal Fall": (37.7275, -119.5436), "Half Dome": (37.7461, -119.5331)}
NAMES = STOPS | {"Nevada Fall": (37.7248, -119.5325), "Little Yosemite\nValley": (37.7318, -119.5155)}
FOLDER = DATA / "mist_trail"
HALF_WIDTH = 1_150             # metres of land on each side
SMOOTH = 60.0                  # metres over which the trail's small wiggles are ignored
WAY_M, EDGE_M = 16, 34         # widths the trail and its dark edge are drawn at
EXAGGERATION = 1.0
DISTANCE = 1.1                 # of the camera, in lengths of the strip
TILT = 26.0                    # degrees the camera leans over to the right
DEPTH_M = 120                  # of the block below its lowest ground
INCHES = (10, 30)
INSET_INCHES, INSET_PX = 2.7, 1100      # width of the small map
INSET_ROOM = 1.25                        # inches kept free for it under the block
AROUND_M = 650                           # of land around the trail on it
INSET_WAY_M, INSET_EDGE_M = 60, 120
GRANITE = LinearSegmentedColormap.from_list("granite", [
    "#1d1b4b", "#453781", "#8c4a86", "#cf6f72", "#f2ab74", "#fdeac0"])
LOOK = Look(GRANITE, (0, 1), .9, mako(.60, .30), to_rgb("#1d1b4b"), 1.2, (255, 205, 30))
EDGE = to_rgb("#120f2e")
PALE, NIGHT = "#fdf6e6", "#2a2450"        # names on dark land and on light
CREDIT = "Terrain Tiles, Overture Maps."


def main():
    args = poster_parser(__doc__, __file__, width=3300, cell=4.0, samples=48, keep=900.0).parse_args()
    path = args.output_dir / "render.png"
    way = trail_through(STOPS.values())
    walked = np.append(0, np.hypot(*np.diff(way, axis=0).T).cumsum())
    if not args.compose_only:
        ground, grid = elevation(BOX, args.cell, FOLDER / f"ground_{args.cell:g}m.tif")
        strip = unroll_path(ground, grid.tf, way, HALF_WIDTH, smooth=SMOOTH, keep=args.keep,
                            layers=water(grid, UTM, BOX, FOLDER / "water")).upright()
        render(path, strip, args)
        render_inset(path.with_name("inset.png"), ground, grid, way, args)
        np.save(path.with_suffix(".way.npy"), strip.path)
    picture, corner = cut_out(Image.open(path))
    page = Page(INCHES, picture, "The Mist Trail", STOPS["Happy Isles"], TODAY,
                f"to Half Dome, {walked[-1] / 1609.344:.1f} miles, {'partly ' if args.keep else ''}unrolled",
                below=INSET_ROOM, corner=corner, rocks=rocks_of(BOX))
    view = OverheadImage.load(path.with_suffix(".overhead.npz"))
    along = view.xy(*np.load(path.with_suffix(".way.npy")).T) + page.origin
    name_places(page, along, way, walked / walked[-1])
    lay_inset(page, path.with_name("inset.png"))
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


def name_places(page, along, way, walked):
    """The name of each place on the land, just left of where the trail comes nearest to it.

    along is the trail in pixels of the page, in even steps, and walked the share of it before each point of way.
    """
    face, gap = page.type(.15), page.inch(.16)
    for name, place in NAMES.items():
        share = walked[np.argmin(np.hypot(*(way - utm(*place)).T))]
        x, y = along[round(max(share, .015) * (len(along) - 1))] - (gap, 0)
        box = [round(v) for v in page.draw.textbbox((x, y), name, font=face, anchor="rm", align="right")]
        dark = np.asarray(page.image.crop(box).convert("L")).mean() < 150
        page.draw.text((x, y), name, font=face, fill=PALE if dark else NIGHT, anchor="rm", align="right")


def lay_inset(page, path):
    """The small map, in the corner under the block."""
    picture, _ = cut_out(Image.open(path))
    wide = page.inch(INSET_INCHES)
    picture = picture.resize((wide, round(wide * picture.height / picture.width)), Image.LANCZOS)
    page.image.paste(picture, (page.margin, page.line - page.inch(.8) - picture.height), picture)


def render(path, strip, args):
    dem, transform, wet = solid_block(strip.dem, strip.transform, strip.layers, depth=DEPTH_M)
    dry = 1 - wet.pop("wall")
    lines = trail_cover(Grid(transform, dem.shape), strip.path, WAY_M, EDGE_M)
    terrain = land(dem, transform, *({name: layer * dry for name, layer in part.items()} for part in (wet, lines)))
    render_overhead(terrain, path, args.width, exaggeration=EXAGGERATION, distance=DISTANCE, tilt=TILT,
                    samples=args.samples, sun_intensity=.12)


def render_inset(path, ground, grid, way, args):
    """The land that the trail runs through, north up."""
    row, col, _ = grid.locate(*way.T)
    around = round(AROUND_M / grid.cell)
    rows, cols = (slice(at.min() - around, at.max() + around) for at in (row, col))
    grid = grid.window(rows, cols)
    terrain = land(ground[rows, cols], grid.tf, water(grid, UTM, BOX, FOLDER / "water"),
                   trail_cover(grid, way, INSET_WAY_M, INSET_EDGE_M))
    render_overhead(terrain, path, INSET_PX, exaggeration=EXAGGERATION, samples=args.samples, sun_intensity=.12)


def trail_cover(grid, way, wide, edge):
    """How much of each cell the trail and its dark edge cover."""
    return {"edge": grid.lines([way], edge), "way": grid.lines([way], wide)}


def land(dem, transform, wet, lines):
    """The terrain, colored by height, with its water and the trail on it."""
    def painted(z, *layers):
        *water, edge, way = layers
        rgb = paint(colors(LOOK, z, **dict(zip(wet, water))) / 255, .85 * edge, EDGE)
        return (255 * paint(rgb, way, np.array(LOOK.way) / 255)).astype(np.uint8)

    return terrain_from_grid(dem, transform, UTM, painted, wet | lines, target_vertices=int(1.05 * dem.size))


if __name__ == "__main__":
    main()

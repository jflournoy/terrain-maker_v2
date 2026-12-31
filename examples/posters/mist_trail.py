#!/usr/bin/env python
"""
The Mist Trail, climbing the page: from Happy Isles past Vernal Fall to the top of Nevada Fall, or on to the top of
Half Dome.

It is seen from straight overhead, close enough that the high ground leans out. The land around Nevada Fall is as it
is, turned so that the trail climbs. The way to Half Dome is partly unrolled: the long turns are taken out and the small
bends stay, and the land beside the trail comes along, so the walker's left is always on the left. A small map has that
trail as it really runs.

    python examples/posters/mist_trail.py
    python examples/posters/mist_trail.py --to nevada-fall
    python examples/posters/mist_trail.py --to nevada-fall --measure heart.csv   # metres along the trail and a measure
    python examples/posters/mist_trail.py --width 900 --cell 12 --samples 12      # a draft
    python examples/posters/mist_trail.py --keep 0                               # quite straight
"""

from itertools import pairwise
import json
from pathlib import Path
from typing import NamedTuple

import networkx as nx
import numpy as np
import shapely
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from PIL import Image
from rasterio import Affine
from scipy import ndimage
from scipy.spatial import cKDTree

from lake_country import Look, colors, mako, paint
from poster_style import MUTED, TODAY, Page, poster_parser, rocks_of, save_print
from region import DATA, UTM, Grid, overture, utm
from terrain_maker.terrain.clear_water import fill_river
from terrain_maker.terrain.elevation_tiles import raster_dem
from terrain_maker.terrain.map_render import OverheadImage, cut_out, render_overhead, solid_block, terrain_from_grid
from terrain_maker.terrain.overture import project_shapes
from terrain_maker.terrain.water_bodies import query_arcgis_layer
from terrain_maker.terrain.unroll import unroll_path

LIDAR = [f"https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/CA_YosemiteNP_2019_D19/TIFF/"
         f"USGS_1M_11_{square}_CA_YosemiteNP_2019_D19.tif" for square in ("x26y418", "x26y419", "x27y418", "x27y419")]
BOX = (37.69, -119.60, 37.785, -119.48)
PLACES = {"Happy Isles": (37.7325, -119.5580), "Vernal Fall": (37.7275, -119.5436),
          "Nevada Fall": (37.7248, -119.5325), "Little Yosemite\nValley": (37.7318, -119.5155),
          "Half Dome": (37.7461, -119.5331)}


class Measure(NamedTuple):
    words: str
    along: np.ndarray
    values: np.ndarray


class Walk(NamedTuple):
    stops: tuple
    half_width: float        # metres of land on each side
    keep: float              # as in unroll_path; not used on land that stays as it is
    around: float            # metres of land around the trail on the small map
    inches: tuple
    unrolled: bool = True    # or the land as it is, turned so that the trail climbs the page


WALKS = {"nevada-fall": Walk(("Happy Isles", "Vernal Fall", "Nevada Fall"), 1_150, 0, 500, (16, 24),
                             unrolled=False),
         "half-dome": Walk(("Happy Isles", "Vernal Fall", "Half Dome"), 1_150, 900, 650, (10, 30))}
FOLDER = DATA / "mist_trail"
SMOOTH = 60.0                  # metres over which the trail's small wiggles are ignored
BEYOND_M = 420                 # metres of land past each end of the trail
WAY_M, EDGE_M = 16, 34         # widths the trail and its dark edge are drawn at
EXAGGERATION = 1.0
DISTANCE = 1.8                 # of the camera, in lengths of the strip
TILT = 0.0                     # degrees the camera leans over to the right; past 10, cliffs hide the trail
# A high sun keeps the cliffs' shadows short; a weak sky keeps them clear of haze.
LIGHT = dict(sun_elevation=58, sun_intensity=.32, sky_strength=.10, material="matte")
DEPTH_M = 120                  # of the block below its lowest ground
INSET_INCHES, INSET_PX = 2.7, 1100      # width of the small map
INSET_ROOM = 1.25                        # inches kept free for it under the block
INSET_WAY_M, INSET_EDGE_M = 60, 120
ARROW_ROOM = .45                          # or for the arrow to the north
BESIDE_M = 300                 # places farther than this from the trail get no name
GRANITE = LinearSegmentedColormap.from_list("granite", [
    "#1d1b4b", "#453781", "#8c4a86", "#cf6f72", "#f2ab74", "#fdeac0"])
LOOK = Look(GRANITE, (0, 1), .9, mako(.60, .30), to_rgb("#1d1b4b"), 1.2, (255, 205, 30))
EDGE = to_rgb("#120f2e")
MEASURE = LinearSegmentedColormap.from_list("measure", ["#6379b8", "#a7adb6", "#e3cc74", "#fff12b"])
WASHED = .5                               # how much of the ground under the river takes the color of its bed
BED = to_rgb("#cfd8c8")                   # the ground under the river
NHD_AREAS = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/9"
RIVER_M, REACH_M = 8, 60                  # width of a creek without surveyed banks; and how far banks lie from a line
STREAM_M, STREAM = 7, .5
SHORT_M = 150                             # scraps of stream shorter than this are left out
PALE, NIGHT = "#fdf6e6", "#2a2450"        # names on dark land and on light
CREDIT = "Heights: USGS lidar, 2019. Trail and river: Overture Maps, USGS."


def main():
    parser = poster_parser(__doc__, __file__, width=3300, cell=1.25, samples=48)
    parser.add_argument("--to", choices=WALKS, default="half-dome")
    parser.add_argument("--measure", type=Path,
                        help="color the trail by a CSV of metres along it and a measure, such as heart rate")
    parser.add_argument("--keep", type=float, help="bends shorter than this many metres stay; 0 for quite straight")
    args = parser.parse_args()
    walk = WALKS[args.to]
    keep = walk.keep if args.keep is None else args.keep
    path = args.output_dir / f"{args.to}.png"
    way = trail_through([PLACES[stop] for stop in walk.stops])
    walked = np.append(0, np.hypot(*np.diff(way, axis=0).T).cumsum())
    if not args.compose_only:
        grid = grid_around(way, walk.half_width + BEYOND_M + 300, args.cell)
        ground = raster_dem(LIDAR, *grid, UTM, path=FOLDER / f"lidar_{args.to}_{args.cell:g}m.tif").data
        course = way if walk.unrolled else line_through(way)
        lines = trail_cover(grid, way, WAY_M, EDGE_M)
        if args.measure:
            lines["measure"] = beside(grid, way, walked, *read_measure(args.measure)[1:])
        strip = unroll_path(ground, grid.tf, course, walk.half_width, smooth=SMOOTH, keep=keep, beyond=BEYOND_M,
                            layers=waters(grid, lines["edge"]) | lines).upright()
        render(path, strip, args)
        if walk.unrolled:
            render_inset(path.with_suffix(".inset.png"), ground, grid, way, walk.around, args)
        np.save(path.with_suffix(".way.npy"), on_strip(strip, way))
    picture, corner = cut_out(Image.open(path))
    page = Page(walk.inches, picture, "The Mist Trail", PLACES["Happy Isles"], TODAY,
                f"to {walk.stops[-1]}, {walked[-1] / 1609.344:.1f} miles"
                + (f", {'partly ' if keep else ''}unrolled" if walk.unrolled else ""),
                below=INSET_ROOM if walk.unrolled else ARROW_ROOM, corner=corner, rocks=rocks_of(BOX))
    view = OverheadImage.load(path.with_suffix(".overhead.npz"))
    along = view.xy(*np.load(path.with_suffix(".way.npy")).T) + page.origin
    name_places(page, along, way)
    if walk.unrolled:
        lay_inset(page, path.with_suffix(".inset.png"))
    else:
        point_north(page, way[-1] - way[0])
    if args.measure:
        key_to(page, read_measure(args.measure).words)
    save_print(page.finish(CREDIT), args.output_dir / f"mist_trail_{args.to}.png")


def grid_around(way, margin, cell):
    """The grid of the land within margin metres of a way, east, west, north and south."""
    (left, bottom), (right, top) = way.min(axis=0) - margin, way.max(axis=0) + margin
    return Grid(Affine(cell, 0, left, 0, -cell, top), (round((top - bottom) / cell), round((right - left) / cell)))


def trail_through(stops):
    """The shortest way on foot from stop to stop, in UTM metres."""
    rows = overture(BOX, "transportation", "segment", ["geometry", "class"], FOLDER / "trails").to_pylist()
    return shortest([row["geometry"] for row in rows if row["class"] in ("footway", "path", "steps")],
                    [utm(*stop) for stop in stops])


def line_through(way):
    """The straight line from the start of a way to its end, moved sideways to have as much of the way on each side."""
    ahead = way[-1] - way[0]
    right = np.array([ahead[1], -ahead[0]]) / np.hypot(*ahead)
    aside = (way - way[0]) @ right
    return way[[0, -1]] + (aside.min() + aside.max()) / 2 * right


def shortest(shapes, stops):
    """The shortest way along lines through the points of them nearest to each stop."""
    ways = nx.Graph()
    for shape in shapes:
        line = shapely.get_coordinates(project_shapes(shape, UTM)).round(1)
        ways.add_weighted_edges_from((tuple(a), tuple(b), np.hypot(*(b - a))) for a, b in pairwise(line))
    ways = ways.subgraph(max(nx.connected_components(ways), key=len))
    places = np.array(ways.nodes)
    near = [tuple(places[np.argmin(np.hypot(*(places - stop).T))]) for stop in stops]
    legs = [nx.shortest_path(ways, start, end, "weight") for start, end in pairwise(near)]
    return np.array(legs[0] + [point for leg in legs[1:] for point in leg[1:]])


def on_strip(strip, way):
    """Where the points of a way lie on a strip, at the cells nearest to them."""
    row, col = np.nonzero(np.isfinite(strip.x))
    away, nearest = cKDTree(np.column_stack([strip.x[row, col], strip.y[row, col]])).query(way)
    if away.max() > 2 * strip.transform.a:
        raise ValueError(f"The trail goes {away.max():.0f} m off the strip")
    return np.column_stack(strip.transform * (col[nearest] + .5, row[nearest] + .5))


def name_places(page, along, way):
    """The name of each place that the trail passes, just left of it, or to the right where the trail is in the way.

    along is the points of way in pixels of the page.
    """
    face, gap, clear = page.type(.15), page.inch(.55), page.inch(.1)
    for name, place in PLACES.items():
        away = np.hypot(*(way - utm(*place)).T)
        if away.min() > BESIDE_M:
            continue
        x, y = along[away.argmin()]
        for at, anchor, align in (((x - gap, y), "rm", "right"), ((x + gap, y), "lm", "left")):
            left, top, right, bottom = page.draw.textbbox(at, name, font=face, anchor=anchor, align=align)
            inside = (along > (left - clear, top - clear)) & (along < (right + clear, bottom + clear))
            if not inside.all(axis=1).any():
                break
        box = [round(v) for v in (left, top, right, bottom)]
        dark = np.asarray(page.image.crop(box).convert("L")).mean() < 150
        page.draw.text(at, name, font=face, fill=PALE if dark else NIGHT, anchor=anchor, align=align)


def key_to(page, words, left=.75, above=.3):
    """The colors of the measure from lowest to highest, at inches from the margin and over the page's bottom."""
    left, middle = page.margin + page.inch(left), page.bottom - page.inch(above)
    wide, tall = page.inch(1.5), page.inch(.09)
    low, _, high, *name = words.split(maxsplit=3)
    face, base = page.type(.15), round(middle + tall / 2)
    page.draw.text((left, base), low, font=face, fill=MUTED, anchor="ls")
    left = round(left + face.getlength(low) + page.inch(.08))
    ramp = (255 * MEASURE(np.linspace(0, 1, wide))[None, :, :3]).astype(np.uint8)
    page.image.paste(Image.fromarray(np.repeat(ramp, tall, axis=0)), (left, base - tall))
    page.draw.text((left + wide + page.inch(.08), base), " ".join([high, *name]), font=face, fill=MUTED, anchor="ls")


def point_north(page, up):
    """A small arrow to the north, under the land, on a page whose top lies in the direction up."""
    long, face = page.inch(.3), page.type(.17)
    north = -up / np.hypot(*up)                             # in pixels, right and down
    middle = np.array([page.margin + long, page.bottom - long])
    tail, tip = middle - north * long / 2, middle + north * long / 2
    page.draw.line([*tail, *tip], fill=MUTED, width=page.inch(.012))
    side = np.array([-north[1], north[0]])
    for turn in (-1, 1):
        page.draw.line([*tip, *(tip + long / 4 * (.5 * turn * side - north))], fill=MUTED, width=page.inch(.012))
    page.draw.text(tuple(tip + north * page.inch(.13)), "N", font=face, fill=MUTED, anchor="mm")


def lay_inset(page, path):
    """The small map, in the right-hand corner under the land."""
    picture, _ = cut_out(Image.open(path))
    wide = page.inch(INSET_INCHES)
    picture = picture.resize((wide, round(wide * picture.height / picture.width)), Image.LANCZOS)
    corner = page.image.width - page.margin - wide, page.line - page.inch(.8) - picture.height
    page.image.paste(picture, corner, picture)


def render(path, strip, args):
    bed, water = fill_river(strip.dem, strip.layers["river"] > .5, strip.transform)
    dem, transform, wet = solid_block(bed, strip.transform, strip.layers, depth=DEPTH_M)
    dry = 1 - wet.pop("wall")
    lines = {name: wet.pop(name) for name in ("edge", "way", "measure") if name in wet}
    terrain = land(dem, transform, *({name: layer * dry for name, layer in part.items()} for part in (wet, lines)))
    render_overhead(terrain, path, args.width, exaggeration=EXAGGERATION, distance=DISTANCE, tilt=TILT,
                    samples=args.samples, water=water, **LIGHT)


def render_inset(path, ground, grid, way, around, args):
    """The land that the trail runs through, north up."""
    row, col, _ = grid.locate(*way.T)
    around = round(around / grid.cell)
    rows, cols = (slice(at.min() - around, at.max() + around) for at in (row, col))
    grid = grid.window(rows, cols)
    lines = trail_cover(grid, way, INSET_WAY_M, INSET_EDGE_M)
    wet = waters(grid, lines["edge"])
    bed, water = fill_river(ground[rows, cols], wet["river"] > .5, grid.tf)
    render_overhead(land(bed, grid.tf, wet, lines), path, INSET_PX, exaggeration=EXAGGERATION, samples=args.samples,
                    water=water, **LIGHT)


def waters(grid, trail):
    """How much of each cell is river or lake, as wide as surveyed, and how much is stream; none under the trail."""
    shapes, rivers, streams = [], [], []
    for row in overture(BOX, "base", "water", ["geometry", "subtype"], FOLDER / "water").to_pylist():
        shape = project_shapes(row["geometry"], UTM)
        if "Polygon" in shape.geom_type and row["subtype"] != "human_made":
            shapes.append(shape)
        elif "Line" in shape.geom_type and shape.length > SHORT_M:
            (rivers if row["subtype"] == "river" else streams).append(shape)
    banks = shapely.union_all(surveyed_banks())
    shapes = shapely.union_all(shapes)
    for river in rivers:                               # where Overture has a line alone, the banks are the USGS's
        for part in shapely.get_parts(river.difference(shapes)):
            shapes = shapes.union(banks.intersection(part.buffer(REACH_M, cap_style="flat")))
    creeks = [part for river in rivers for part in shapely.get_parts(river.difference(shapes)) if part.length > 0]
    creeks, streams = (grid.lines([shapely.get_coordinates(line) for line in lines], wide)
                       for lines, wide in ((creeks, RIVER_M), (streams, STREAM_M)))
    return {"river": np.maximum(grid.burn([shapes]), creeks) * (trail < .5), "streams": STREAM * streams}


def surveyed_banks():
    """The rivers of the USGS as areas between their banks."""
    path = FOLDER / "nhd_rivers.json"
    if not path.exists():
        path.write_text(json.dumps(query_arcgis_layer(NHD_AREAS, BOX, "FTYPE=460")))      # 460 is a river
    features = json.loads(path.read_text())["features"]
    return [shapely.make_valid(project_shapes(shapely.geometry.shape(f["geometry"]), UTM)) for f in features]


def read_measure(path):
    """A measure along the trail: its range and name, metres from the start, and values from 0, the lowest, to 1."""
    with open(path) as file:
        name = file.readline().strip().split(",")[1]
        along, values = np.loadtxt(file, delimiter=",").T
    low, high = values.min(), values.max()
    return Measure(f"{low:.0f} to {high:.0f} {name}", along, (values - low) / (high - low))


def beside(grid, way, walked, along, values):
    """On each cell near the trail, the measure of the nearest point of it."""
    x, y = grid.centers()
    line = shapely.LineString(way)
    near = grid.lines([way], 3 * EDGE_M) > 0
    layer = np.zeros(grid.shape, np.float32)
    layer[near] = np.interp(shapely.line_locate_point(line, shapely.points(x[near], y[near])), along, values)
    return layer


def trail_cover(grid, way, wide, edge):
    """How much of each cell the trail and its dark edge cover."""
    return {"edge": grid.lines([way], edge), "way": grid.lines([way], wide)}


def land(dem, transform, wet, lines):
    """The terrain, colored by height, with its water and the trail on it."""
    layers = wet | lines
    return terrain_from_grid(dem, transform, UTM, lambda z, *covers: painted(z, **dict(zip(layers, covers))), layers,
                             target_vertices=int(1.05 * dem.size))


def painted(z, river, streams, edge, way, measure=None, clear=None):
    """The colors of ground at heights z, how clear it is, and how much of each cell the water and trail cover."""
    bed = ndimage.minimum_filter(river, 5)             # its banks, and side channels, keep the color of the land
    rgb = paint(colors(LOOK, z, 0, 0, streams) / 255, WASHED * np.clip(2 * bed - 1, 0, 1), BED)
    rgb = paint(rgb, .85 * edge, EDGE)
    color = np.array(LOOK.way) / 255 if measure is None else MEASURE(measure)[..., :3]
    rgb = paint(rgb, way, color)
    if clear is not None:
        rgb = np.dstack([rgb, 1 - clear])
    return (255 * rgb).astype(np.uint8)


if __name__ == "__main__":
    main()

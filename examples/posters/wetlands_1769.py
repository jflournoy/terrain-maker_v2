#!/usr/bin/env python
"""
The Wetlands of 1769: the bays, tidal flats, marshes and dunes of San Diego when the Spanish arrived.

An approximation. The wetlands are those of the survey of 1851-52 (see coast_survey.py). Rivers inland
follow today's courses, and smaller streams are modeled from today's terrain.

    python examples/posters/wetlands_1769.py
    python examples/posters/wetlands_1769.py --width 1200 --cell 24 --samples 8
    python examples/posters/wetlands_1769.py --compose-only
"""

import numpy as np
import shapely
from matplotlib import colormaps
from PIL import Image
from scipy import ndimage

from coast_survey import RIVER_OPACITY, STREAMS, SURVEY_DIR, CoastSurvey, stream_cover
from poster_style import Page, poster_parser, rocks_of, save_print
from region import SAN_DIEGO, UTM, elevation, overture
from terrain_maker.terrain.color_mapping import paint
from terrain_maker.terrain.map_render import cut_out, render_perspective, terrain_from_grid
from terrain_maker.terrain.overture import project_shapes

VIEW = (32.535, -117.285, 32.850, -116.985)   # Tijuana Estuary to False Bay: south, west, north, east
EXAGGERATION = 3.0
RIVERS = ("San Diego River", "Sweetwater River", "Otay River", "Tijuana River", "Río Tijuana")
RIVER_M = 75.0                                # drawn width
CREDIT = ("An approximation. U.S. Coast Survey 1851\N{EN DASH}52 (SFEI, SCCWRP, CSUN), Overture Maps, "
          "Terrain Tiles.")
# Viridis from wettest to driest, over nearly black land
WATER, FLAT, MARSH, SAND = (colormaps["viridis"](v)[:3] for v in (.24, .50, .76, 1.0))
HABITAT_RGB = {"water": WATER, "flat": FLAT, "marsh": MARSH, "sand": SAND, "channel": WATER}
LAND_LOW, LAND_HIGH, LAND_TOP_M = np.array([.085, .085, .11]), np.array([.33, .33, .39]), 320.0
STREAM_RGB = (.52, .74, .88)
KEY = [(WATER, "Water"), (FLAT, "Tidal flat"), (MARSH, "Marsh"), (SAND, "Beach and dune")]


def main():
    args = poster_parser(__doc__, __file__, width=4500, cell=9.0, samples=48).parse_args()
    path = args.output_dir / "render.png"
    if not args.compose_only:
        render(path, args)
    save_print(compose(Image.open(path)), args.output_dir / "wetlands_1769.png")


def render(path, args):
    dem, grid = elevation(VIEW, args.cell, SURVEY_DIR / f"dem_{args.cell:g}m.tif")
    survey = CoastSurvey(grid, dem)
    for habitat, mask in survey.masks.items():
        print(f"{habitat}: {mask.sum() * args.cell ** 2 / 1e6:.1f} km2")
    ground = survey.shape_ground(dem)
    terrain = terrain_from_grid(ground, grid.tf, UTM, colors, water_layers(survey, ground),
                                target_vertices=int(1.05 * dem.size))
    rows, cols = grid.shape
    render_perspective(terrain, path, args.width, round(args.width * 1.1), look_at=grid.tf * (cols / 2, rows / 2),
                       pitch=56, distance=2.75 * rows * args.cell, focal_length=74, exaggeration=EXAGGERATION,
                       samples=args.samples, sun_elevation=34, sun_azimuth=305, sun_intensity=.12, sky_strength=.2,
                       boundary_extension=True)


def water_layers(survey, ground):
    """The habitats, and what runs over them and over the land, in the order colors takes them."""
    grid, wet = survey.grid, survey.wet
    layers = survey.layers()
    rivers = grid.lines(todays_rivers(survey), RIVER_M)
    # Channels that the survey drew on dry land take the color of streams
    inland = ~ndimage.binary_dilation(wet, iterations=round(100 / grid.cell))
    drawn = np.maximum(STREAMS[0][2] * layers["creeks"], RIVER_OPACITY * layers["channel"])
    layers["streams"] = np.maximum(stream_cover(ground, wet, rivers, grid), drawn * inland).astype(np.float32)
    layers["channel"] = layers["channel"] * ~inland
    layers["creeks"] = np.maximum(0.85 * layers["creeks"] * ~inland, rivers * wet)
    return layers


def todays_rivers(survey):
    """The rivers as UTM lines, with the San Diego River at its mouth of 1851."""
    lines = [survey.mouth]
    for row in overture(VIEW, "base", "water", ["geometry", "names"], SURVEY_DIR / "water").to_pylist():
        name, line = (row["names"] or {}).get("primary"), shapely.from_wkb(row["geometry"])
        if name in RIVERS and "Line" in line.geom_type:
            line = project_shapes(line, UTM)
            if name == "San Diego River":
                line = survey.turned_to_mouth(line)
            lines += [shapely.get_coordinates(part) for part in shapely.get_parts(line) if part.length > 0]
    if len(lines) == 1:
        raise RuntimeError(f"Overture has none of {RIVERS} here")
    return lines


def colors(z, water, flat, marsh, sand, channel, creeks, streams):
    height = np.clip(z / LAND_TOP_M, 0, 1) ** 0.6
    rgb = paint(np.broadcast_to(LAND_LOW, (*z.shape, 3)), height, LAND_HIGH)
    rgb = paint(rgb, streams, STREAM_RGB)
    for cover, habitat in ((water, "water"), (flat, "flat"), (marsh, "marsh"), (sand, "sand"), (channel, "channel")):
        rgb = paint(rgb, cover, HABITAT_RGB[habitat])
    return (255 * np.clip(paint(rgb, creeks, WATER), 0, 1)).astype(np.uint8)


def compose(picture):
    page = Page((20, 20), cut_out(picture)[0], "The Wetlands", SAN_DIEGO, 1769, "1769", below=Page.KEY_ROOM,
                rocks=rocks_of(VIEW))
    page.keys([(tuple(int(255 * v) for v in rgb), words) for rgb, words in KEY])
    return page.finish(CREDIT)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
San Diego's mountain roads, drawn the way the terrain shaped them.

Surveyed road lines look jittery at the scale of a map. Here each road is smoothed by an amount set by the
ground: long calm curves across open country, true bends, slightly exaggerated, where a canyon, hillside or
pass dictated the line, and nearly the surveyed line where a road winds up a grade. Roads are graded into
the terrain and colored on the mesh, so the light falls on them. See terrain_maker.terrain.road_styling.

    python examples/posters/mountain_roads.py
    python examples/posters/mountain_roads.py --width 1200 --samples 8 --target-vertices 1000000
    python examples/posters/mountain_roads.py --compose-only
"""

import numpy as np
import shapely
from PIL import Image, ImageDraw
from rasterio.warp import Resampling

from poster_style import font, poster_parser
from region import DATA, UTM, elevation, overture
from seafloor import seafloor_on
from terrain_maker.terrain.color_mapping import paint, shoreline_colormap
from terrain_maker.terrain.hydrology.conditioning import detect_ocean_mask
from terrain_maker.terrain.map_render import OverheadImage, cut_out, render_overhead, terrain_from_grid
from terrain_maker.terrain.overture import project_shapes
from terrain_maker.terrain.road_styling import (
    find_passes, grade_roads, resample_line, route_centerlines, stylize_network)

BBOX = (32.52, -117.30, 33.22, -115.96)  # south, west, north, east
CELL_M = 30.0
EDGE_M = 1300.0       # roads stop this far inside the map, so that their side profiles stay on it
FOLDER = DATA / "san_diego_roads"
EXAGGERATION = 4.05

# Half the gap between carriageways to close, by class. More would fuse the switchbacks of two-lane roads
MERGE_M = {"motorway": 70.0, "trunk": 70.0, "primary": 25.0, "secondary": 25.0}
SPACING_M = 25.0
STYLE = {"open_m": 5000.0, "round_m": 1000.0, "exaggerate": 0.25}
# (network, number), most important first: later roads are pinned to earlier ones where they meet
ROUTES = ([("US:I", number) for number in ("8", "5", "15", "805")]
          + [("US:CA", number) for number in ("78", "79", "94", "67", "52", "56", "125", "163", "54", "905",
                                              "75", "76", "188", "15")]
          + [("US:CA:CR", number) for number in ("S2", "S1", "S6", "S22", "S3")])

# Warm, bright magma on land against mako water, palest at the shore. The roads are a quiet gray
COLORS = dict(land_cmap="magma", land_part=(0.47, 1.0), land_max_m=1800.0, land_gamma=0.62,
              water_cmap="mako", water_part=(0.10, 0.95), water_max_depth_m=600.0, water_gamma=0.45)
INTERSTATE_RGB, ROAD_RGB, ROAD_OPACITY = (0.21, 0.21, 0.23), (0.28, 0.28, 0.30), 0.85
INTERSTATE_M, ROAD_M, PASS_M = 220.0, 145.0, 260.0      # drawn widths, the last of the dots on passes
CHALK, HALO = (255, 250, 240), (22, 18, 16)


def main():
    args = poster_parser(__doc__, __file__, width=3200, samples=48, target_vertices=6_000_000).parse_args()
    dem, grid, sea = ground_and_sea()
    roads = styled_roads(dem, grid)
    path = args.output_dir / "render.png"
    if not args.compose_only:
        render(path, dem, grid, sea, roads, args)
    picture, corner = cut_out(Image.open(path))
    label_passes(picture, roads, OverheadImage.load(path.with_suffix(".overhead.npz")), corner)
    picture.save(args.output_dir / "mountain_roads.png")
    print(f"Map: {args.output_dir / 'mountain_roads.png'}")


def ground_and_sea():
    """Heights with the true seafloor, their Grid, and a mask of the sea."""
    dem, grid = elevation(BBOX, CELL_M, FOLDER / f"dem_z12_{CELL_M:.0f}m.tif", zoom=12)
    # The desert floor dips below sea level too, so only the west edge counts as open sea
    sea = detect_ocean_mask(dem, 1.0, borders=("left",), min_island_cells=int(2e6 / CELL_M ** 2))
    floor = seafloor_on(grid, Resampling.average)
    if np.isnan(floor[sea]).any():
        raise RuntimeError("The seafloor grid does not cover the map's ocean")
    return np.where(sea, np.minimum(floor, -1.0), dem).astype(np.float32), grid, sea


def styled_roads(dem, grid):
    """Every route as centerlines, styled as one network, with the passes on them."""
    (rows, cols), tf = grid.shape, grid.tf
    frame = shapely.box(*(tf * (0, rows)), *(tf * (cols, 0))).buffer(-EDGE_M, join_style="mitre")
    keys, lines = [], []
    for key, pieces in numbered_routes().items():
        parts, merge = [], []
        for kind, line in pieces:
            clipped = [part for part in shapely.get_parts(shapely.intersection(line, frame)) if part.length > 0]
            parts += [shapely.get_coordinates(part) for part in clipped]
            merge += [MERGE_M[kind]] * len(clipped)
        for line in route_centerlines(parts, merge_m=merge, cell_m=10.0, min_length_m=3000) if parts else []:
            shape = shapely.LineString(line)
            if shape.distance(frame.exterior) < 200 and shape.length < 10_000:
                continue      # a stub that only clips the frame
            keys.append(key)
            lines.append(resample_line(line, SPACING_M))
    roads = stylize_network(lines, dem, grid.tf, **STYLE)
    for key, road in zip(keys, roads):
        road["key"], road["passes"] = key, find_passes(road["surveyed"], dem, grid.tf)
    return roads


def numbered_routes():
    """{(network, number): [(class, UTM line), ...]} in the order of ROUTES."""
    table = overture(BBOX, "transportation", "segment", ["geometry", "class", "subclass", "routes"], FOLDER / "segments")
    routes = {key: [] for key in ROUTES}
    for road in table.to_pylist():
        if road["class"] in MERGE_M and road["subclass"] != "link":
            for key in {(route["network"], route["ref"]) for route in road["routes"] or []} & set(ROUTES):
                routes[key].append((road["class"], project_shapes(road["geometry"], UTM)))
    missing = [key for key, pieces in routes.items() if not pieces]
    if missing:
        raise RuntimeError(f"Overture has no roads here for {missing}")
    return routes


def render(path, dem, grid, sea, roads, args):
    ground = grade_roads(dem, grid.tf, [road["styled"] for road in roads], width_m=ROAD_M, shoulder_m=110.0, max_cut_m=35.0)

    def cover(chosen, width):
        # Thinner on winding climbs, so that close switchbacks stay apart
        return grid.lines([road["styled"] for road in chosen], [width * (1 - 0.3 * road["winding"]) for road in chosen])

    interstates = [road for road in roads if road["key"][0] == "US:I"]
    others = [road for road in roads if road["key"][0] != "US:I"]
    layers = {"minor": cover(others, ROAD_M), "major": cover(interstates, INTERSTATE_M), "sea": sea.astype(np.float32),
              "dots": grid.lines([road["styled"][[i, i]] for road, i, _ in marked_passes(roads)], PASS_M)}
    terrain = terrain_from_grid(ground, grid.tf, UTM, colors, layers, target_vertices=args.target_vertices)
    render_overhead(terrain, path, args.width, exaggeration=EXAGGERATION, samples=args.samples, sun_elevation=42,
                    sun_azimuth=315, sun_intensity=.09, sky_strength=.15)


def colors(z, minor, major, sea, dots):
    rgb = shoreline_colormap(z, sea, **COLORS) / 255.0
    rgb = paint(paint(rgb, minor, ROAD_RGB, ROAD_OPACITY), major, INTERSTATE_RGB, ROAD_OPACITY)
    rgb = paint(rgb, dots, np.array(CHALK) / 255)
    return (rgb * 255).astype(np.uint8)


def marked_passes(roads):
    """(road, index of its point, height in metres) of each pass, without those close to one already marked."""
    marked = []
    for road in roads:
        for top in road["passes"]:
            at = road["styled"][top["index"]]
            if all(np.hypot(*(at - other["styled"][i])) >= 3000 for other, i, _ in marked):
                marked.append((road, top["index"], top["elevation_m"]))
    return marked


def label_passes(picture, roads, ground, corner):
    """The height of each marked pass, beside its road."""
    veil = Image.new("RGBA", picture.size)
    pen, scale = ImageDraw.Draw(veil), ground.px_per_unit
    face = font(max(13, 640 * scale), 500)
    for road, i, height in marked_passes(roads):
        line = ground.xy(*road["styled"].T) - corner
        along = line[min(i + 16, len(line) - 1)] - line[max(i - 16, 0)]
        across = np.array([-along[1], along[0]]) / np.hypot(*along)
        across = across if across[0] > 0 else -across
        pen.text(tuple(line[i] + across * 420 * scale), f"{height:,.0f} m", font=face, fill=(*CHALK, 215),
                 anchor="lm", stroke_width=2, stroke_fill=(*HALO, 120))
    picture.alpha_composite(veil)


if __name__ == "__main__":
    main()

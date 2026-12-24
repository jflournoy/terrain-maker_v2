#!/usr/bin/env python
"""
Write the data behind the 3D web viewer in examples/web/drowned_coast.

- heightmap.png, heightmap_color.png, heightmap.json: the land and true seafloor, and their colors.
- flow.png: where rain runs, over the land and over the shelf when the sea is lower.
- barrier.png: how much higher than a cell the sea must stand to get in.
- storm.png: the 100-year flow of the streams.
- meta.json: places, sea level, carbon dioxide and projections, and what each rise of the sea reaches.

    python examples/posters/web_viewer.py
    python examples/posters/web_viewer.py --pixels 1000000 --output-dir /tmp/viewer
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import shapely
from PIL import Image
from rasterio import Affine
from scipy import ndimage

import climate
from drowned_coast import PLACES, ground_rgb
from region import DATA, MAIN_ROADS, ROOT, UTM, Grid, north_of_border, on_structure, overture
from runoff import Runoff, storm_flow
from seafloor import BBOX, seafloor
from terrain_maker.terrain.hydrology.drainage_tree import drainage_tree, flood_level
from terrain_maker.terrain.map_render import MapImage, terrain_from_grid
from terrain_maker.terrain.overture import project_shapes
from terrain_maker.terrain.visualization.flow_lines import flow_lines, nearest_line
from terrain_maker.terrain.web_export import decode_terrarium, write_flood_barriers, write_flow_directions, write_streams

RISES_M = np.round(np.arange(0, 6.01, 0.1), 1)
STORM_YEARS, STORM_MIN_KM2 = 100, 0.7


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "examples" / "web" / "drowned_coast")
    parser.add_argument("--pixels", type=int, default=6_000_000, help="size of the images")
    args = parser.parse_args()
    folder = args.output_dir

    floor, tf, crs = seafloor()
    terrain = terrain_from_grid(floor, tf, crs, ground_rgb, {"floor": floor}, target_vertices=args.pixels)
    heightmap = terrain.export_heightmap(folder, height_layer="dem", metres_per_unit=1 / terrain.elevation_scale)
    grid = Grid(Affine(*heightmap["transform"]), (heightmap["height"], heightmap["width"]))
    # Read back from the image, so that everything agrees with what the viewer sees
    z = decode_terrarium(np.asarray(Image.open(folder / "heightmap.png").convert("RGB")))
    write_water(folder, z)
    write_storm(folder, grid)
    meta = {"heightmap": heightmap, "metres_per_pixel": grid.cell, "lgm_sea_level_m": climate.ICE_AGE_SEA_M,
            **climate_meta(), "exposure": exposure(folder, z, grid), "flow_image": "flow.png",
            "barrier_image": "barrier.png", "places": [place_meta(grid, *place) for place in PLACES]}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"Viewer data: {folder}, {heightmap['width']}x{heightmap['height']} at {grid.cell:.1f} m")


def climate_meta():
    return {"sea_level_curve": [{"ka": ka, "m": m} for ka, m in sorted(climate.SEA_LEVEL_CURVE)],
            "co2_curve": [{"ka": ka, "ppm": ppm} for ka, ppm in sorted(climate.CO2_CURVE)],
            "co2_now": climate.CO2_NOW, "mean_sea_elevation_m": climate.MEAN_SEA_NAVD88_M,
            "future_years": climate.FUTURE_YEARS, "san_diego_future": climate.SAN_DIEGO_FUTURE,
            "high_tide_m": round(climate.HIGH_TIDE_M, 3), "pliocene": climate.PLIOCENE,
            "warming": climate.WARMING, "tipping": climate.TIPPING}


def place_meta(grid, text, lat, lon, kind, stand):
    """A label, with its places as fractions of the image."""
    def fraction(lat, lon):
        row, col = grid.at(lat, lon)
        if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]):
            raise ValueError(f"{text} ({lat}, {lon}) is outside the heightmap")
        return col / grid.shape[1], row / grid.shape[0]

    u, v = fraction(lat, lon)
    place = {"text": text, "kind": kind, "u": u, "v": v}
    if stand:
        place["label_u"], place["label_v"] = fraction(*stand)
    return place


def write_water(folder, z):
    """flow.png and barrier.png. Both reach down to the ice-age shore, where rain leaves, as it does at the edges."""
    deep = z <= climate.ICE_AGE_SEA_M - 1
    edge = np.ones(z.shape, bool)
    edge[1:-1, 1:-1] = False
    outlets = (deep & ndimage.binary_dilation(~deep, np.ones((3, 3)))) | (edge & ~deep)
    write_flow_directions(drainage_tree(z, outlets, ~deep | outlets), folder / "flow.png")
    write_flood_barriers(z, flood_level(z, drainage_tree(z, deep)), folder / "barrier.png")


def write_storm(folder, grid):
    """storm.png: each stream's 100-year flow, 5 to 3,000 m3/s on a log scale, as wide as such a channel."""
    runoff = Runoff()
    lines = flow_lines(runoff.tree, runoff.km2, STORM_MIN_KM2, runoff.dem)
    flow = storm_flow(runoff.tree, runoff.water, runoff.grid, STORM_YEARS, runoff.to_desert()).ravel()[lines.cell]
    size = np.array(grid.shape[::-1])
    ground = MapImage.from_grid(grid.tf, grid.shape, UTM, size[0])
    segments = ground.cells(lines.segments[..., 0], lines.segments[..., 1], runoff.grid.tf)
    near = ((segments > -50) & (segments < size + 50)).all(axis=(1, 2))
    segments, flow = segments[near], flow[near]
    half_width = 8.0 * np.sqrt(flow) * ground.px_per_unit      # natural channels widen as the root of their flow
    distance, nearest = nearest_line(segments, half_width, tuple(size))
    strength = np.clip(np.log(np.maximum(flow, 1) / 5) / np.log(3000 / 5), 0, 1)
    write_streams(distance, strength[nearest], folder / "storm.png")


def exposure(folder, z, grid):
    """Buildings, km of main road and km2 of land that the average high tide reaches, for each rise of the sea.

    US side only, without bridges and tunnels. The entry at 0 is what this grid already puts under
    today's high tide, so report differences from it.
    """
    barrier = np.asarray(Image.open(folder / "barrier.png").convert("RGB")).astype(float)
    barrier_m = (barrier[..., 0] * 256 + barrier[..., 1]) / 100
    rise = z + barrier_m - climate.MEAN_SEA_NAVD88_M - climate.HIGH_TIDE_M      # the rise that reaches each cell

    def rise_at(x, y):
        row, col, here = grid.locate(x, y)
        here &= north_of_border(x, y)
        return rise[row[here], col[here]], here

    buildings, _ = rise_at(*building_centers())
    points, km = road_points()
    roads, here = rise_at(*points.T)
    land = rise[north_of_border(*grid.centers())]
    cell_km2 = abs(grid.tf.a * grid.tf.e) / 1e6      # the viewer's cells are not quite square
    return {"rise_m": RISES_M.tolist(),
            "buildings": reached(buildings).astype(int).tolist(),
            "road_km": np.round(reached(roads, km[here]), 1).tolist(),
            "km2": np.round(reached(land) * cell_km2, 2).tolist()}


def reached(rise, amount=None):
    """How much, or how many if no amounts are given, is under water at each of RISES_M."""
    order = np.argsort(rise)
    so_far = np.r_[0, np.cumsum(np.ones(len(rise)) if amount is None else amount[order])]
    return so_far[np.searchsorted(rise[order], RISES_M, side="right")]


def building_centers():
    box = overture(BBOX, "buildings", "building", ["id"], DATA / "san_diego_drowned_coast" / "buildings")["bbox"]
    west, east, south, north = (pc.struct_field(box, side).to_numpy() for side in ("xmin", "xmax", "ymin", "ymax"))
    centers = shapely.points((west + east) / 2, (south + north) / 2)
    return shapely.get_coordinates(project_shapes(centers, UTM)).T


def road_points(step_m=20):
    """Points along the main roads, and the km each stands for."""
    table = overture(BBOX, "transportation", "segment", ["geometry", "class", "road_flags"],
                     DATA / "san_diego_drowned_coast" / "segments")
    points, km = [], []
    for road in table.filter(pc.is_in(table["class"], pa.array(MAIN_ROADS))).to_pylist():
        line = project_shapes(road["geometry"], UTM)
        count = max(2, int(line.length / step_m))
        along = (np.arange(count) + 0.5) / count
        along = along[~on_structure(road["road_flags"], along)]
        points.append(shapely.get_coordinates(shapely.line_interpolate_point(line, along, normalized=True)))
        km.append(np.full(len(along), line.length / count / 1000))
    return np.vstack(points), np.concatenate(km)


if __name__ == "__main__":
    main()

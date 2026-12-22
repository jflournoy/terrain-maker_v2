#!/usr/bin/env python
"""
Dry Rivers: San Diego's stream channels in a hundred-year storm, seen from over the ocean.

Most channels here are dry nearly all year, so few people know where they run. This fills each
one with its estimated 1-in-100-year peak flow.

Flow comes from the USGS regional equations for California, given each stream's drainage area
and its basin's mean yearly rainfall: the South Coast equation where water runs to the
Pacific, the Desert one where it runs to the Salton Sea. They describe natural streams, with
no dams, storm drains or paving. This is not a flood hazard map.

Requires bpy. Usage:
    python examples/san_diego_dry_rivers.py
    python examples/san_diego_dry_rivers.py --compose-only
    python examples/san_diego_dry_rivers.py --storm-dir examples/web/drowned_coast
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio import Affine
from rasterio.warp import Resampling, reproject
from scipy.ndimage import gaussian_filter

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root / "examples"))

import san_diego_mountain_roads as roads_map  # noqa: E402
import san_diego_runoff as runoff  # noqa: E402
from san_diego_drowned_coast import UTM_CRS, _font  # noqa: E402
from terrain_maker.terrain.elevation_tiles import bbox_grid  # noqa: E402
from terrain_maker.terrain.hydrology.accumulation import accumulate  # noqa: E402
from terrain_maker.terrain.hydrology.drainage_tree import downstream_path  # noqa: E402
from terrain_maker.terrain.hydrology.peak_flow import (  # noqa: E402
    CALIFORNIA_DESERT, CALIFORNIA_SOUTH_COAST, peak_flow)
from terrain_maker.terrain.map_render import MapImage, ViewImage, render_perspective, terrain_from_grid  # noqa: E402
from terrain_maker.terrain.precipitation_downloader import annual_precip_on_grid  # noqa: E402
from terrain_maker.terrain.visualization.flow_lines import (  # noqa: E402
    flow_lines, nearest_line)
from terrain_maker.terrain.web_export import write_streams  # noqa: E402

CELL_M = runoff.CELL_M
VIEW_BBOX = (32.25, -117.70, 33.65, -115.70)
VIEW_CELL_M = 45.0
YEARS = 100
MIN_KM2 = 0.7

LAND = LinearSegmentedColormap.from_list("land", ["#8a5a3a", "#b57d4e", "#d9a872", "#f6e6c6"])
SEA_RGB = (0.010, 0.032, 0.075)
WATER = LinearSegmentedColormap.from_list("water", ["#1487d4", "#2fc0f2", "#a5f3ff"])
PAPER, MUTED, BLUE = (243, 236, 221), (150, 162, 176), (125, 222, 250)
# Where each river meets the sea or a bay, and how many rows down its name sits
MOUTHS = [("San Dieguito River", 32.975, -117.270, 0), ("San Diego River", 32.757, -117.247, 1), ("Sweetwater", 32.645, -117.110, 0),
          ("Otay River", 32.612, -117.112, 1), ("Tijuana River", 32.555, -117.125, 0)]
PLACES = [("La Jolla", 32.847, -117.273), ("San Diego", 32.716, -117.161),
          ("El Cajon", 32.795, -116.963), ("Escondido", 33.119, -117.086), ("Ramona", 33.042, -116.868),
          ("Tijuana", 32.525, -117.020), ("Cuyamaca Peak", 32.947, -116.606), ("Alpine", 32.835, -116.766)]


def storm_flow():
    """The terrain, its streams, and each stream's 1-in-YEARS peak flow in m3/s."""
    dem, tf = runoff.load_dem()
    pacific, salton = runoff.water_bodies(dem)
    tree = runoff.river_tree(dem, pacific, salton)
    cell_km2 = ~(pacific | salton) * (CELL_M ** 2 / 1e6)
    down = tree.flow_direction()
    area = accumulate(down, cell_km2)
    rain = annual_precip_on_grid(tf, dem.shape, UTM_CRS, runoff.DATA_DIR / "rain")
    basin_rain = accumulate(down, rain * cell_km2) / np.maximum(area, 1e-9)
    desert = runoff.drains_to_desert(dem, tf, tree, pacific, salton)
    flow = np.where(desert, peak_flow(area, YEARS, CALIFORNIA_DESERT),
                    peak_flow(area, YEARS, CALIFORNIA_SOUTH_COAST, basin_rain))
    lines = flow_lines(tree, area, MIN_KM2, dem)
    return dem, tf, pacific | salton, flow, lines


def width_m(flow):
    """Drawn width on the ground. Natural channels widen about as the square root of flow."""
    return 16.0 * np.sqrt(flow)


def strength(flow):
    """Flow on a 0-1 log scale, 5 to 3,000 m3/s."""
    return np.clip(np.log10(np.maximum(flow, 1) / 5) / np.log10(3000 / 5), 0, 1)


def export_storm(web_dir):
    """Write storm.png for the viewer in examples/web/drowned_coast, on its heightmap's grid."""
    meta = json.loads((web_dir / "heightmap.json").read_text())
    _, tf, _, flow, lines = storm_flow()
    size = (meta["width"], meta["height"])
    ground = MapImage.from_grid(Affine(*meta["transform"]), size[::-1], meta["crs"], size[0])
    seg = ground.cells(lines.segments[..., 0], lines.segments[..., 1], tf)
    q = flow.ravel()[lines.cell]
    near = ((seg > -50) & (seg < np.array(size) + 50)).all(axis=(1, 2))
    distance, k = nearest_line(seg[near], width_m(q[near]) / 2 * ground.px_per_unit, size)
    write_streams(distance, strength(q[near])[k], web_dir / "storm.png")


def storm_terrain(dem, tf, sea, flow, lines, target_vertices):
    """The view's terrain, with floodwater painted into its surface."""
    vtf, shape = bbox_grid(VIEW_BBOX, UTM_CRS, VIEW_CELL_M)

    def onto_view(grid):
        out = np.empty(shape, np.float32)
        reproject(grid.astype(np.float32), out, src_transform=tf, src_crs=UTM_CRS, dst_transform=vtf,
                  dst_crs=UTM_CRS, resampling=Resampling.bilinear)
        return out

    cover = onto_view(sea)
    ground = np.where(cover > 0.5, 0, onto_view(np.where(sea, 0, dem)))
    # Ships or tall buildings at the North Island naval base stand up as spikes
    (w, n), (e, s) = (~vtf * Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True).transform(*corner)
                      for corner in ((-117.225, 32.722), (-117.165, 32.685)))
    base = ground[int(n):int(s), int(w):int(e)]
    np.minimum(base, 8, out=base)
    place = MapImage.from_grid(vtf, shape, UTM_CRS, shape[1])
    seg = place.cells(lines.segments[..., 0], lines.segments[..., 1], tf)
    q = flow.ravel()[lines.cell]
    near = ((seg > -50) & (seg < np.array(place.size) + 50)).all(axis=(1, 2))
    half = np.maximum(width_m(q[near]) / 2 / VIEW_CELL_M, 0.6)
    distance, k = nearest_line(seg[near], half, place.size)
    wet = np.clip(half[k] - distance + 0.5, 0, 1) * (1 - cover)
    layers = {"sea": cover, "wet": wet.astype(np.float32), "size": strength(q[near])[k].astype(np.float32)}
    return terrain_from_grid(ground, vtf, UTM_CRS, storm_colors, layers, target_vertices=target_vertices,
                             elevation_scale=roads_map.ELEV_SCALE)


def storm_colors(dem_scaled, sea, wet, size):
    """Parched land by height, floodwater by flow, and a dark sea."""
    land = LAND(np.clip(dem_scaled / roads_map.ELEV_SCALE / 1900.0, 0, 1) ** 0.8)[..., :3]
    sea, wet = (np.clip(v, 0, 1)[..., None] for v in (sea, wet))
    rgb = land * (1 - wet) + WATER(np.clip(size, 0, 1))[..., :3] * wet
    rgb = rgb * (1 - sea) + np.array(SEA_RGB) * sea
    return (rgb * 255).astype(np.uint8)


def glow(image, radius):
    """Let the bright blue water spill light on what is around it."""
    rgb = np.asarray(image).astype(np.float32) / 255
    water = np.clip((rgb[..., 2] - rgb[..., 0]) * 3 - 0.35, 0, 1)[..., None] * rgb
    halo = sum(gaussian_filter(water, (r, r, 0)) for r in (radius, 3 * radius))
    return Image.fromarray((255 * (1 - (1 - rgb) * (1 - np.clip(0.55 * halo, 0, 1)))).astype(np.uint8))


def letter(image, view, dem, tf, flow):
    """Extend the sea downward and set the title, river mouths and places on it."""
    w, h = image.size
    u = w / 1500   # sizes below are for a 1,500-pixel-wide poster
    extra = round(110 * u)
    poster = Image.new("RGB", (w, h + extra))
    edge = image.crop((0, h - round(20 * u), w, h)).resize((6, 1), Image.BOX)
    poster.paste(edge.resize((w, extra), Image.BICUBIC), (0, h))
    poster.paste(image, (0, 0))
    d = ImageDraw.Draw(poster)
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)

    def font(name, size):
        return _font(name, round(size * u))

    def cell(lat, lon):
        col, row = ~tf * to_utm.transform(lon, lat)
        return int(row), int(col)

    for name, lat, lon in PLACES:
        x, y = view.lonlat(lon, lat, max(dem[cell(lat, lon)], 0) * roads_map.ELEV_SCALE)
        r = 2.6 * u
        d.ellipse([x - r, y - r, x + r, y + r], fill=PAPER, outline=(40, 24, 16), width=max(1, round(u)))
        d.text((x + 7 * u, y), name, font=font("Inter-SemiBold.otf", 13), fill=PAPER, anchor="lm",
               stroke_width=round(2.2 * u), stroke_fill=(52, 32, 22))

    reach = round(3000 / CELL_M)
    for name, lat, lon, row in MOUTHS:
        r, c = cell(lat, lon)
        q = flow[r - reach:r + reach + 1, c - reach:c + reach + 1].max()
        x, y = view.lonlat(lon, lat, 0)
        y1 = 868 * u + row * 44 * u
        x = np.clip(x, 62 * u, w - 62 * u)
        d.line([x, y + 8 * u, x, y1 - 6 * u], fill=(70, 120, 145), width=max(1, round(0.9 * u)))
        d.text((x, y1), name, font=font("Inter-MediumItalic.otf", 15), fill=BLUE, anchor="mt")
        amount = float(f"{q:.2g}")
        d.text((x, y1 + 19 * u), f"{amount:,.0f} m³/s", font=font("Inter-Regular.otf", 12), fill=MUTED, anchor="mt")
        print(f"  {name}: {q:,.0f} m3/s")

    left, base = 48 * u, h + extra
    d.text((left, base - 82 * u), "DRY RIVERS", font=font("InterDisplay-Bold.otf", 66), fill=PAPER, anchor="ls")
    d.text((left, base - 48 * u), "Most days you would never know they were there. This is the hundred-year storm.",
           font=font("Inter-Light.otf", 19), fill=PAPER, anchor="ls")
    credit = ("Estimated peak flow with a 1-in-100 chance in any year, as if every river flooded at once.",
              "USGS regional equations (SIR 2012-5113) from drainage area and rainfall (PRISM, WorldClim).",
              "Natural rivers, without dams or drains; roughest for the desert and the Tijuana River.",
              "River widths and heights exaggerated. Not a flood hazard map.",
              "Elevation: AWS Terrain Tiles (USGS 3DEP). Made with terrain-maker.")
    for k, line in enumerate(credit):
        d.text((w - left, base - (48 + 14.5 * (len(credit) - 1 - k)) * u), line,
               font=font("Inter-Regular.otf", 10), fill=MUTED, anchor="rs")
    return poster


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--output-dir", type=Path, default=project_root / "output" / "san_diego_dry_rivers")
    p.add_argument("--compose-only", action="store_true", help="Redraw the lettering on the last render")
    p.add_argument("--storm-dir", type=Path, help="Only write storm.png for the web viewer whose "
                   "heightmap is in this folder")
    p.add_argument("--width", type=int, default=5400)
    p.add_argument("--height", type=int, default=3600)
    p.add_argument("--target-vertices", type=float, default=9e6)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--exaggeration", type=float, default=4.0, help="Heights relative to distances")
    p.add_argument("--look-at", type=float, nargs=2, default=(32.86, -116.93), metavar=("LAT", "LON"))
    p.add_argument("--heading", type=float, default=68.0)
    p.add_argument("--pitch", type=float, default=41.0)
    p.add_argument("--distance-km", type=float, default=150.0)
    p.add_argument("--focal-length", type=float, default=50.0)
    p.add_argument("--sun-elevation", type=float, default=27.0)
    p.add_argument("--sun-azimuth", type=float, default=335.0)
    p.add_argument("--sun-intensity", type=float, default=0.15)
    p.add_argument("--sky-strength", type=float, default=0.2)
    args = p.parse_args()
    if args.storm_dir is not None:
        export_storm(args.storm_dir)
        return 0
    args.target_vertices = int(args.target_vertices)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    render = args.output_dir / "dry_rivers_render.png"
    dem, tf, sea, flow, lines = storm_flow()
    if args.compose_only:
        view = ViewImage.load(render.with_suffix(".view.json"))
    else:
        terrain = storm_terrain(dem, tf, sea, flow, lines, args.target_vertices)
        x, y = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True).transform(*args.look_at[::-1])
        cell_m = terrain.data_layers["dem"]["transformed_transform"].a
        args.height_scale = args.exaggeration / (abs(cell_m) * 100 * roads_map.ELEV_SCALE)
        view = render_perspective(terrain, render, args.width, args.height, look_at=(x, y), heading=args.heading,
                           pitch=args.pitch, distance=args.distance_km * 1000,
                           focal_length=args.focal_length, scale_factor=100, **roads_map.light(args))
    poster = letter(glow(Image.open(render).convert("RGB"), view.size[0] / 900), view, dem, tf, flow)
    out = args.output_dir / "san_diego_dry_rivers.png"
    poster.save(out)
    print(f"Map: {out} {poster.size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

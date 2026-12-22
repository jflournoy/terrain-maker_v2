#!/usr/bin/env python
"""
Dry Rivers: San Diego's stream channels on an ordinary day, and in a hundred-year storm.

Most channels here are dry nearly all year, so few people know where they run. The lower map
fills each one with its estimated 1-in-100-year peak flow and marks where numbered roads
cross the big ones.

Flow comes from the USGS regional equations for California, given each stream's drainage area
and its basin's mean yearly rainfall: the South Coast equation where water runs to the
Pacific, the Desert one where it runs to the Salton Sea. They describe natural streams, with
no dams, storm drains or paving. This is not a flood hazard map.

Requires bpy unless --no-render. Usage:
    python examples/san_diego_dry_rivers.py
    python examples/san_diego_dry_rivers.py --no-render
    python examples/san_diego_dry_rivers.py --storm-dir examples/web/drowned_coast
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LightSource, LinearSegmentedColormap
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio import Affine

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root / "examples"))

import san_diego_mountain_roads as roads_map  # noqa: E402
import san_diego_runoff as runoff  # noqa: E402
from san_diego_drowned_coast import UTM_CRS, _font  # noqa: E402
from terrain_maker.terrain.elevation_tiles import bbox_grid  # noqa: E402
from terrain_maker.terrain.hydrology.drainage_tree import downstream_path, upstream_total  # noqa: E402
from terrain_maker.terrain.hydrology.peak_flow import (  # noqa: E402
    CALIFORNIA_DESERT, CALIFORNIA_SOUTH_COAST, peak_flow)
from terrain_maker.terrain.map_render import MapImage, render_map  # noqa: E402
from terrain_maker.terrain.precipitation_downloader import annual_precip_on_grid  # noqa: E402
from terrain_maker.terrain.visualization.flow_lines import (  # noqa: E402
    draw_segments, flow_lines, line_crossings, nearest_line)
from terrain_maker.terrain.web_export import write_streams  # noqa: E402

CELL_M = runoff.CELL_M
VIEW_BBOX = (32.50, -117.33, 33.225, -116.02)
YEARS = 100
MIN_KM2 = 0.7
BIG_M3S = 100.0   # crossings get a mark from this flow up

DRY = LinearSegmentedColormap.from_list("dry", ["#3b2a20", "#a88560", "#ecdcc0", "#fbf5e8"])
STORM = LinearSegmentedColormap.from_list("storm", ["#070b12", "#18222f", "#34445a", "#5d7189"])
WATER = LinearSegmentedColormap.from_list("water", ["#3f8fc4", "#7cc7e8", "#e6fbff"])
PAPER, INK, MUTED = "#f3ecdd", "#121212", "#9aa6b2"
WARN = (255, 176, 64)
RIVERS = [("San Dieguito River", 33.098, -117.115), ("San Diego River", 32.838, -116.875),
          ("Sweetwater River", 32.752, -116.775), ("Tijuana River", 32.528, -117.045),
          ("Cottonwood Creek", 32.66, -116.58), ("San Felipe Creek", 33.178, -116.25),
          ("Carrizo Creek", 32.905, -116.16)]
TOWNS = [("San Diego", 32.716, -117.161), ("La Jolla", 32.847, -117.273), ("El Cajon", 32.795, -116.963),
         ("Escondido", 33.119, -117.086), ("Ramona", 33.042, -116.868), ("Julian", 33.079, -116.602),
         ("Alpine", 32.835, -116.766), ("Campo", 32.606, -116.469)]


def storm_flow():
    """The terrain, its streams, and each stream's 1-in-YEARS peak flow in m3/s."""
    dem, tf = runoff.load_dem()
    pacific, salton = runoff.water_bodies(dem)
    tree = runoff.river_tree(dem, pacific, salton)
    cell_km2 = ~(pacific | salton) * (CELL_M ** 2 / 1e6)
    area = upstream_total(tree, cell_km2)
    rain = annual_precip_on_grid(tf, dem.shape, UTM_CRS, runoff.DATA_DIR / "rain")
    basin_rain = upstream_total(tree, rain * cell_km2) / np.maximum(area, 1e-9)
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


def crossings(lines, flow, tf):
    """(segment index, flow) of each place a numbered road crosses a big stream."""
    dem, road_tf, _ = roads_map.load_dem()
    found = []
    for road in roads_map.style_roads(dem, road_tf):
        path = np.column_stack(~tf * tuple(road["surveyed"].T))
        found.extend(line_crossings(lines, path, flow, 1500 / CELL_M))
    found = np.unique(found)
    size = flow.ravel()[lines.cell[found]]
    # One mark where several roads cross side by side
    at, kept = lines.segments[found].mean(axis=1), []
    for k in np.argsort(-size):
        if size[k] >= BIG_M3S and all(np.hypot(*(at[k] - at[m])) * CELL_M > 1000 for m in kept):
            kept.append(k)
    return found[kept], size[kept]


def grade(relief, sea_mask, cmap, sea_rgb):
    """Recolor a gray relief by its brightness."""
    lum = np.asarray(relief.convert("L")) / 255.0
    lo, hi = np.percentile(lum[~sea_mask], [1, 99.5])
    rgb = cmap(np.clip((lum - lo) / (hi - lo), 0, 1))[..., :3]
    rgb[sea_mask] = np.array(sea_rgb) / 255
    return Image.fromarray((rgb * 255).astype(np.uint8))


def place(d, ground, origin, names, font, fill, stroke, dot):
    for text, lat, lon in names:
        x, y = ground.lonlat(lon, lat) + origin
        if dot:
            d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=fill, outline=stroke, width=2)
            x += 18
        d.text((x, y), text, font=font, fill=fill, anchor="lm" if dot else "mm", stroke_width=5, stroke_fill=stroke)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--output-dir", type=Path, default=project_root / "output" / "san_diego_dry_rivers")
    p.add_argument("--no-render", action="store_true", help="Draw on a 2D hillshade, without Blender")
    p.add_argument("--compose-only", action="store_true", help="Redraw on the last render")
    p.add_argument("--storm-dir", type=Path, help="Only write storm.png for the web viewer whose "
                   "heightmap is in this folder")
    p.add_argument("--width", type=int, default=3200)
    p.add_argument("--target-vertices", type=int, default=4_000_000)
    p.add_argument("--height-scale", type=float, default=11.0)
    p.add_argument("--samples", type=int, default=40)
    p.add_argument("--sun-elevation", type=float, default=34.0)
    p.add_argument("--sun-azimuth", type=float, default=315.0)
    p.add_argument("--sun-intensity", type=float, default=0.18)
    p.add_argument("--sky-strength", type=float, default=0.22)
    args = p.parse_args()
    if args.storm_dir is not None:
        export_storm(args.storm_dir)
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dem, tf, sea, flow, lines = storm_flow()
    vtf, shape = bbox_grid(VIEW_BBOX, UTM_CRS, CELL_M)
    c, r = (round(v) for v in ~tf * (vtf.c, vtf.f))
    window = (slice(r, r + shape[0]), slice(c, c + shape[1]))
    vtf = tf * Affine.translation(c, r)
    view, view_sea = dem[window], sea[window]
    render = args.output_dir / "dry_rivers_render.png"
    if args.no_render:
        ground = MapImage.from_grid(vtf, view.shape, UTM_CRS, args.width)
        hill = LightSource(315, 34).hillshade(np.where(view_sea, 0, view), vert_exag=3, dx=CELL_M, dy=CELL_M)
        relief = Image.fromarray((hill * 255).astype(np.uint8)).resize(ground.size, Image.LANCZOS)
    else:
        if args.compose_only:
            ground = MapImage.load(render.with_suffix(".map.json"))
        else:
            surface = np.where(view_sea & (view > -50), 0, view)
            terrain = roads_map.map_terrain(surface, {"sea": view_sea.astype(np.float32)}, vtf,
                                            runoff.relief_colors, args.target_vertices)
            ground = render_map(terrain, render, args.width, round(args.width * shape[0] / shape[1]),
                                **roads_map.light(args))
        relief = Image.open(render)
    # The sea mask in image pixels, looked up through the same placement as the lines
    w, h = ground.size
    inverse = np.linalg.inv(np.column_stack([ground.matrix, [0, 0, 1]]))
    px = np.stack([*np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5), np.ones((h, w))], axis=-1) @ inverse
    col, row = ~vtf * (px[..., 0], px[..., 1])
    sea_px = view_sea[np.clip(row.astype(int), 0, shape[0] - 1), np.clip(col.astype(int), 0, shape[1] - 1)]

    seg_px = ground.cells(lines.segments[..., 0], lines.segments[..., 1], tf)
    q = flow.ravel()[lines.cell]
    dry = grade(relief, sea_px, DRY, (196, 206, 208))
    dry = draw_segments(dry, seg_px, np.full(len(q), 1.1), np.tile([0.42, 0.30, 0.20, 0.30], (len(q), 1)))
    storm = grade(relief, sea_px, STORM, (10, 22, 36))
    wide = np.maximum(width_m(q) * ground.px_per_unit, 0.9)
    storm = draw_segments(storm, seg_px, wide, WATER(strength(q)), shade=0.25)

    at, size = crossings(lines, flow, tf)
    marks = Image.new("RGBA", storm.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(marks)
    inside = 0
    for (x, y), s in zip(ground.cells(*lines.segments[at].mean(axis=1).T, tf), size):
        if not (0 <= x < w and 0 <= y < h):
            continue
        inside += 1
        k = 11 + 0.30 * np.sqrt(s)
        d.ellipse([x - k, y - k, x + k, y + k], outline=(*WARN, 255), width=5)
    storm.paste(marks, (0, 0), marks)
    print(f"  {inside} road crossings at {BIG_M3S:.0f} m3/s or more; largest flow in view "
          f"{flow[window].max():,.0f} m3/s")

    margin, top, gap, bottom = 200, 590, 170, 610
    W, H = w + 2 * margin, top + 2 * h + gap + bottom
    poster = Image.new("RGB", (W, H), INK)
    y2 = top + h + gap
    poster.paste(dry, (margin, top))
    poster.paste(storm, (margin, y2))
    d = ImageDraw.Draw(poster)
    d.text((margin, 150), "DRY RIVERS", font=_font("InterDisplay-Bold.otf", 170), fill=PAPER)
    d.text((margin, 355), "San Diego is laced with rivers you never see, until the storm that fills them.",
           font=_font("Inter-Light.otf", 60), fill=PAPER)
    label = _font("Inter-SemiBold.otf", 46)
    d.text((margin, top - 24), "Most days", font=label, fill=PAPER, anchor="ls")
    d.text((margin, y2 - 24), "The hundred-year storm", font=label, fill=PAPER, anchor="ls")
    place(d, ground, (margin, top), TOWNS, _font("Inter-SemiBold.otf", 34), INK, "#f3e6cf", True)
    place(d, ground, (margin, y2), RIVERS, _font("Inter-MediumItalic.otf", 36), PAPER, "#0b121c", False)

    y = y2 + h + 90
    body = _font("Inter-Regular.otf", 38)
    x = margin
    for s, name in ((10, "10"), (100, "100"), (1000, "1,000"), (3000, "3,000 m³ per second")):
        k = max(width_m(s) * ground.px_per_unit, 0.9)
        d.rounded_rectangle([x, y - k / 2, x + 150, y + k / 2], radius=k / 2,
                            fill=tuple(int(255 * v) for v in WATER(float(strength(s)))[:3]))
        d.text((x + 172, y), name, font=body, fill=PAPER, anchor="lm")
        x += 172 + d.textlength(name, font=body) + 70
    x = margin
    y += 95
    d.ellipse([x + 4, y - 20, x + 44, y + 20], outline=WARN, width=5)
    d.text((x + 70, y), f"A numbered road crosses a stream carrying {BIG_M3S:.0f} m³ per second or more. "
           "Many have bridges.", font=body, fill=PAPER, anchor="lm")
    small = _font("Inter-Regular.otf", 29)
    for k, line in enumerate((
            "Estimated peak flow with a 1-in-100 chance in any year, from USGS regional equations (SIR 2012-5113), "
            "drainage area and mean yearly rain (PRISM, WorldClim).",
            "Natural streams: no dams, storm drains or paving, and rougher in the desert and for the largest rivers. "
            "Line widths are exaggerated. Not a flood hazard map.",
            "Checked against USGS peak records at 29 gauges with no dam effects on record: estimated 1-in-10 floods run 5% low at the median and "
            "are usually within a factor of two.",
            "The storm would not strike everywhere at once. Elevation: AWS Terrain Tiles (USGS 3DEP). "
            "Roads: Overture Maps. Made with terrain-maker.")):
        d.text((margin, y + 90 + 46 * k), line, font=small, fill=MUTED)
    out = args.output_dir / "san_diego_dry_rivers.png"
    poster.save(out)
    print(f"Map: {out} {poster.size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

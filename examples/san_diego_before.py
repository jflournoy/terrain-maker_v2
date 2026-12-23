#!/usr/bin/env python
"""
Before the Harbor: San Diego's bays and marshes as the first shoreline survey found them.

Water, tidal flat, marsh, beach and dune come from the U.S. Coast Survey's sheets of 1851-52, as
traced by SFEI, SCCWRP and CSUN (caltsheets.org). They are laid over today's terrain, lowered
where the bays have been filled since.

Requires bpy, pyogrio and a network connection the first time. Usage:
    python examples/san_diego_before.py
    python examples/san_diego_before.py --width 1200 --cell 25 --samples 8
    python examples/san_diego_before.py --compose-only
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyogrio
import requests
import shapely
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.features import rasterize
from scipy import ndimage

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from san_diego_drowned_coast import TILE_CACHE, UTM_CRS, _font  # noqa: E402
from terrain_maker.terrain.elevation_tiles import tile_dem  # noqa: E402
from terrain_maker.terrain.map_render import ViewImage, render_perspective, terrain_from_grid  # noqa: E402
from terrain_maker.terrain.road_styling import road_coverage  # noqa: E402

DATA_DIR = project_root / "data" / "san_diego_before"
LAYERS_URL = "https://www.caltsheets.org/geofetch/tsheets/SoCal_TSheets_GIS_2014.zip"
GDB = "SoCal_TSheets_GIS__SFEI_SCCWRP_CSUN_2014.gdb"
VIEW = (32.535, -117.285, 32.850, -116.985)   # Tijuana Estuary to False Bay
ELEV_SCALE = 1e-4
EXAGGERATION = 3.0
HEADING, PITCH = 0.0, 56.0
# In drawing order: key, what the survey calls it, height given to it (m), color
HABITATS = [
    ("water", [("Open Water", None)], 0.0, (.34, .10, .86)),
    ("flat", [("Unvegetated", None)], 0.3, (.93, .28, .36)),
    ("marsh", [("Vegetated", None)], 0.8, (1.0, .72, .10)),
    ("sand", [("Beach", None), ("Dune", None)], None, (1.0, .93, .72)),
    ("channel", [("Channel", None)], 0.0, (.34, .10, .86)),
]
LAND_LOW, LAND_HIGH = np.array([.115, .085, .15]), np.array([.40, .30, .42])
BG, INK, MUTED = (9, 7, 13), (250, 240, 228), (176, 160, 178)
LABELS = [
    ("False Bay", "Mission Bay today", 32.782, -117.225, (0, .10)),
    ("River delta", "The river ran into\nSan Diego Bay in 1852.\nThe airport covers its\nmudflats now.", 32.7345, -117.1945, (0, .25)),
    ("Spanish Bight", "Filled in the 1940s", 32.6965, -117.1937, (0, .43)),
    ("Tijuana Estuary", "Still a marsh today", 32.556, -117.122, (0, .80)),
]


def habitat_layers(tf, shape):
    """The survey's habitats as masks on a grid, by key, and the tidal channels drawn as lines."""
    path = DATA_DIR / LAYERS_URL.rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(LAYERS_URL, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    source = f"/vsizip/{path}/{GDB}"
    crs = pyogrio.read_info(source, layer="SoCalTSheets_Habitat_Polygons")["crs"]
    move = Transformer.from_crs(crs, UTM_CRS, always_xy=True)
    frame = shapely.box(*(tf * (0, shape[0])), *(tf * (shape[1], 0)))

    def read(layer, columns):
        _, _, geometry, fields = pyogrio.raw.read(source, layer=layer, bbox=frame.buffer(200).bounds, columns=columns)
        return shapely.transform(shapely.from_wkb(geometry), lambda a: np.column_stack(move.transform(*a.T))), fields

    shapes, (primary,) = read("SoCalTSheets_Habitat_Polygons", ["Primary_1"])
    masks = {}
    for key, names, _, _ in HABITATS:
        chosen = shapes[np.isin(primary, [name for name, _ in names])]
        if not len(chosen):
            raise RuntimeError(f"The survey has no {key} here")
        masks[key] = rasterize(list(chosen), out_shape=shape, transform=tf).astype(bool)
    lines, _ = read("SoCalTSheets_Channel_Lines", ["Primary_1"])
    lines = [shapely.get_coordinates(part) for line in lines for part in getattr(line, "geoms", [line])]
    return masks, [xy for xy in lines if len(xy) > 1]


def render(path, width, cell, samples):
    south, west, north, east = VIEW
    dem, tf, _ = tile_dem(VIEW, 14 if cell < 14 else 13, UTM_CRS, cell, TILE_CACHE, path=DATA_DIR / f"dem_{cell:g}m.tif")
    masks, channels = habitat_layers(tf, dem.shape)
    # Outside the survey's shapes, whatever is at sea level and joins its open water is sea
    low, _ = ndimage.label((dem <= 0.5) | masks["water"])
    sea = np.isin(low, np.unique(low[masks["water"]])) & (low > 0)
    others = np.logical_or.reduce([masks[k] for k in ("flat", "marsh", "sand")])
    masks["water"] |= sea & ~others
    ground = np.maximum(dem, 1.0)
    for key, _, height, _ in HABITATS:
        if height is not None:
            ground[masks[key]] = height
        else:
            ground[masks[key]] = np.minimum(ground[masks[key]], 4.0)
    for key in masks:
        print(f"{key}: {masks[key].sum() * cell ** 2 / 1e6:.1f} km2")
    layers = {key: ndimage.gaussian_filter(mask.astype(np.float32), 0.7) for key, mask in masks.items()}
    layers["lines"] = road_coverage(channels, [max(14.0, 1.1 * cell)] * len(channels), tf, dem.shape).astype(np.float32)

    def colors(z, lines, **cover):
        up = np.clip(z / ELEV_SCALE / 320, 0, 1)[..., None] ** 0.6
        out = LAND_LOW * (1 - up) + LAND_HIGH * up
        for key, _, _, color in HABITATS:
            part = np.clip(cover[key], 0, 1)[..., None]
            out = out * (1 - part) + np.array(color) * part
        part = 0.85 * np.clip(lines, 0, 1)[..., None]
        out = out * (1 - part) + np.array(HABITATS[0][3]) * part
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    def by_name(z, water, flat, marsh, sand, channel, lines):
        return colors(z, lines, water=water, flat=flat, marsh=marsh, sand=sand, channel=channel)

    terrain = terrain_from_grid(ground, tf, UTM_CRS, by_name, layers, target_vertices=int(1.05 * dem.size),
                                elevation_scale=ELEV_SCALE)
    center = tf * (dem.shape[1] / 2, dem.shape[0] / 2)
    return render_perspective(terrain, path, width, round(width * 1.1), look_at=center, heading=HEADING, pitch=PITCH,
                              distance=2.75 * dem.shape[0] * cell, focal_length=74,
                              height_scale=EXAGGERATION / (cell * 100 * ELEV_SCALE), samples=samples,
                              sun_elevation=34, sun_azimuth=305, sun_intensity=.12, sky_strength=.2,
                              boundary_extension=True)


def compose(path):
    image = Image.open(path).convert("RGB")
    view = ViewImage.load(path.with_suffix(".view.json"))
    solid = np.asarray(image).max(axis=2) > 8
    rows, cols = np.flatnonzero(solid.any(axis=1)), np.flatnonzero(solid.any(axis=0))
    top, left = rows[0], cols[0]
    box = (left, top, cols[-1] + 1, rows[-1] + 1)
    image, mask = image.crop(box), Image.fromarray(solid).crop(box)
    k = image.width / 3560          # laid out on a page 4500 wide

    def px(v):
        return round(v * k)

    def font(name, size):
        return _font(f"Inter{name}.otf", px(size))

    margin, head, foot = px(150), px(930), px(400)
    at_x = px(4500) - margin - image.width
    poster = Image.new("RGB", (px(4500), head + image.height + foot), BG)
    poster.paste(image, (at_x, head), mask)
    d = ImageDraw.Draw(poster)
    for title, note, lat, lon, (tx, ty) in LABELS:
        x, y = view.lonlat(lon, lat, 0) + (at_x - left, head - top)
        tx, ty = margin + tx, head + ty * image.height
        end = d.textbbox((tx, ty), title, font=font("-SemiBold", 66))[2]
        d.line([(end + px(24), ty + px(42)), (x, y)], fill=INK, width=px(5))
        d.ellipse([x - px(14), y - px(14), x + px(14), y + px(14)], fill=INK, outline=BG, width=px(4))
        d.text((tx, ty), title, font=font("-SemiBold", 66), fill=INK)
        d.multiline_text((tx, ty + px(80)), note, font=font("-Regular", 50), fill=MUTED, spacing=px(12))
    d.text((margin - px(12), px(130)), "BEFORE THE HARBOR", font=font("Display-Bold", 350), fill=INK)
    d.multiline_text((margin, px(560)), "San Diego's bays and marshes in 1851\N{EN DASH}52, before they were dredged and filled.\n"
                     "This is Kumeyaay land.", font=font("-Light", 84), fill=INK, spacing=px(22))
    x, y = margin, poster.height - px(290)
    for key, text in (("water", "Open water and channels"), ("flat", "Tidal flat"), ("marsh", "Marsh"), ("sand", "Beach and dune")):
        color = next(tuple(int(255 * v) for v in c) for name, _, _, c in HABITATS if name == key)
        d.rectangle([x, y, x + px(120), y + px(66)], fill=color)
        d.text((x + px(150), y + px(33)), text, font=font("-SemiBold", 56), fill=INK, anchor="lm")
        x += px(150) + d.textlength(text, font=font("-SemiBold", 56)) + px(110)
    d.text((margin, y + px(125)), "Shoreline: U.S. Coast Survey, traced by SFEI, SCCWRP and CSUN (caltsheets.org). Hills: today's terrain, "
           f"heights \N{MULTIPLICATION SIGN}{EXAGGERATION:g} (Terrain Tiles).", font=font("-Regular", 42), fill=MUTED)
    return poster


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--output-dir", type=Path, default=project_root / "output" / "san_diego_before")
    p.add_argument("--compose-only", action="store_true", help="Lay out the last render again")
    p.add_argument("--width", type=int, default=4500)
    p.add_argument("--cell", type=float, default=9.0, help="Grid cell in metres")
    p.add_argument("--samples", type=int, default=48)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "render.png"
    if not args.compose_only:
        render(path, args.width, args.cell, args.samples)
    poster = compose(path)
    poster.save(args.output_dir / "san_diego_before.png")
    print(f"Poster: {args.output_dir / 'san_diego_before.png'} {poster.size}")


if __name__ == "__main__":
    main()

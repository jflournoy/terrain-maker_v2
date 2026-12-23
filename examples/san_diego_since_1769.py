#!/usr/bin/env python
"""
Since 1769: what has been added to San Diego's land, from the bays to the mountains.

Today's streets are lit over bare terrain, with the reservoirs behind the dams, and the parts of the
bays and marshes surveyed in 1851-52 that are dry land now.

Requires bpy, pyogrio and a network connection the first time. Usage:
    python examples/san_diego_since_1769.py
    python examples/san_diego_since_1769.py --width 1700 --cell 50 --samples 8
    python examples/san_diego_since_1769.py --compose-only
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import seaborn as sns
import shapely
from matplotlib import colormaps
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.features import rasterize
from scipy import ndimage

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from san_diego_1769 import BG, DATA_DIR, INK, MUTED, habitat_layers  # noqa: E402
from san_diego_drowned_coast import OVERTURE_RELEASE, TILE_CACHE, UTM_CRS, _font  # noqa: E402
from terrain_maker.terrain.elevation_tiles import tile_dem  # noqa: E402
from terrain_maker.terrain.map_render import ViewImage, render_perspective, terrain_from_grid  # noqa: E402
from terrain_maker.terrain.overture import download_overture  # noqa: E402
from terrain_maker.terrain.road_styling import road_coverage  # noqa: E402

VIEW = (32.53, -117.46, 33.08, -116.45)       # the border to Lake Hodges, the ocean to the Cuyamacas
ELEV_SCALE = 1e-4
EXAGGERATION = 2.5
HEADING, PITCH = 0.0, 56.0
# Streets by class: drawn width (m), brightness
STREETS = {"motorway": (90.0, 1.0), "trunk": (75.0, .95), "primary": (55.0, .85), "secondary": (45.0, .75),
           "tertiary": (34.0, .62), "residential": (26.0, .5), "living_street": (26.0, .5), "unclassified": (26.0, .45)}
GLOW_M, GLOW = 260.0, 0.9
RESERVOIR_KM2 = 0.1              # smaller ones are left out
FILL_ABOVE_M = 2.3               # old water and marsh higher than any tide is taken as filled
MAKO, LAND, LIGHTS = sns.color_palette("mako", as_cmap=True), colormaps["cividis"], colormaps["inferno"]
LAND_FROM, LAND_TO, LAND_TOP_M, LAND_DIM = .10, .62, 1500.0, .62
SEA_NEAR, SEA_FAR, SEA_REACH_M = .50, .15, 9000.0      # mako, darkening away from the shore
LAKE_RGB = np.array(MAKO(.88)[:3])
FILL_RGB = np.array(colormaps["viridis"](.72)[:3])
# Reservoir, year of its dam, latitude, longitude, height (m), side the text is on
RESERVOIRS = [
    ("Hodges", 1918, 33.060, -117.103, 96, "r"), ("San Vicente", 1943, 32.925, -116.921, 198, "r"),
    ("El Capitan", 1934, 32.903, -116.784, 229, "r"), ("Cuyamaca", 1888, 32.990, -116.570, 1414, "l"),
    ("Miramar", 1960, 32.916, -117.099, 217, "l"), ("Murray", 1918, 32.787, -117.043, 163, "r"),
    ("Sweetwater", 1888, 32.697, -116.989, 73, "r"), ("Loveland", 1945, 32.788, -116.772, 413, "r"),
    ("Lower Otay", 1919, 32.627, -116.924, 150, "r"), ("Barrett", 1922, 32.692, -116.663, 490, "l"),
    ("Morena", 1912, 32.693, -116.530, 924, "l"),
]
# Over the ocean: title, note, the place, and the latitude and longitude of the text
NOTES = [
    ("The mesas", "Pools filled here \neach winter. At least\n95% are gone", 32.835, -117.140, (32.870, -117.440)),
    ("The bays", "Marsh and shallows,\ndredged and filled", 32.7345, -117.1945, (32.715, -117.440)),
]


def water_today(tf, shape):
    """Masks of all water today and of the named reservoirs, and the rivers as lines."""
    table = download_overture(VIEW, "base", "water", ["geometry", "subtype", "class", "names"], OVERTURE_RELEASE,
                              DATA_DIR / f"water_wide_{OVERTURE_RELEASE}.parquet")
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    water, lakes, lines = [], [], []
    for row in table.to_pylist():
        shape_ = shapely.transform(shapely.from_wkb(row["geometry"]), lambda a: np.column_stack(to_utm.transform(*a.T)))
        named = bool((row["names"] or {}).get("primary"))
        if "Polygon" in shape_.geom_type:
            water.append(shape_)
            if named and row["subtype"] in ("reservoir", "lake") and row["class"] != "basin" and shape_.area > RESERVOIR_KM2 * 1e6:
                lakes.append(shape_)
        elif "Line" in shape_.geom_type and row["subtype"] == "river":
            lines += [shapely.get_coordinates(part) for part in getattr(shape_, "geoms", [shape_])]
    if not lakes or not lines:
        raise RuntimeError(f"Overture {OVERTURE_RELEASE} has no reservoirs or no rivers here")
    return *(rasterize(s, out_shape=shape, transform=tf).astype(bool) for s in (water, lakes)), lines


def street_light(tf, shape):
    """How bright today's streets make each cell, 0-1."""
    table = download_overture(VIEW, "transportation", "segment", ["geometry", "subtype", "class"], OVERTURE_RELEASE,
                              DATA_DIR / f"streets_wide_{OVERTURE_RELEASE}.parquet")
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    kinds, shapes = np.array(table["class"].to_pylist(), dtype=object), table["geometry"].to_pylist()
    light = np.zeros(shape, np.float32)
    for kind, (wide, bright) in STREETS.items():
        lines = shapely.from_wkb([shapes[i] for i in np.flatnonzero(kinds == kind)])
        if not len(lines):
            raise RuntimeError(f"Overture {OVERTURE_RELEASE} has no {kind} streets here")
        lines = shapely.transform(lines, lambda a: np.column_stack(to_utm.transform(*a.T)))
        lines = [shapely.get_coordinates(line) for line in lines]
        light = np.maximum(light, bright * road_coverage(lines, [max(wide, 1.1 * tf.a)] * len(lines), tf, shape))
    return light.astype(np.float32)


def render(path, width, cell, samples):
    dem, tf, _ = tile_dem(VIEW, 13 if cell < 30 else 12, UTM_CRS, cell, TILE_CACHE, path=DATA_DIR / f"dem_wide_{cell:g}m.tif")
    masks, _, _ = habitat_layers(tf, dem.shape)
    water, lakes, rivers = water_today(tf, dem.shape)
    filled = (masks["water"] | masks["flat"] | masks["marsh"]) & ~water & (dem > FILL_ABOVE_M)
    filled = ndimage.binary_opening(filled, iterations=max(1, round(40 / cell)))
    print(f"Filled since 1851: {filled.sum() * cell ** 2 / 1e6:.1f} km2")
    print(f"Reservoirs: {lakes.sum() * cell ** 2 / 1e6:.1f} km2")
    light = street_light(tf, dem.shape) * ~lakes
    glow = np.clip(GLOW * ndimage.gaussian_filter(light, GLOW_M / cell), 0, 1)

    def soft(mask, cells=0.7):
        return ndimage.gaussian_filter(mask.astype(np.float32), cells)

    far = np.clip(ndimage.distance_transform_edt(water) * cell / SEA_REACH_M, 0, 1).astype(np.float32)
    layers = {"water": soft(water & ~lakes), "lakes": soft(lakes), "filled": soft(filled), "light": light, "glow": glow, "far": far,
              "rivers": road_coverage(rivers, [max(70.0, 1.4 * cell)] * len(rivers), tf, dem.shape).astype(np.float32)}

    def colors(z, water, lakes, filled, light, glow, far, rivers):
        up = np.clip(z / ELEV_SCALE / LAND_TOP_M, 0, 1) ** .6
        out = LAND(LAND_FROM + (LAND_TO - LAND_FROM) * up)[..., :3] * LAND_DIM
        for part, color in ((.6 * rivers, LAKE_RGB * .75), (.8 * filled, FILL_RGB), (water, MAKO(SEA_NEAR + (SEA_FAR - SEA_NEAR) * far ** .5)[..., :3]),
                            (np.clip(1.1 * glow, 0, .55), np.array(LIGHTS(.62)[:3])),
                            (np.clip(1.15 * light, 0, 1), LIGHTS(np.clip(.70 + .29 * light, 0, .99))[..., :3]),
                            (lakes, LAKE_RGB)):
            part = np.clip(part, 0, 1)[..., None]
            out = out * (1 - part) + color * part
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    ground = np.where(water & (dem < 1), 0, np.maximum(dem, 0)).astype(np.float32)
    # The terrain has some reservoirs drawn down, or their beds: fill each to its shore
    bodies, count = ndimage.label(lakes)
    shore = ndimage.grey_dilation(bodies, size=3) * ~lakes
    level = ndimage.median(ground, shore, np.arange(1, count + 1))
    ground = np.where(lakes, np.concatenate([[0], level])[bodies], ground).astype(np.float32)
    terrain = terrain_from_grid(ground, tf, UTM_CRS, colors, layers, target_vertices=int(1.05 * dem.size),
                                elevation_scale=ELEV_SCALE)
    center = tf * (dem.shape[1] / 2, dem.shape[0] / 2)
    return render_perspective(terrain, path, width, round(width * .8), look_at=center, heading=HEADING, pitch=PITCH,
                              distance=2.3 * dem.shape[1] * cell, focal_length=74,
                              height_scale=EXAGGERATION / (cell * 100 * ELEV_SCALE), samples=samples,
                              sun_elevation=34, sun_azimuth=305, sun_intensity=.12, sky_strength=.2, boundary_extension=True)


def compose(path):
    image = Image.open(path).convert("RGB")
    view = ViewImage.load(path.with_suffix(".view.json"))
    solid = np.asarray(image).max(axis=2) > 8
    rows, cols = np.flatnonzero(solid.any(axis=1)), np.flatnonzero(solid.any(axis=0))
    top, left = rows[0], cols[0]
    box = (left, top, cols[-1] + 1, rows[-1] + 1)
    image, mask = image.crop(box), Image.fromarray(solid).crop(box)
    k = image.width / 4200          # laid out on a page 4400 wide

    def px(v):
        return round(v * k)

    def font(name, size):
        return _font(f"Inter{name}.otf", px(size))

    margin, head, foot = px(100), px(780), px(330)
    poster = Image.new("RGB", (image.width + 2 * margin, head + image.height + foot), BG)
    poster.paste(image, (margin, head), mask)
    d = ImageDraw.Draw(poster)
    bold, small, halo = font("-SemiBold", 58), font("-Regular", 46), {"stroke_width": px(7), "stroke_fill": BG}
    for name, year, lat, lon, height, side in RESERVOIRS:
        x, y = view.lonlat(lon, lat, height * ELEV_SCALE) + (margin - left, head - top)
        x += px(75) if side == "r" else -px(75)
        d.text((x, y), name, font=bold, fill=INK, anchor=("l" if side == "r" else "r") + "s", **halo)
        d.text((x, y + px(50)), str(year), font=small, fill=INK, anchor=("l" if side == "r" else "r") + "s", **halo)
    for title, note, lat, lon, at in NOTES:
        x, y = view.lonlat(lon, lat, 0) + (margin - left, head - top)
        tx, ty = view.lonlat(at[1], at[0], 0) + (margin - left, head - top)
        d.line([(d.textbbox((tx, ty), title, font=bold)[2] + px(20), ty + px(38)), (x, y)], fill=INK, width=px(4))
        d.ellipse([x - px(12), y - px(12), x + px(12), y + px(12)], fill=INK, outline=BG, width=px(4))
        d.text((tx, ty), title, font=bold, fill=INK, **halo)
        d.multiline_text((tx, ty + px(72)), note, font=small, fill=INK, spacing=px(10), **halo)
    d.text((margin - px(12), px(100)), "SINCE 1769", font=font("Display-Bold", 350), fill=INK)
    d.text((margin, px(560)), "What has been added to San Diego: the streets, the reservoirs, and the ground that was bay.",
           font=font("-Light", 78), fill=INK)
    x, y = margin, poster.height - px(235)
    for color, text in ((LIGHTS(.85)[:3], "Streets"), (LAKE_RGB, "Reservoirs, with the year of the dam"), (FILL_RGB, "Bay and marsh, now dry land")):
        d.rectangle([x, y, x + px(110), y + px(60)], fill=tuple(int(255 * v) for v in color))
        d.text((x + px(135), y + px(30)), text, font=font("-SemiBold", 54), fill=INK, anchor="lm")
        x += px(135) + d.textlength(text, font=font("-SemiBold", 54)) + px(110)
    d.text((margin, y + px(110)), "Old shore: U.S. Coast Survey 1851\N{EN DASH}52, traced by SFEI, SCCWRP and CSUN. Today: Overture Maps, Terrain Tiles. "
           f"Pool losses: City of San Diego report, 2013. Heights \N{MULTIPLICATION SIGN}{EXAGGERATION:g}.", font=font("-Regular", 42), fill=MUTED)
    return poster


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--output-dir", type=Path, default=project_root / "output" / "san_diego_since_1769")
    p.add_argument("--compose-only", action="store_true", help="Lay out the last render again")
    p.add_argument("--width", type=int, default=5000)
    p.add_argument("--cell", type=float, default=22.0, help="Grid cell in metres")
    p.add_argument("--samples", type=int, default=48)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "render.png"
    if not args.compose_only:
        render(path, args.width, args.cell, args.samples)
    poster = compose(path)
    poster.save(args.output_dir / "san_diego_since_1769.png")
    print(f"Poster: {args.output_dir / 'san_diego_since_1769.png'} {poster.size}")


if __name__ == "__main__":
    main()

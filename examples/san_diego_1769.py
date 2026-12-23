#!/usr/bin/env python
"""
San Diego, 1769: an approximation of the bays, marshes and rivers when the Spanish arrived.

Water, tidal flat, marsh, beach and dune come from the U.S. Coast Survey's sheets of 1851-52, as
traced by SFEI, SCCWRP and CSUN (caltsheets.org), made before the bays were
dredged and filled. By then the San Diego River had moved to San Diego Bay. Here it is put
back in the old bed that the 1852 sheet shows running to False Bay, where it went in the late 1700s.
Rivers inland follow today's courses. The hills are today's terrain.

Requires bpy, pyogrio and a network connection the first time. Usage:
    python examples/san_diego_1769.py
    python examples/san_diego_1769.py --width 1200 --cell 25 --samples 8
    python examples/san_diego_1769.py --compose-only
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

from san_diego_drowned_coast import OVERTURE_RELEASE, TILE_CACHE, UTM_CRS, _font  # noqa: E402
from terrain_maker.terrain.elevation_tiles import tile_dem  # noqa: E402
from terrain_maker.terrain.map_render import ViewImage, render_perspective, terrain_from_grid  # noqa: E402
from terrain_maker.terrain.overture import download_overture  # noqa: E402
from terrain_maker.terrain.road_styling import road_coverage  # noqa: E402

DATA_DIR = project_root / "data" / "san_diego_1769"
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
RIVERS = ("San Diego River", "Sweetwater River", "Otay River", "Tijuana River", "Río Tijuana")
RIVER_M = 75.0                   # drawn width
# The San Diego River of 1851 (sheet, and the longitude west of which today's river is the later channel)
MOVED_SHEET, OLD_BED_SHEET, OLD_BED_LON = "T333", "T363", -117.2000
OLD_BED_NORTH = 3625000.0        # UTM; the sheet's other river channel, Tecolote Creek, is north of this
LAND_LOW, LAND_HIGH = np.array([.115, .085, .15]), np.array([.40, .30, .42])
BG, INK, MUTED = (9, 7, 13), (250, 240, 228), (176, 160, 178)
LABELS = [
    ("False Bay", "Mission Bay today", 32.787, -117.2215, (0, .085)),
    ("San Diego River", "It emptied into False\nBay in the late 1700s", 32.7575, -117.2065, (0, .185)),
    ("Tidal flats", "The airport today", 32.7345, -117.1945, (0, .31)),
    ("Spanish Bight", "Filled in the 1940s", 32.6965, -117.1937, (0, .425)),
    ("Tijuana Estuary", "Still a marsh today", 32.556, -117.122, (0, .80)),
]


def old_bed(channels, marsh, start):
    """One line down the middle of the old bed's traced pieces, from start to the marsh of False Bay."""
    bed = shapely.union_all(channels)
    x0, y0, x1, y1 = bed.bounds
    line = [start]
    for x in np.arange(x1 - 30, x0, -60.0):
        across = shapely.intersection(bed, shapely.LineString([(x, y0 - 10), (x, y1 + 10)]))
        if not across.is_empty:
            line.append((x, across.centroid.y))
    west = shapely.union_all([m for m in marsh if m.centroid.x < x0])
    end = shapely.get_coordinates(shapely.shortest_line(shapely.Point(line[-1]), west))[1]
    toward = end - np.array(line[-1])
    return np.vstack([line, end, end + toward / max(np.hypot(*toward), 1.0) * 150])


def rivers():
    """Today's rivers in UTM, with the San Diego River cut where its bed of 1769 turned to False Bay."""
    table = download_overture(VIEW, "base", "water", ["geometry", "names"], OVERTURE_RELEASE,
                              DATA_DIR / f"water_{OVERTURE_RELEASE}.parquet")
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    out = []
    for water in table.to_pylist():
        line, name = shapely.from_wkb(water["geometry"]), (water["names"] or {}).get("primary")
        if name not in RIVERS or "Line" not in line.geom_type:
            continue
        if name == "San Diego River":
            line = shapely.intersection(line, shapely.box(OLD_BED_LON, 32, -116, 34))
        for part in getattr(line, "geoms", [line]):
            if part.length > 0:
                out.append(np.column_stack(to_utm.transform(*shapely.get_coordinates(part).T)))
    if not out:
        raise RuntimeError(f"Overture {OVERTURE_RELEASE} has none of {RIVERS} here")
    return out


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

    shapes, (primary, kind, sheet) = read("SoCalTSheets_Habitat_Polygons", ["Primary_1", "Subclassification", "Tsheet_Num"])
    moved = (kind == "Fluvial") & (sheet == MOVED_SHEET)
    if not moved.any():
        raise RuntimeError(f"No river channel on sheet {MOVED_SHEET}")
    primary = np.where(moved, "Later bed", primary)
    masks = {}
    for key, names, _, _ in HABITATS:
        chosen = shapes[np.isin(primary, [name for name, _ in names])]
        if not len(chosen):
            raise RuntimeError(f"The survey has no {key} here")
        masks[key] = rasterize(list(chosen), out_shape=shape, transform=tf).astype(bool)
    # What the river's later bed crossed was marsh where marsh is on both sides, and dry land elsewhere
    later = rasterize(list(shapes[moved]), out_shape=shape, transform=tf).astype(bool)
    masks["marsh"] |= later & ndimage.binary_closing(masks["marsh"], iterations=round(150 / tf.a))
    lines, _ = read("SoCalTSheets_Channel_Lines", ["Primary_1"])
    lines = [shapely.get_coordinates(part) for line in lines for part in getattr(line, "geoms", [line])]
    bed = shapes[(kind == "Fluvial") & (sheet == OLD_BED_SHEET) & (shapely.get_y(shapely.centroid(shapes)) < OLD_BED_NORTH)]
    if not len(bed):
        raise RuntimeError(f"No old river bed on sheet {OLD_BED_SHEET}")
    marsh = shapes[(primary == "Vegetated") & (sheet == OLD_BED_SHEET)]
    return masks, [xy for xy in lines if len(xy) > 1], (bed, marsh)


def render(path, width, cell, samples):
    south, west, north, east = VIEW
    dem, tf, _ = tile_dem(VIEW, 14 if cell < 14 else 13, UTM_CRS, cell, TILE_CACHE, path=DATA_DIR / f"dem_{cell:g}m.tif")
    masks, channels, (bed, marsh) = habitat_layers(tf, dem.shape)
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
    flow = rivers()
    x, y = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True).transform(OLD_BED_LON, 32.760)
    ends = np.vstack([line[[0, -1]] for line in flow])
    flow.append(old_bed(bed, marsh, ends[np.argmin(np.hypot(ends[:, 0] - x, ends[:, 1] - y))]))
    layers["rivers"] = road_coverage(flow, [RIVER_M] * len(flow), tf, dem.shape).astype(np.float32)
    layers["lines"] = road_coverage(channels, [max(14.0, 1.1 * cell)] * len(channels), tf, dem.shape).astype(np.float32)

    def colors(z, lines, rivers, **cover):
        up = np.clip(z / ELEV_SCALE / 320, 0, 1)[..., None] ** 0.6
        out = LAND_LOW * (1 - up) + LAND_HIGH * up
        for key, _, _, color in HABITATS:
            part = np.clip(cover[key], 0, 1)[..., None]
            out = out * (1 - part) + np.array(color) * part
        part = np.clip(np.maximum(0.85 * lines, rivers), 0, 1)[..., None]
        out = out * (1 - part) + np.array(HABITATS[0][3]) * part
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    def by_name(z, water, flat, marsh, sand, channel, lines, rivers):
        return colors(z, lines, rivers, water=water, flat=flat, marsh=marsh, sand=sand, channel=channel)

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
    d.text((margin - px(12), px(130)), "SAN DIEGO, 1769", font=font("Display-Bold", 350), fill=INK)
    d.multiline_text((margin, px(560)), "Kumeyaay land, about when the Spanish arrived: an approximation.\n"
                     "The bays had not been dredged or filled, and the river ran to False Bay.", font=font("-Light", 84), fill=INK, spacing=px(22))
    x, y = margin, poster.height - px(290)
    for key, text in (("water", "Water"), ("flat", "Tidal flat"), ("marsh", "Marsh"), ("sand", "Beach and dune")):
        color = next(tuple(int(255 * v) for v in c) for name, _, _, c in HABITATS if name == key)
        d.rectangle([x, y, x + px(120), y + px(66)], fill=color)
        d.text((x + px(150), y + px(33)), text, font=font("-SemiBold", 56), fill=INK, anchor="lm")
        x += px(150) + d.textlength(text, font=font("-SemiBold", 56)) + px(110)
    d.multiline_text((margin, y + px(115)), "Shoreline: U.S. Coast Survey 1851\N{EN DASH}52, traced by SFEI, SCCWRP and CSUN. River mouth: old bed "
           f"on the 1852 sheet.\nOther rivers: today's courses (Overture Maps). Hills: today's terrain, heights \N{MULTIPLICATION SIGN}{EXAGGERATION:g} (Terrain Tiles).", font=font("-Regular", 42), fill=MUTED, spacing=px(12))
    return poster


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--output-dir", type=Path, default=project_root / "output" / "san_diego_1769")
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
    poster.save(args.output_dir / "san_diego_1769.png")
    print(f"Poster: {args.output_dir / 'san_diego_1769.png'} {poster.size}")


if __name__ == "__main__":
    main()

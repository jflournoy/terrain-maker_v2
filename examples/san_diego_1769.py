#!/usr/bin/env python
"""
San Diego, 1769: an approximation of the bays, marshes and rivers when the Spanish arrived.

Water, tidal flat, marsh, beach and dune come from the U.S. Coast Survey's sheets of 1851-52, as
traced by SFEI, SCCWRP and CSUN (caltsheets.org), made before the bays were
dredged and filled. The San Diego River emptied into San Diego Bay in 1769, as it did again in 1851;
in between it also ran to False Bay. Its mouth here is the channel surveyed in 1851.
Rivers inland follow today's courses, and smaller streams are modeled from today's terrain.

Requires bpy, pyogrio and a network connection the first time. Usage:
    python examples/san_diego_1769.py
    python examples/san_diego_1769.py --width 1200 --cell 25 --samples 8
    python examples/san_diego_1769.py --compose-only
    python examples/san_diego_1769.py --wetlands
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyogrio
import requests
import shapely
from PIL import Image, ImageDraw
import seaborn as sns
from matplotlib import colormaps
from pyproj import Transformer
from rasterio.features import rasterize
from scipy import ndimage

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from san_diego_drowned_coast import OVERTURE_RELEASE, TILE_CACHE, UTM_CRS, _font  # noqa: E402
from terrain_maker.terrain.elevation_tiles import tile_dem  # noqa: E402
from terrain_maker.terrain.hydrology.accumulation import accumulate  # noqa: E402
from terrain_maker.terrain.hydrology.drainage_tree import drainage_tree  # noqa: E402
from terrain_maker.terrain.map_render import ViewImage, render_perspective, terrain_from_grid  # noqa: E402
from terrain_maker.terrain.overture import download_overture  # noqa: E402
from terrain_maker.terrain.road_styling import road_coverage  # noqa: E402
from terrain_maker.terrain.visualization.flow_lines import flow_lines  # noqa: E402

DATA_DIR = project_root / "data" / "san_diego_1769"
LAYERS_URL = "https://www.caltsheets.org/geofetch/tsheets/SoCal_TSheets_GIS_2014.zip"
GDB = "SoCal_TSheets_GIS__SFEI_SCCWRP_CSUN_2014.gdb"
VIEW = (32.535, -117.285, 32.850, -116.985)   # Tijuana Estuary to False Bay
ELEV_SCALE = 1e-4
EXAGGERATION = 3.0
HEADING, PITCH = 0.0, 56.0
# Viridis from wettest to driest
WATER, FLAT, MARSH, SAND = (tuple(colormaps["viridis"](v)[:3]) for v in (.24, .50, .76, 1.0))
# In drawing order: key, what the survey calls it, height given to it (m), color
HABITATS = [
    ("water", [("Open Water", None)], 0.0, WATER),
    ("flat", [("Unvegetated", None)], 0.3, FLAT),
    ("marsh", [("Vegetated", None)], 0.8, MARSH),
    ("sand", [("Beach", None), ("Dune", None)], None, SAND),
    ("channel", [("Channel", None)], 0.0, WATER),
]
RIVERS = ("San Diego River", "Sweetwater River", "Otay River", "Tijuana River", "Río Tijuana")
RIVER_M = 75.0                   # drawn width
# The San Diego River's channel in the survey (sheet), and an older bed toward False Bay, dry by then
MOUTH_SHEET, OLD_BED_SHEET = "T333", "T363"
FLOW_RGB = np.array([.52, .74, .88])   # streams on land
# Streams by the area they drain (km2): from, drawn width (m), opacity
STREAMS = ((0.4, 22.0, .22), (1.5, 28.0, .36), (6.0, 38.0, .52), (25.0, 52.0, .70))
RIVER_OPACITY = .85
# The plain map: mako water, lightest at the shore and darkening over SEA_REACH_M; cividis land by height
SEA_NEAR, SEA_FAR, SEA_REACH_M = .86, .34, 9000.0
LAND_FROM, LAND_TO, LAND_TOP_M = .42, .97, 420.0
MAKO_FLAT, MAKO_MARSH = .95, .5          # flats as the palest water; marsh as this much of it over low land
OLD_BED_NORTH = 3625000.0        # UTM; T363's other river channel, Tecolote Creek, is north of this
LAND_LOW, LAND_HIGH = np.array([.085, .085, .11]), np.array([.33, .33, .39])
BG, INK, MUTED = (9, 7, 13), (250, 240, 228), (176, 160, 178)
LABELS = [
    ("False Bay", "Mission Bay today", 32.787, -117.2215, (0, .085)),
    ("San Diego River", "It emptied into San Diego\nBay, and later False Bay", 32.7575, -117.1985, (0, .185)),
    ("Tidal flats", "The airport today", 32.7345, -117.1945, (0, .31)),
    ("Spanish Bight", "Filled in the 1940s", 32.6965, -117.1937, (0, .425)),
    ("Tijuana Estuary", "Still a marsh today", 32.556, -117.122, (0, .80)),
]


def river_mouth(channel, masks, lines, tf):
    """The San Diego River from the north end of its surveyed channel to the open bay.

    Below the channel it crosses the marsh by the tidal creeks on the survey.
    """
    x0, y0, x1, y1 = channel.bounds
    top = shapely.intersection(channel, shapely.box(x0, y1 - 60, x1, y1))
    down = [(top.bounds[2], top.centroid.y)]
    for y in np.arange(y1 - 90, y0, -60.0):
        across = shapely.intersection(channel, shapely.LineString([(x0 - 10, y), (x1 + 10, y)]))
        if not across.is_empty:
            down.append((across.centroid.x, y))
    creeks = road_coverage(lines, [2.5 * tf.a] * len(lines), tf, masks["marsh"].shape) > 0.3
    bay = masks["water"] | masks["flat"]
    open_ground = masks["marsh"] | creeks | masks["channel"]
    shore = bay & ndimage.binary_dilation(open_ground)
    tree = drainage_tree(np.where(creeks | masks["channel"], 0.0, 1.0), shore, open_ground | shore)
    col, row = (int(v) for v in ~tf * down[-1])
    rows, cols = np.nonzero(open_ground)
    near = np.hypot(rows - row, cols - col).argmin()
    cell, path = np.ravel_multi_index((rows[near], cols[near]), open_ground.shape), []
    while cell >= 0 and len(path) < 5000:
        path.append(tf * (cell % open_ground.shape[1] + 0.5, cell // open_ground.shape[1] + 0.5))
        step = tree.parent[cell]
        if step < 0:
            break
        cell = step
    return np.vstack([down, ndimage.gaussian_filter1d(np.array(path), 4, axis=0, mode="nearest")])


def rivers(mouth):
    """Today's rivers in UTM, with the San Diego River cut where its channel of 1851 turned to San Diego Bay."""
    table = download_overture(VIEW, "base", "water", ["geometry", "names"], OVERTURE_RELEASE,
                              DATA_DIR / f"water_{OVERTURE_RELEASE}.parquet")
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    west = to_utm.transform(*mouth[0], direction="INVERSE")[0]
    out = [mouth]
    for water in table.to_pylist():
        line, name = shapely.from_wkb(water["geometry"]), (water["names"] or {}).get("primary")
        if name not in RIVERS or "Line" not in line.geom_type:
            continue
        if name == "San Diego River":
            line = shapely.intersection(line, shapely.box(west, 32, -116, 34))
        for part in getattr(line, "geoms", [line]):
            if part.length > 0:
                out.append(np.column_stack(to_utm.transform(*shapely.get_coordinates(part).T)))
    if len(out) == 1:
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
    fluvial = kind == "Fluvial"
    mouth = shapes[fluvial & (sheet == MOUTH_SHEET)]
    old_bed = fluvial & (sheet == OLD_BED_SHEET) & (shapely.get_y(shapely.centroid(shapes)) < OLD_BED_NORTH)
    if not len(mouth) or not old_bed.any():
        raise RuntimeError(f"No river channel on sheet {MOUTH_SHEET}, or no old bed on {OLD_BED_SHEET}")
    primary = np.where(old_bed, "Dry", primary)
    masks = {}
    for key, names, _, _ in HABITATS:
        chosen = shapes[np.isin(primary, [name for name, _ in names])]
        if not len(chosen):
            raise RuntimeError(f"The survey has no {key} here")
        masks[key] = rasterize(list(chosen), out_shape=shape, transform=tf).astype(bool)
    lines, _ = read("SoCalTSheets_Channel_Lines", ["Primary_1"])
    lines = [shapely.get_coordinates(part) for line in lines for part in getattr(line, "geoms", [line])]
    dry = shapely.union_all(shapes[old_bed]).buffer(120)
    lines = [xy for xy in lines if len(xy) > 1 and not dry.intersects(shapely.LineString(xy))]
    return masks, lines, shapely.union_all(mouth)


def render(path, width, cell, samples, wetlands):
    south, west, north, east = VIEW
    dem, tf, _ = tile_dem(VIEW, 14 if cell < 14 else 13, UTM_CRS, cell, TILE_CACHE, path=DATA_DIR / f"dem_{cell:g}m.tif")
    masks, channels, mouth = habitat_layers(tf, dem.shape)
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
    flow = rivers(river_mouth(mouth, masks, channels, tf))
    river_cover = road_coverage(flow, [RIVER_M] * len(flow), tf, dem.shape).astype(np.float32)
    wet = np.logical_or.reduce([masks[k] for k in ("water", "flat", "marsh", "sand")])
    layers["flow"] = RIVER_OPACITY * river_cover * ~wet if not wetlands else streams(ground, wet, river_cover, tf)
    layers["rivers"] = river_cover * wet   # over the wetlands, in the color of water
    layers["lines"] = road_coverage(channels, [max(14.0, 1.1 * cell)] * len(channels), tf, dem.shape).astype(np.float32)
    # Channels the survey drew on dry land take the color of streams
    inland = ~ndimage.binary_dilation(wet, iterations=round(100 / cell))
    survey = np.maximum(0.0 if not wetlands else STREAMS[0][2] * layers["lines"], RIVER_OPACITY * layers["channel"])
    layers["flow"] = np.maximum(layers["flow"], survey * inland).astype(np.float32)
    for key in ("lines", "channel"):
        layers[key] = layers[key] * ~inland

    water_far = np.clip(ndimage.distance_transform_edt(masks["water"]) * cell / SEA_REACH_M, 0, 1)
    layers["far"] = ndimage.gaussian_filter(water_far, 2).astype(np.float32)

    def plain(z, lines, rivers, flow, far, **cover):
        """Land, water and rivers, with the wetlands only as a soft edge between them."""
        mako, land = sns.color_palette("mako", as_cmap=True), colormaps["cividis"]
        up = np.clip(z / ELEV_SCALE / LAND_TOP_M, 0, 1) ** 0.7
        out = land(LAND_FROM + (LAND_TO - LAND_FROM) * up)[..., :3]
        pale = np.array(mako(MAKO_FLAT)[:3])
        sea = mako(SEA_NEAR + (SEA_FAR - SEA_NEAR) * far ** 0.45)[..., :3]
        shallow = mako(SEA_NEAR - .22)[:3]
        for part, color in ((MAKO_MARSH * cover["marsh"], pale), (cover["flat"], pale), (cover["sand"], np.array(land(1.0)[:3]) * .6 + .4),
                            (flow, shallow), (np.maximum(cover["water"], cover["channel"]), sea),
                            (0.5 * lines, shallow), (rivers * (1 - cover["water"]), shallow)):
            part = np.clip(part, 0, 1)[..., None]
            out = out * (1 - part) + np.asarray(color) * part
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    def colors(z, lines, rivers, flow, far, **cover):
        up = np.clip(z / ELEV_SCALE / 320, 0, 1)[..., None] ** 0.6
        out = LAND_LOW * (1 - up) + LAND_HIGH * up
        part = np.clip(flow, 0, 1)[..., None]
        out = out * (1 - part) + FLOW_RGB * part
        for key, _, _, color in HABITATS:
            part = np.clip(cover[key], 0, 1)[..., None]
            out = out * (1 - part) + np.array(color) * part
        part = np.clip(np.maximum(0.85 * lines, rivers), 0, 1)[..., None]
        out = out * (1 - part) + np.array(HABITATS[0][3]) * part
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    def by_name(z, water, flat, marsh, sand, channel, flow, rivers, lines, far):
        return (colors if wetlands else plain)(z, lines, rivers, flow, far, water=water, flat=flat, marsh=marsh, sand=sand, channel=channel)

    terrain = terrain_from_grid(ground, tf, UTM_CRS, by_name, layers, target_vertices=int(1.05 * dem.size),
                                elevation_scale=ELEV_SCALE)
    center = tf * (dem.shape[1] / 2, dem.shape[0] / 2)
    return render_perspective(terrain, path, width, round(width * 1.1), look_at=center, heading=HEADING, pitch=PITCH,
                              distance=2.75 * dem.shape[0] * cell, focal_length=74,
                              height_scale=EXAGGERATION / (cell * 100 * ELEV_SCALE), samples=samples,
                              sun_elevation=34, sun_azimuth=305, sun_intensity=.12 if wetlands else .10, sky_strength=.2 if wetlands else .16,
                              boundary_extension=True)


def streams(ground, wet, rivers, tf):
    """How strongly to draw running water on each cell: every channel that today's land would drain."""
    cell = tf.a
    edge = np.zeros(ground.shape, bool)
    edge[[0, -1]] = edge[:, [0, -1]] = True
    shore = wet & ndimage.binary_dilation(~wet)
    # The mapped rivers are cut in, so that streams join them
    surface = np.where(wet, 0, ground - 10.0 * (rivers > 0.3)).astype(np.float32)
    tree = drainage_tree(surface, shore | (edge & ~wet), ~wet | shore)
    area = accumulate(tree.flow_direction(), ~wet * (cell ** 2 / 1e6))
    lines = flow_lines(tree, area, STREAMS[0][0], ground)
    drained = area.ravel()[lines.cell]
    xy = lines.segments * cell * (1, -1) + (tf.c, tf.f)
    out = RIVER_OPACITY * rivers
    for (least, wide, opacity), (most, _, _) in zip(STREAMS, (*STREAMS[1:], (np.inf, 0, 0))):
        part = xy[(drained >= least) & (drained < most)]
        out = np.maximum(out, opacity * road_coverage(list(part), [max(wide, 1.3 * cell)] * len(part), tf, ground.shape))
    out = np.where(wet, 0, out)
    glow = ndimage.gaussian_filter(out, 70 / cell)
    return np.where(wet, 0, np.maximum(out, np.clip(0.9 * glow, 0, .3))).astype(np.float32)


def compose(path, wetlands):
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

    margin, head, foot = px(150), px(930 if wetlands else 620), px(400 if wetlands else 300)
    page = px(4500) if wetlands else image.width + 2 * margin
    at_x = page - margin - image.width
    poster = Image.new("RGB", (page, head + image.height + foot), BG)
    poster.paste(image, (at_x, head), mask)
    d = ImageDraw.Draw(poster)
    if not wetlands:
        d.text((margin - px(12), px(130)), "SAN DIEGO, 1769", font=font("Display-Bold", 350), fill=INK)
        d.text((margin, poster.height - px(190)), "An approximation from the survey of 1851\N{EN DASH}52 (SFEI, SCCWRP, CSUN), Overture Maps and today's terrain.",
               font=font("-Regular", 46), fill=MUTED)
        return poster
    for title, note, lat, lon, (tx, ty) in LABELS:
        x, y = view.lonlat(lon, lat, 0) + (at_x - left, head - top)
        tx, ty = margin + tx, head + ty * image.height
        end = d.textbbox((tx, ty), title, font=font("-SemiBold", 66))[2]
        d.line([(end + px(24), ty + px(42)), (x, y)], fill=INK, width=px(5))
        d.ellipse([x - px(14), y - px(14), x + px(14), y + px(14)], fill=INK, outline=BG, width=px(4))
        d.text((tx, ty), title, font=font("-SemiBold", 66), fill=INK)
        d.multiline_text((tx, ty + px(80)), note, font=font("-Regular", 50), fill=MUTED, spacing=px(12))
    d.text((margin - px(12), px(130)), "THE WETLANDS OF 1769", font=font("Display-Bold", 330), fill=INK)
    d.multiline_text((margin, px(560)), "San Diego, Kumeyaay land, about when the Spanish arrived: an approximation.\n"
                     "The bays had not been dredged or filled, and the river ran into San Diego Bay.", font=font("-Light", 84), fill=INK, spacing=px(22))
    x, y = margin, poster.height - px(290)
    for key, text in (("water", "Water"), ("flat", "Tidal flat"), ("marsh", "Marsh"), ("sand", "Beach and dune")):
        color = next(tuple(int(255 * v) for v in c) for name, _, _, c in HABITATS if name == key)
        d.rectangle([x, y, x + px(120), y + px(66)], fill=color)
        d.text((x + px(150), y + px(33)), text, font=font("-SemiBold", 56), fill=INK, anchor="lm")
        x += px(150) + d.textlength(text, font=font("-SemiBold", 56)) + px(110)
    d.line([x, y + px(33), x + px(120), y + px(33)], fill=tuple(int(255 * v) for v in FLOW_RGB), width=px(14))
    d.text((x + px(150), y + px(33)), "Streams that feed them", font=font("-SemiBold", 56), fill=INK, anchor="lm")
    d.multiline_text((margin, y + px(115)), "Shoreline: U.S. Coast Survey 1851\N{EN DASH}52, traced by SFEI, SCCWRP and CSUN. River mouth as surveyed.\n"
                     f"Other rivers: today's courses (Overture Maps). Streams: modeled from today's terrain. Heights \N{MULTIPLICATION SIGN}{EXAGGERATION:g} (Terrain Tiles).", font=font("-Regular", 42), fill=MUTED, spacing=px(12))
    return poster


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--output-dir", type=Path, default=project_root / "output" / "san_diego_1769")
    p.add_argument("--compose-only", action="store_true", help="Lay out the last render again")
    p.add_argument("--wetlands", action="store_true", help="Show each kind of wetland and the streams that feed them, with labels")
    p.add_argument("--width", type=int, default=4500)
    p.add_argument("--cell", type=float, default=9.0, help="Grid cell in metres")
    p.add_argument("--samples", type=int, default=48)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "render.png"
    if not args.compose_only:
        render(path, args.width, args.cell, args.samples, args.wetlands)
    poster = compose(path, args.wetlands)
    poster.save(args.output_dir / "san_diego_1769.png")
    print(f"Poster: {args.output_dir / 'san_diego_1769.png'} {poster.size}")


if __name__ == "__main__":
    main()

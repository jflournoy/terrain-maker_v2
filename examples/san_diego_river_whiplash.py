#!/usr/bin/env python
"""
River Whiplash: where water goes when a dry region gets a big storm, and which of it people do not
expect.

The name echoes "hydroclimate whiplash", the term of Daniel Swain and colleagues for fast swings
between very dry and very wet (https://doi.org/10.1038/s43017-024-00624-z).

Seen from over the ocean, with streets and buildings: the rivers people know, FEMA's 100-year
and 500-year flood zones, and "hidden" channels, which carry a serious flow in a 100-year storm
but are not on a named stream and lie outside FEMA's 100-year zone.

Hidden channels are modeled from the shape of the land: least-cost drainage on a 15 m grid and
the USGS regional equations for the peak flow of natural streams. They leave out storm drains
and dams. This is not a hazard map. FEMA and USGS data stop at the border, so Mexico is dimmed.

Also writes storm.png, the 100-year flows in the web viewer (--storm-dir).

Requires bpy, pyarrow and a network connection the first time. Usage:
    python examples/san_diego_river_whiplash.py
    python examples/san_diego_river_whiplash.py --compose-only
    python examples/san_diego_river_whiplash.py --storm-dir examples/web/drowned_coast
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw, ImageFilter
from pyproj import Transformer
from rasterio import Affine
from rasterio.features import rasterize
from scipy import ndimage
from shapely.geometry import shape as geojson_shape

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root / "examples"))

import san_diego_mountain_roads as roads_map  # noqa: E402
import san_diego_runoff as runoff  # noqa: E402
from poster_style import INK, MUTED, Page  # noqa: E402
from san_diego_drowned_coast import (  # noqa: E402
    BORDER, MAIN_ROADS, OVERTURE_RELEASE, TILE_CACHE, UTM_CRS)
from terrain_maker.terrain.elevation_tiles import tile_dem  # noqa: E402
from terrain_maker.terrain.hydrology.accumulation import accumulate  # noqa: E402
from terrain_maker.terrain.hydrology.conditioning import detect_ocean_mask  # noqa: E402
from terrain_maker.terrain.hydrology.drainage_tree import drainage_tree  # noqa: E402
from terrain_maker.terrain.hydrology.peak_flow import (  # noqa: E402
    CALIFORNIA_DESERT, CALIFORNIA_SOUTH_COAST, peak_flow)
from terrain_maker.terrain.map_render import (  # noqa: E402
    MapImage, ViewImage, cut_out, render_perspective, terrain_from_grid)
from terrain_maker.terrain.overture import download_overture  # noqa: E402
from terrain_maker.terrain.precipitation_downloader import annual_precip_on_grid  # noqa: E402
from terrain_maker.terrain.road_styling import road_coverage  # noqa: E402
from terrain_maker.terrain.visualization.flow_lines import flow_lines, nearest_line  # noqa: E402
from terrain_maker.terrain.water_bodies import download_flood_zones, query_arcgis_layer  # noqa: E402
from terrain_maker.terrain.web_export import write_streams  # noqa: E402

CELL_M = runoff.CELL_M
YEARS = 100
MIN_KM2 = 0.7

CITY_BBOX = (32.50, -117.30, 33.00, -116.80)
CITY_CELL_M = 15.0
DATA_DIR = project_root / "data" / "san_diego_river_whiplash"
NHD_STREAMS = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/6"
MIN_FLOW = 5.0         # m3/s in the 100-year storm
NEAR_CHANNEL_M = 30.0
MISSION_VALLEY = ((-117.215, 32.795), (-117.095, 32.752))   # its north-west and south-east corners
SEA_PAD_CELLS = (1300, 500)   # open sea added west and south, to fill the frame

LAND = LinearSegmentedColormap.from_list("land", ["#2a2422", "#3d332d", "#6b5747", "#a88f74"])
# Painted in this order: layer, color, opacity
PAINT = [("mexico", (.10, .09, .09), .6), ("roads", (.62, .55, .48), .35), ("buildings", (.66, .58, .50), .45),
         ("highways", (.80, .72, .62), .6), ("zone500", (.08, .36, .60), .9), ("zone100", (.05, .50, .90), .95),
         ("lakes", (.13, .24, .33), 1), ("known", (.80, .95, 1.), .9), ("buildings500", (.55, .85, 1.), .9),
         ("buildings100", (.95, 1., 1.), .95), ("hidden_wild", (.75, .36, .14), .7), ("hidden", (1., .42, .06), 1),
         ("buildings_hidden", (1., .88, .45), 1), ("wet_roads", (1., 1., 1.), .9), ("sea", (.012, .03, .06), 1)]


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


def city_layers():
    """The city's terrain, {layer: 0-1 cover} for PAINT, and the counts printed on the poster."""
    import pyarrow.compute as pc

    dem, tf, _ = tile_dem(CITY_BBOX, 13, UTM_CRS, CITY_CELL_M, TILE_CACHE, path=DATA_DIR / "dem_15m.tif")
    shape = dem.shape
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)

    def utm(geometry):
        return shapely.transform(geometry, lambda a: np.column_stack(to_utm.transform(a[:, 0], a[:, 1])))

    def burn(shapes):
        return rasterize(shapes, out_shape=shape, transform=tf).astype(bool)

    def distance_m(mask):
        return ndimage.distance_transform_edt(~mask) * CITY_CELL_M

    def saved(name, download):
        path = DATA_DIR / f"{name}.geojson"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(download()))
        return [f for f in json.loads(path.read_text())["features"] if f["geometry"]]

    def overture(theme, kind, columns):
        return download_overture(CITY_BBOX, theme, kind, columns, OVERTURE_RELEASE,
                                 DATA_DIR / f"{kind}_{OVERTURE_RELEASE}.parquet")

    # Streams and their 100-year flow
    sea = detect_ocean_mask(dem, 1.0, borders=("left",), min_island_cells=2000)
    dem = np.where(sea, 0, dem).astype(np.float32)
    edge = np.zeros(shape, bool)
    edge[[0, -1]] = edge[:, -1] = True
    shore = sea & ndimage.binary_dilation(~sea)
    down = drainage_tree(dem, shore | (edge & ~sea), ~sea | shore)
    cell_km2 = ~sea * (CITY_CELL_M ** 2 / 1e6)
    area = accumulate(down.flow_direction(), cell_km2)
    rain = annual_precip_on_grid(tf, shape, UTM_CRS, runoff.DATA_DIR / "rain")
    basin_rain = accumulate(down.flow_direction(), rain * cell_km2) / np.maximum(area, 1e-9)
    lines = flow_lines(down, area, 0.4, dem)
    r, c = np.divmod(lines.cell, shape[1])
    flow = peak_flow(area, YEARS, CALIFORNIA_SOUTH_COAST, basin_rain)[r, c]

    # What is mapped already
    (x0, y0), (x1, y1) = (to_utm.transform(*p) for p in BORDER)
    row, col = np.mgrid[:shape[0], :shape[1]]
    us = tf.f + (row + 0.5) * tf.e > y0 + (y1 - y0) * (tf.c + (col + 0.5) * tf.a - x0) / (x1 - x0)
    streams = [(f["properties"].get("gnis_name"), utm(geojson_shape(f["geometry"])))
               for f in saved("nhd_streams", lambda: query_arcgis_layer(NHD_STREAMS, CITY_BBOX, fields="gnis_name"))]
    named = burn([g.buffer(60) for name, g in streams if name])
    zone100 = burn([utm(geojson_shape(f["geometry"])) for f in saved(
        "zone100", lambda: download_flood_zones(CITY_BBOX))]) & ~sea
    zone500 = burn([utm(geojson_shape(f["geometry"])) for f in saved(
        "zone500", lambda: download_flood_zones(CITY_BBOX, "ZONE_SUBTY LIKE '0.2 PCT%'"))]) & ~zone100 & ~sea
    lakes = [utm(shapely.from_wkb(w["geometry"])) for w in overture(
        "base", "water", ["geometry", "subtype"]).to_pylist() if w["subtype"] in ("lake", "reservoir", "pond", "ocean")]
    lakes = burn([g for g in lakes if g.geom_type in ("Polygon", "MultiPolygon") and g.area > 2e4])

    # Hidden channels: serious flow, no name, outside the 100-year zone, clear of lakes, and long
    known = us[r, c] & (flow >= MIN_FLOW) & named[r, c]
    hidden = (us & ~zone100 & (distance_m(named) > 120) & (distance_m(lakes | sea) >= 250))[r, c] & (flow >= MIN_FLOW)
    km = np.hypot(*(lines.segments[:, 1] - lines.segments[:, 0]).T) * CITY_CELL_M / 1000
    cells = np.zeros(shape, bool)
    cells[r[hidden], c[hidden]] = True
    group = ndimage.label(ndimage.binary_dilation(cells, iterations=3))[0][r, c]
    hidden &= np.bincount(group[hidden], km[hidden], minlength=group.max() + 1)[group] > 0.8

    # Buildings
    box = overture("buildings", "building", ["id"])["bbox"]
    west, east, south, north = (pc.struct_field(box, k).to_numpy() for k in ("xmin", "xmax", "ymin", "ymax"))
    bc, br = (np.floor(v).astype(int) for v in ~tf * to_utm.transform((west + east) / 2, (south + north) / 2))
    inside = (bc >= 0) & (br >= 0) & (bc < shape[1]) & (br < shape[0])
    bc, br = bc[inside], br[inside]
    houses = np.zeros(shape, np.float32)
    np.add.at(houses, (br, bc), 1)
    urban = (ndimage.uniform_filter(houses, 13) * 169 >= 8)[r, c]
    cells[:] = False
    cells[r[hidden & urban], c[hidden & urban]] = True
    near_hidden = (distance_m(cells) <= NEAR_CHANNEL_M) & ~zone100

    # Roads, and the stretches of them in the 100-year zone that are not on a bridge
    highways, roads, wet_roads, wet_km = [], [], [], 0.0
    zone_core = ndimage.binary_erosion(zone100) & us
    table = overture("transportation", "segment", ["geometry", "class", "road_flags"])
    for road in table.to_pylist():
        if road["class"] not in MAIN_ROADS:
            continue
        line = utm(shapely.from_wkb(road["geometry"]))
        if road["class"] in ("motorway", "trunk"):
            highways.append(shapely.get_coordinates(line))
        elif road["class"] != "tertiary":
            roads.append(shapely.get_coordinates(line))
        n = max(2, int(line.length / 10))
        at = np.linspace(0, 1, n)
        xy = shapely.get_coordinates(shapely.line_interpolate_point(line, at, normalized=True))
        cc, rr = (np.floor(v).astype(int) for v in ~tf * xy.T)
        wet = (cc >= 0) & (rr >= 0) & (cc < shape[1]) & (rr < shape[0])
        wet[wet] = zone_core[rr[wet], cc[wet]]
        for flag in road["road_flags"] or []:
            if {"is_bridge", "is_tunnel"} & set(flag["values"]):
                start, end = flag["between"] or (0, 1)
                wet &= (at < start) | (at > end)
        wet_km += wet.sum() * line.length / (n - 1) / 1000
        wet_roads += [xy[run] for run in np.split(np.arange(n), np.flatnonzero(np.diff(wet)) + 1)
                      if wet[run[0]] and len(run) > 3]

    def cover(paths, widths):
        return road_coverage(paths, widths, tf, shape, supersample=2)

    paths = np.stack(tf * (lines.segments[..., 0], lines.segments[..., 1]), axis=-1)
    width = 34 * np.maximum(flow, MIN_FLOW) ** 0.28
    known &= ~lakes[r, c]
    building = houses > 0
    layers = {
        "mexico": ~us & ~sea, "zone500": zone500 & us, "zone100": zone100 & us, "lakes": lakes & ~sea, "sea": sea,
        "roads": cover(roads, [24.0] * len(roads)), "highways": cover(highways, [45.0] * len(highways)),
        "wet_roads": cover(wet_roads, [50.0] * len(wet_roads)),
        "known": cover(list(paths[known]), [75.0] * known.sum()),
        "hidden": cover(list(paths[hidden & urban]), width[hidden & urban]),
        "hidden_wild": cover(list(paths[hidden & ~urban]), 0.6 * width[hidden & ~urban]),
        "buildings100": building & zone100, "buildings500": building & zone500, "buildings_hidden": building & near_hidden,
        "buildings": building & ~zone100 & ~zone500 & ~near_hidden}
    here = us[br, bc]
    (w, n), (e, s) = (~tf * to_utm.transform(*p) for p in MISSION_VALLEY)
    valley = (bc > w) & (bc < e) & (br > n) & (br < s)
    counts = {"zone100": zone100[br, bc] & here, "zone500": zone500[br, bc] & here,
              "hidden": (near_hidden & ~zone500)[br, bc] & here}
    counts = {k: int(v.sum()) for k, v in counts.items()} | {
        "wet_road_km": round(wet_km), "hidden_km": round(km[hidden & urban].sum()),
        "valley100": int((zone100[br, bc] & valley).sum()), "valley500": int((zone500[br, bc] & valley).sum())}
    return dem, tf, {k: v.astype(np.float32) for k, v in layers.items()}, counts


def city_terrain(dem, tf, layers, target_vertices):
    """The terrain to render, with extra sea west and south of the data."""
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    # Ships or tall buildings at the North Island naval base stand up as spikes
    (w, n), (e, s) = (~tf * to_utm.transform(*p) for p in ((-117.225, 32.722), (-117.165, 32.685)))
    dem = dem.copy()
    base = dem[int(n):int(s), int(w):int(e)]
    np.minimum(base, 8, out=base)
    west, south = SEA_PAD_CELLS

    def pad(grid, fill_west):
        grid = np.pad(grid, ((0, south), (west, 0)), mode="edge")
        grid[:, :west] = fill_west
        return grid

    dem = pad(dem, 0)
    layers = {k: pad(v, k == "sea") for k, v in layers.items()}
    for name, grid in layers.items():
        if name not in ("sea", "mexico"):
            grid[-south:] = 0
    names = list(layers)

    def colors(dem_scaled, *covers):
        cover = dict(zip(names, covers))
        rgb = LAND(np.clip(dem_scaled / roads_map.ELEV_SCALE / 1000, 0, 1) ** 0.7)[..., :3]
        for name, color, opacity in PAINT:
            part = (np.clip(cover[name], 0, 1) * opacity)[..., None]
            rgb = rgb * (1 - part) + np.array(color) * part
        return (rgb * 255).astype(np.uint8)

    return terrain_from_grid(dem, tf * Affine.translation(-west, 0), UTM_CRS, colors, layers,
                             target_vertices=target_vertices, elevation_scale=roads_map.ELEV_SCALE)


def glow(image, px):
    """Let bright, saturated water spill light on what is around it."""
    rgb = np.asarray(image).astype(np.float32) / 255
    bright = np.clip((rgb.max(2) - rgb.min(2) - 0.45) / 0.3, 0, 1)[..., None] * rgb
    source = Image.fromarray((bright * 255).astype(np.uint8))
    halo = sum(0.45 / 255 * np.asarray(source.filter(ImageFilter.GaussianBlur(r * px))).astype(np.float32)
               for r in (9, 34))
    return Image.fromarray((255 * (1 - (1 - rgb) * (1 - np.clip(halo, 0, 1)))).astype(np.uint8))

# (text, line below, lat, lon, height in m, offset of the text in 1/4200ths of the width, anchor, size)
STREAMS = [("San Diego River", "Spills across Mission Valley: about\n{valley100:,} buildings in its 100-year zone,\n"
            "{valley500:,} more in its 500-year zone", 32.7713, -117.1510, 10, (230, 30), "ls", 54),
           ("Tijuana River", None, 32.5500, -117.0850, 5, (-330, 60), "rs", 46),
           ("El Cajon", None, 32.797, -116.962, 130, (250, -190), "ls", 54),
           ("Los Peñasquitos Creek", None, 32.9367, -117.1513, 60, (-70, -240), "ls", 46),
           ("Sweetwater River", None, 32.6582, -117.0453, 20, (190, -60), "ls", 46),
           ("Chollas Creek", None, 32.7211, -117.1008, 30, (-130, -190), "rs", 46),
           ("Rose Creek", None, 32.8325, -117.2303, 20, (-20, 215), "ms", 46)]
PLACES = [("Mission Bay", 32.780, -117.232), ("San Diego Bay", 32.672, -117.150), ("Coronado", 32.683, -117.180),
          ("Downtown", 32.716, -117.160), ("La Jolla", 32.846, -117.262), ("Pacific Ocean", 32.790, -117.285)]


def compose(render, view, counts):
    """Title above the render, stream and place names on it, and the legend with its counts below."""
    counts = {name: int(float(f"{n:.2g}")) for name, n in counts.items()}
    ground, (left, up) = cut_out(render)
    k = render.width / 4200
    image = glow(render, k).crop((left, up, left + ground.width, up + ground.height))
    # The far mountains are cut off by the frame, so they fade into the paper
    alpha = np.asarray(ground.getchannel("A")).astype(np.float32)
    fade = round(330 * k)
    alpha[:fade] *= (np.linspace(0, 1, fade) ** 1.2)[:, None]
    image.putalpha(Image.fromarray(alpha.astype(np.uint8)))
    subtitle = ("In a dry region, many streams sit empty most of the year.\n"
                "Then one big storm fills them, and the ground around them.")
    page = Page.around(image.width, image.height, subtitle)
    top, margin, px, d = page.top, page.margin, page.px, page.draw
    page.image.paste(image, (margin, top), image)
    page.heading("River Whiplash")

    light, note_rgb, place_rgb = (247, 243, 235), (220, 230, 242), (184, 191, 201)
    labels, shadow = [], Image.new("L", page.image.size)
    marks = Image.new("RGBA", page.image.size)
    dark, thin = ImageDraw.Draw(shadow), ImageDraw.Draw(marks)
    move = (margin - left, top - up)
    for name, note, lat, lon, height, (dx, dy), anchor, size in STREAMS:
        x, y = view.lonlat(lon, lat, height * roads_map.ELEV_SCALE) + move
        at = (x + dx * k, y + dy * k)
        side = {"l": 10, "r": -10, "m": 0}[anchor[0]]
        thin.line([x, y, at[0] + side * k, at[1] + (18 if dy < 0 else -size) * k], fill=(*light, 120), width=px(0.9))
        thin.ellipse([x - px(2), y - px(2), x + px(2), y + px(2)], fill=(*light, 220))
        labels.append((name, at, page.font(size / 3, 600), light, anchor))
        if note:
            labels.append((note.format(**counts), (at[0], at[1] + px(4)), page.font(13, 500), note_rgb, "la"))
    for name, lat, lon in PLACES:
        labels.append((name, tuple(view.lonlat(lon, lat, 0) + move), page.font(13.5, 500, italic=True), place_rgb, "mm"))
    for text, at, face, _, anchor in labels:
        dark.text(at, text, font=face, fill=172, anchor=anchor, stroke_width=px(2.6))
    page.image.paste((8, 8, 10), mask=shadow.filter(ImageFilter.GaussianBlur(px(3))))
    page.image.paste(marks, mask=marks)
    for text, at, face, color, anchor in labels:
        d.text(at, text, font=face, fill=color, anchor=anchor)

    y = page.bottom + px(20)
    legend = [((142, 205, 232), "Known rivers", "Named creeks and rivers on\nthe national stream map"),
              ((70, 150, 240), f"{counts['zone100']:,} buildings", "in FEMA's 100-year flood zone:\na 1-in-100 chance every year"),
              ((42, 92, 150), f"{counts['zone500']:,} more", "only in the 500-year zone:\na 1-in-500 chance every year"),
              ((255, 122, 40), f"{counts['hidden']:,} more", "outside both zones, but within\n30 m of a hidden storm channel")]
    for i, (color, head, text) in enumerate(legend):
        x = margin + i * (page.image.width - 2 * margin) // 4
        d.rounded_rectangle([x, y, x + px(34), y + px(4)], px(2), fill=color)
        d.text((x, y + px(28)), head, font=page.font(23, 500), fill=INK, anchor="ls")
        d.text((x, y + px(36)), text, font=page.font(13.5), fill=MUTED, spacing=px(3))
    d.text((margin, y + px(81)), f"White on roads: {counts['wet_road_km']} km of main road crosses the 100-year zone at "
           "ground level.", font=page.font(13.5), fill=INK)
    return page.finish(y + px(106), "Orange channels are modeled from the shape of the land: at least 5 m³/s in a 100-year flood, "
               "not on a named stream. The model leaves out storm drains, so this is not a hazard map. Counts cover the US side of "
               "32.50–33.00° N, 117.30–116.80° W. Heights ×4. Data: FEMA NFHL, USGS NHD and peak-flow equations, PRISM, WorldClim, "
               "Overture Maps, Terrain Tiles. The title echoes “hydroclimate whiplash”, climate scientist Daniel Swain's term for "
               "fast swings between very dry and very wet (Swain et al. 2025).")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--output-dir", type=Path, default=project_root / "output" / "san_diego_river_whiplash")
    p.add_argument("--compose-only", action="store_true", help="Redraw the lettering on the last render")
    p.add_argument("--storm-dir", type=Path, help="Only write storm.png for the web viewer whose "
                   "heightmap is in this folder")
    p.add_argument("--width", type=int, default=4200)
    p.add_argument("--height", type=int, default=3080)
    p.add_argument("--target-vertices", type=float, default=9e6)
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--exaggeration", type=float, default=4.0, help="Heights relative to distances")
    p.add_argument("--look-at", type=float, nargs=2, default=(32.772, -117.075), metavar=("LAT", "LON"))
    p.add_argument("--heading", type=float, default=50.0)
    p.add_argument("--pitch", type=float, default=44.0)
    p.add_argument("--distance-km", type=float, default=88.0)
    p.add_argument("--focal-length", type=float, default=70.0)
    p.add_argument("--sun-elevation", type=float, default=30.0)
    p.add_argument("--sun-azimuth", type=float, default=330.0)
    p.add_argument("--sun-intensity", type=float, default=0.13)
    p.add_argument("--sky-strength", type=float, default=0.24)
    args = p.parse_args()
    if args.storm_dir is not None:
        export_storm(args.storm_dir)
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)

    render = args.output_dir / "river_whiplash_render.png"
    counted = args.output_dir / "counts.json"
    if args.compose_only:
        view, counts = ViewImage.load(render.with_suffix(".view.json")), json.loads(counted.read_text())
    else:
        dem, tf, layers, counts = city_layers()
        print(f"  {counts}")
        counted.write_text(json.dumps(counts))
        terrain = city_terrain(dem, tf, layers, int(args.target_vertices))
        x, y = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True).transform(*args.look_at[::-1])
        cell_m = abs(terrain.data_layers["dem"]["transformed_transform"].a)
        args.height_scale = args.exaggeration / (cell_m * 100 * roads_map.ELEV_SCALE)
        view = render_perspective(terrain, render, args.width, args.height, look_at=(x, y), heading=args.heading,
                                  pitch=args.pitch, distance=args.distance_km * 1000,
                                  focal_length=args.focal_length, **roads_map.light(args))
    poster = compose(Image.open(render).convert("RGB"), view, counts)
    out = args.output_dir / "san_diego_river_whiplash.png"
    poster.save(out)
    print(f"Map: {out} {poster.size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

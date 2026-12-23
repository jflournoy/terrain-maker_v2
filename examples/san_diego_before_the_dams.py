#!/usr/bin/env python
"""
San Diego, 1769, along the coast: the land before the dams, the fill and the streets.

The valleys under today's reservoirs are rebuilt from the contours of surveys of 1901-03, made before
most of the dams. The bays, marshes and the river's mouth are those of the 1851-52 survey, as in
san_diego_1769.py, over the seafloor of today's sonar surveys, and the grading of today's streets is smoothed away. Faint outlines show where
today's reservoirs and filled shore are.

Requires bpy, pyogrio and a network connection the first time. Usage:
    python examples/san_diego_before_the_dams.py
    python examples/san_diego_before_the_dams.py --width 1700 --cell 28 --samples 8
    python examples/san_diego_before_the_dams.py --compose-only
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
import requests
import shapely
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy import ndimage

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from san_diego_1769 import (  # noqa: E402
    BG, DATA_DIR, HABITATS, INK, MUTED, RIVER_OPACITY, habitat_layers, plain, river_mouth, streams)
from san_diego_1904 import DATA_DIR as SCAN_DIR, SCANS  # noqa: E402
from san_diego_drowned_coast import OVERTURE_RELEASE, TILE_CACHE, UTM_CRS, _font, topobathy_grid  # noqa: E402
from terrain_maker.terrain.elevation_tiles import tile_dem  # noqa: E402
from terrain_maker.terrain.hydrology.drained_lakes import drain_lake  # noqa: E402
from terrain_maker.terrain.map_render import render_perspective, terrain_from_grid  # noqa: E402
from terrain_maker.terrain.overture import download_overture  # noqa: E402
from terrain_maker.terrain.road_styling import road_coverage  # noqa: E402
from terrain_maker.terrain.scanned_maps import Sheet, contour_ink, load_sheets, paper_color, water_ink  # noqa: E402

VIEW = (32.535, -117.50, 32.985, -116.945)   # the border to San Dieguito Lagoon, and the canyons offshore
DATA_BOX = (32.53, -117.46, 33.08, -116.45)   # what is downloaded: rivers and reservoirs reach past the view
ELEV_SCALE = 1e-4
EXAGGERATION = 3.0
HEADING, PITCH = 0.0, 56.0
LAND_TOP_M = 620.0
SEA_DEEP_M, SEA_FAR = 1150.0, 0.13   # the depth and place in mako of the darkest water
# Where jetties, dredging and a sewer outfall have changed the floor, and over what distance (m) it is
# smoothed there: south, west, north, east
BUILT_ON = {(32.615, -117.250, 32.690, -117.185): 700, (32.745, -117.285, 32.770, -117.245): 700,
            (32.659, -117.332, 32.683, -117.258): 220}
NOISE_BELOW_M = 750.0            # the deepest floor is speckled by the sonar, and is smoothed
BAY_HALF_M, BAY_DEEP_M = 2600.0, 9.0  # water with no open circle this wide is bay, this deep at the most
RIVER_M = 60.0
RESERVOIR_KM2 = 0.1              # smaller ones are left as they are
TIDAL_BELOW_M = 10.0            # nothing the tide reached is under ground higher than this
FILL_ABOVE_M = 2.3               # old water and marsh higher than any tide is taken as filled
STREET_REACH_M, GRADING_M = 120.0, 90.0   # ground this near streets is smoothed over this distance
STREET_KINDS = ("motorway", "trunk", "primary", "secondary", "tertiary", "residential", "living_street", "unclassified")
STREAM_OPACITY = 0.45
TRACE_RGB, TRACE_OPACITY, VEIL_OPACITY = np.array([1.0, .97, .88]), 0.45, 0.06
# Surveys from before most dams: frame, and the shift (east, north, m) that fits them to today's ground
SURVEYS = {
    "CA_Elcajon_297402_1903_62500_geo.tif": ((32.75, -117.00, 33.00, -116.75), (137.0, 152.0)),
    "CA_La Jolla_297910_1903_62500_geo.tif": ((32.75, -117.25, 33.00, -117.00), (185.0, 189.0)),
    "CA_Escondido_297427_1901_62500_geo.tif": ((33.00, -117.25, 33.25, -117.00), (160.0, 170.0)),
    "CA_Cuyamaca_299308_1903_125000_geo.tif": ((32.50, -117.00, 33.00, -116.50), (132.0, 169.0)),
}


def overture(theme, kind, columns, name):
    return download_overture(DATA_BOX, theme, kind, columns, OVERTURE_RELEASE, DATA_DIR / f"{name}_wide_{OVERTURE_RELEASE}.parquet")


def to_grid(geometry):
    move = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    return shapely.transform(geometry, lambda a: np.column_stack(move.transform(*a.T)))


def water_today(tf, shape):
    """Masks of all water today and of the named reservoirs, and the rivers as (name, line)."""
    water, lakes, lines = [], [], []
    for row in overture("base", "water", ["geometry", "subtype", "class", "names"], "water").to_pylist():
        name, body = (row["names"] or {}).get("primary"), to_grid(shapely.from_wkb(row["geometry"]))
        if "Polygon" in body.geom_type:
            water.append(body)
            if name and row["subtype"] in ("reservoir", "lake") and row["class"] != "basin" and body.area > RESERVOIR_KM2 * 1e6:
                lakes.append(body)
        elif "Line" in body.geom_type and row["subtype"] == "river":
            lines.append((name, body))
    if not lakes or not lines:
        raise RuntimeError(f"Overture {OVERTURE_RELEASE} has no reservoirs or no rivers here")
    return *(rasterize(s, out_shape=shape, transform=tf).astype(bool) for s in (water, lakes)), lines


def survey_ink(tf, shape, lon, lat):
    """Contour and river ink on a grid, from the survey sheet that covers a place; None where there is none."""
    for name, ((south, west, north, east), (dx, dy)) in SURVEYS.items():
        if south <= lat < north and west <= lon < east:
            path = SCAN_DIR / name.replace(" ", "")
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                response = requests.get(SCANS + name.replace(" ", "%20"), timeout=120)
                response.raise_for_status()
                path.write_bytes(response.content)
            rgb = load_sheets([Sheet(str(path), (south, west, north, east))], tf, shape, UTM_CRS,
                              (np.full(shape, dx), np.full(shape, dy)))
            paper = paper_color(rgb)
            return 3 * contour_ink(rgb, paper), 3 * water_ink(rgb, paper)
    return None


def without_dams(dem, lakes, tf, pad_m=1800.0):
    """The ground with its valleys back, and their river beds as UTM lines."""
    out, beds, cell = dem.copy(), [], tf.a
    bodies, _ = ndimage.label(lakes, np.ones((3, 3)))
    to_lonlat = Transformer.from_crs(UTM_CRS, "EPSG:4326", always_xy=True)
    pad = round(pad_m / cell)
    for k, (rows, cols) in enumerate(ndimage.find_objects(bodies), 1):
        if (bodies[rows, cols] == k).sum() * cell ** 2 < RESERVOIR_KM2 * 1e6 / 2:
            continue
        rows, cols = (slice(max(0, s.start - pad), min(n, s.stop + pad)) for s, n in zip((rows, cols), dem.shape))
        lake, part_tf = bodies[rows, cols] == k, tf * tf.translation(cols.start, rows.start)
        r, c = ndimage.center_of_mass(lake)
        lon, lat = to_lonlat.transform(*(part_tf * (c, r)))
        ink = survey_ink(part_tf, lake.shape, lon, lat)
        try:
            valley = drain_lake(out[rows, cols], lake, cell, *(ink or (None, None)))
        except ValueError as error:
            print(f"Left as it is: the lake at {lat:.3f}, {lon:.3f}. {error}")
            continue
        out[rows, cols] = valley.dem
        beds += [np.column_stack(part_tf * (bed[:, 1] + .5, bed[:, 0] + .5)) for bed in valley.beds if len(bed) > 3]
        print(f"Drained {lat:.3f}, {lon:.3f}: {valley.level - valley.foot:.0f} m deep, {'from the survey' if ink else 'no survey'}")
    return out, beds


def depths(water, tf):
    """Depth of the water (m): the surveyed floor of the ocean, and a gentle bowl in the bays.

    The bays of today are dredged, so their surveyed floor says little about 1769.
    """
    floor = np.full(water.shape, np.nan, np.float32)
    with rasterio.open(topobathy_grid()) as src:
        reproject(rasterio.band(src, 1), floor, dst_transform=tf, dst_crs=UTM_CRS, dst_nodata=np.nan, resampling=Resampling.bilinear)
    if np.isnan(floor[water]).any():
        raise RuntimeError(f"The seafloor grid leaves {np.isnan(floor[water]).sum()} cells of water empty")
    def smooth(sigma_m):
        # From the water alone, so that the shore does not pull the floor up
        part = ndimage.gaussian_filter(water.astype(np.float32), sigma_m / tf.a)
        return ndimage.gaussian_filter(np.where(water, floor, 0), sigma_m / tf.a) / np.maximum(part, 1e-3)

    move = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    floor = np.nan_to_num(floor)
    for (south, west, north, east), sigma_m in BUILT_ON.items():
        box = shapely.box(*move.transform(west, south), *move.transform(east, north))
        part = ndimage.gaussian_filter(rasterize([box], out_shape=water.shape, transform=tf).astype(np.float32), 250 / tf.a)
        floor = floor * (1 - part) + smooth(sigma_m) * part
    deep = np.clip((-smooth(300) - NOISE_BELOW_M) / 150, 0, 1)
    floor = floor * (1 - deep) + smooth(300) * deep
    shore = ndimage.distance_transform_edt(np.pad(water, 1, mode="edge")).astype(np.float32)[1:-1, 1:-1] * tf.a
    ocean = ndimage.distance_transform_edt(shore < BAY_HALF_M) * tf.a <= BAY_HALF_M
    bay = BAY_DEEP_M * np.clip(shore / 600, 0, 1) ** 0.7
    ocean = ndimage.gaussian_filter(ocean.astype(np.float32), 200 / tf.a)
    return np.where(water, np.maximum(ocean * -floor + (1 - ocean) * bay, 0.3), 0).astype(np.float32)


def near_streets(tf, shape):
    """How built-up the ground is, 0-1."""
    table = overture("transportation", "segment", ["geometry", "subtype", "class"], "streets")
    kinds, shapes = np.array(table["class"].to_pylist(), dtype=object), table["geometry"].to_pylist()
    lines = to_grid(shapely.from_wkb([shapes[i] for i in np.flatnonzero(np.isin(kinds, STREET_KINDS))]))
    mask = rasterize(list(lines), out_shape=shape, transform=tf).astype(np.float32)
    return np.clip(3 * ndimage.gaussian_filter(mask, STREET_REACH_M / tf.a), 0, 1)


def render(path, width, cell, samples):
    dem, tf, _ = tile_dem(VIEW, 14 if cell < 16 else 13, UTM_CRS, cell, TILE_CACHE, path=DATA_DIR / f"dem_shore_{cell:g}m.tif")
    dem = np.nan_to_num(dem)
    masks, channels, mouth = habitat_layers(tf, dem.shape)
    water, lakes, river_lines = water_today(tf, dem.shape)
    old_wet = masks["water"] | masks["flat"] | masks["marsh"]
    filled = ndimage.binary_opening(old_wet & ~water & (dem > FILL_ABOVE_M), iterations=max(1, round(40 / cell)))
    ground, beds = without_dams(dem, lakes, tf)
    built = near_streets(tf, dem.shape)
    ground = ground * (1 - built) + ndimage.gaussian_filter(ground, GRADING_M / cell) * built
    # Outside the survey's shapes, whatever is at sea level and joins its open water is sea
    low, _ = ndimage.label((dem <= 0.5) | masks["water"])
    sea = np.isin(low, np.unique(low[masks["water"]])) & (low > 0)
    masks["water"] |= sea & ~(masks["flat"] | masks["marsh"] | masks["sand"])
    ground = np.maximum(ground, 1.0)
    # Creeks drawn up the hillsides keep the height of the ground. Bays and marshes do not: what is high there was built
    level = (dem < TIDAL_BELOW_M) | ndimage.binary_opening(np.logical_or.reduce(list(masks.values())), iterations=max(1, round(60 / cell)))
    for key, _, height, _ in HABITATS:
        here = masks[key] & level
        ground[here] = np.minimum(ground[here], 4.0) if height is None else height
    wet = np.logical_or.reduce([masks[k] for k in ("water", "flat", "marsh", "sand")])

    # The San Diego River turned to its own mouth; the beds of the valleys replace lines across the lakes
    mouth = river_mouth(mouth, masks, channels, tf)
    lake_cover = shapely.union_all([shapely.LineString(bed).buffer(400) for bed in beds])
    lines = [mouth, *beds]
    for name, line in river_lines:
        if name == "San Diego River":
            line = shapely.intersection(line, shapely.box(mouth[0][0], 0, 1e7, 1e7))
        line = shapely.difference(line, lake_cover)
        lines += [shapely.get_coordinates(part) for part in getattr(line, "geoms", [line]) if part.length > 0]
    river_cover = road_coverage(lines, [max(RIVER_M, 1.3 * cell)] * len(lines), tf, dem.shape).astype(np.float32)

    depth = depths(masks["water"], tf)
    # Creeks narrower than the grid come out as loose cells. They are joined up, except under the river's own line
    joined = ndimage.binary_closing(np.pad(masks["channel"], 2), np.ones((3, 3)), iterations=2)[2:-2, 2:-2]
    broad = ndimage.binary_opening(masks["channel"], np.ones((3, 3)))
    masks["channel"] = np.where(river_cover > 0, broad, masks["channel"] | joined & ~masks["water"])
    wet |= (river_cover > 0) & ~masks["channel"] & ndimage.binary_dilation(wet, iterations=2)
    ground[(river_cover > 0) & wet & level & ~masks["water"] & ~masks["channel"]] = 0.4   # and those cells left dents in the bed
    layers = {key: ndimage.gaussian_filter(mask.astype(np.float32), 0.7) for key, mask in masks.items()}
    layers["flow"] = np.maximum(STREAM_OPACITY * streams(ground, wet, river_cover, tf), .8 * RIVER_OPACITY * river_cover * ~wet).astype(np.float32)
    layers["rivers"] = river_cover * wet
    layers["lines"] = road_coverage(channels, [max(14.0, 1.1 * cell)] * len(channels), tf, dem.shape).astype(np.float32)
    layers["far"] = np.clip(depth / SEA_DEEP_M, 0, 1)
    gone = lakes | filled
    edge = ndimage.gaussian_filter(gone.astype(np.float32), 1.0)
    layers["trace"] = np.clip(4 * edge * (1 - edge), 0, 1) ** 2 * TRACE_OPACITY
    layers["veil"] = VEIL_OPACITY * edge

    def colors(z, water, flat, marsh, sand, channel, flow, rivers, lines, far, trace, veil):
        out = plain(z, lines, rivers, flow, far, land_top_m=LAND_TOP_M, sea_far=SEA_FAR, water=water, flat=flat, marsh=marsh, sand=sand, channel=channel) / 255
        part = np.clip(np.maximum(trace, veil), 0, 1)[..., None]
        return (np.clip(out * (1 - part) + TRACE_RGB * part, 0, 1) * 255).astype(np.uint8)

    ground = np.where(masks["water"] & level, np.minimum(ground, -depth), ground)
    terrain = terrain_from_grid(ground.astype(np.float32), tf, UTM_CRS, colors, layers, target_vertices=int(1.05 * dem.size),
                                elevation_scale=ELEV_SCALE)
    center = tf * (dem.shape[1] / 2, dem.shape[0] / 2)
    return render_perspective(terrain, path, width, round(width * .95), look_at=center, heading=HEADING, pitch=PITCH,
                              distance=2.3 * dem.shape[1] * cell, focal_length=74,
                              height_scale=EXAGGERATION / (cell * 100 * ELEV_SCALE), samples=samples,
                              sun_elevation=34, sun_azimuth=305, sun_intensity=.10, sky_strength=.16, boundary_extension=True)


def compose(path):
    image = Image.open(path).convert("RGB")
    solid = np.asarray(image).max(axis=2) > 8
    rows, cols = np.flatnonzero(solid.any(axis=1)), np.flatnonzero(solid.any(axis=0))
    top, left = rows[0], cols[0]
    box = (left, top, cols[-1] + 1, rows[-1] + 1)
    image, mask = image.crop(box), Image.fromarray(solid).crop(box)
    k = image.width / 4200          # laid out on a page 4400 wide

    def px(v):
        return round(v * k)

    margin, head, foot = px(100), px(560), px(260)
    poster = Image.new("RGB", (image.width + 2 * margin, head + image.height + foot), BG)
    poster.paste(image, (margin, head), mask)
    d = ImageDraw.Draw(poster)
    d.text((margin - px(12), px(90)), "SAN DIEGO, 1769", font=_font("InterDisplay-Bold.otf", px(330)), fill=INK)
    d.multiline_text((margin, poster.height - px(195)), "An approximation. Faint outlines show where today's reservoirs and filled shore are.\n"
                     "Valleys: USGS surveys of 1901\N{EN DASH}03. Shore: U.S. Coast Survey 1851\N{EN DASH}52 (SFEI, SCCWRP, CSUN). Seafloor: USGS CoNED, today's. Also Overture Maps, Terrain Tiles. "
                     f"Heights \N{MULTIPLICATION SIGN}{EXAGGERATION:g}.", font=_font("Inter-Regular.otf", px(44)), fill=MUTED, spacing=px(16))
    return poster


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--output-dir", type=Path, default=project_root / "output" / "san_diego_before_the_dams")
    p.add_argument("--compose-only", action="store_true", help="Lay out the last render again")
    p.add_argument("--width", type=int, default=5000)
    p.add_argument("--cell", type=float, default=17.0, help="Grid cell in metres")
    p.add_argument("--samples", type=int, default=48)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "render.png"
    if not args.compose_only:
        render(path, args.width, args.cell, args.samples)
    poster = compose(path)
    poster.save(args.output_dir / "san_diego_before_the_dams.png")
    print(f"Poster: {args.output_dir / 'san_diego_before_the_dams.png'} {poster.size}")


if __name__ == "__main__":
    main()

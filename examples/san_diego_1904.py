"""
San Diego, 1904: the government survey of 1901-02, laid over today's ground.

Four USGS sheets surveyed in 1901-02 (La Jolla, El Cajon and Cuyamaca, editions of 1903, and San
Diego, edition of June 1904 as reprinted in May 1908) are moved into place by matching their contours
to a modern DEM, joined, and draped on that DEM. --made picks how land that was water or marsh in 1904
is shown.

Usage:
    python examples/san_diego_1904.py
    python examples/san_diego_1904.py --width 1200 --cell 20 --samples 8
    python examples/san_diego_1904.py --compose-only
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import requests
import shapely
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from scipy import ndimage

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from san_diego_drowned_coast import OVERTURE_RELEASE, TILE_CACHE, UTM_CRS, _font  # noqa: E402
from terrain_maker.terrain.elevation_tiles import tile_dem  # noqa: E402
from terrain_maker.terrain.map_render import ViewImage, render_perspective, terrain_from_grid  # noqa: E402
from terrain_maker.terrain.overture import download_overture  # noqa: E402
from terrain_maker.terrain.scanned_maps import (  # noqa: E402
    Sheet, Shifts, contour_ink, fit_shift, follow_line, load_sheets, mapped_water, measure_shifts, paper_color, water_ink)

DATA_DIR = project_root / "data" / "san_diego_1904"
SCANS = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Maps/HistoricalTopo/GeoTIFF/CA/"
# Early printings: later ones of the same edition add streets and buildings from 1930
# The frames are at 117.25 W, but the surveyors drew the coast on past them, to the edge of the paper
# Sheets that share a survey net are moved together. Later groups cover earlier ones where they overlap
SHEETS = [{"CA_Cuyamaca_299308_1903_125000_geo.tif": (32.50, -117.00, 32.80, -116.70)},
          {"CA_Elcajon_297402_1903_62500_geo.tif": (32.75, -117.00, 33.00, -116.75)},
          {"CA_La Jolla_297910_1903_62500_geo.tif": (32.75, -117.2885, 33.00, -117.00),
           "CA_San Diego_298878_1904_62500_geo.tif": (32.50, -117.2875, 32.75, -117.00)}]
COAST = 2                                     # the group with the bays
STAIN_M = 5000.0                              # width of the yellowed edges of the sheets
SEAM_M = 150.0                                # gaps between moved sheets up to this wide are closed
BBOX = (32.50, -117.38, 32.96, -116.74)       # everything the sheets need for matching
VIEW = (32.538, -117.338, 32.925, -116.778)   # what is drawn: the border to Miramar, the ocean to El Capitan
FRAME_WEST = -117.249
TIDE_M = 2.3
BORDER = 32.545                 # the paper is blank south of here, and the coast stops
PAPER_EDGE_M = 500.0         # the scans fade into open ocean over this distance
MATCH_CELL_M = 8.0
ELEV_SCALE = 1e-4
EXAGGERATION = 3.0
PAPER_RGB = np.array([.975, .885, .690])
# Tints multiply the paper. Water today, and water or marsh that is land today, by style
TINTS = {"ghost": ((.42, .66, .76), (.80, .92, .95)),
         "hatch": ((.60, .78, .83), (.88, .93, .92)),
         "line": ((.56, .77, .84), (.56, .77, .84))}
# Subtle color by height: tints that multiply the paper, at these heights (m)
HEIGHTS_M = (0.0, 120.0, 350.0, 900.0)
HEIGHT_TINTS = np.array([(.86, .95, .88), (.95, .98, .88), (1.0, .96, .86), (1.0, .87, .81)])
LINE_RGB = np.array([.13, .10, .12])
SHORE_OPACITY = 0.6              # today's shore, over the old water
# Open water in 1904: the ocean, San Diego Bay (three places), False Bay on both sides of Crown Point,
# and Spanish Bight
WATER_SEEDS = [(32.655, -117.20), (32.72, -117.205), (32.7279, -117.1859), (32.6782, -117.1346),
               (32.7863, -117.2219), (32.7862, -117.2436), (32.6965, -117.1935)]
HERE = (32.71095, -117.16632)    # 500 W Harbor Drive, where the map hangs: a thin glowing pin
LIGHT_RGB, PIN_LENGTH, PIN_LEAN, PIN_WIDTH, PIN_HEAD = (255, 252, 240), 165.0, 24.0, 2.6, 7.0   # lean in degrees
HEADING, PITCH = 0.0, 56.0
BG, INK, MUTED = (12, 11, 14), (240, 232, 214), (172, 164, 148)
# The road from the city by the mission and Murphy Canyon to Poway, which US 395 came to follow in the 1930s
POWAY_ROAD = [
    (32.94872, -117.06245), (32.92789, -117.05396), (32.91648, -117.05137), (32.89663, -117.05865),
    (32.85095, -117.10799), (32.82167, -117.11853), (32.79737, -117.11321), (32.78645, -117.11320),
    (32.77991, -117.10109), (32.77238, -117.09662), (32.77040, -117.09028), (32.76762, -117.08440),
    (32.76217, -117.08263), (32.75840, -117.08028), (32.75601, -117.09167), (32.75520, -117.10494),
    (32.75519, -117.11844), (32.75518, -117.13371), (32.74871, -117.14897), (32.72738, -117.14658),
    (32.71993, -117.14774),
]
ROAD_RGB, ROAD_M, ROAD_OPACITY = np.array([92, 24, 26]) / 255, 62.0, 0.82


def sheets():
    """The scans by group, downloaded once."""
    def fetch(name, bounds):
        path = DATA_DIR / name.replace(" ", "")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            response = requests.get(SCANS + name.replace(" ", "%20"), timeout=120)
            response.raise_for_status()
            path.write_bytes(response.content)
        return Sheet(str(path), bounds)

    return [[fetch(*item) for item in group.items()] for group in SHEETS]


def part_of(tf, shape, bounds, pad_m=600.0):
    """The rows and columns of a grid that hold (south, west, north, east) degrees, and their transform."""
    south, west, north, east = bounds
    x, y = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True).transform([west, east, west, east], [south, south, north, north])
    (c0, r0), (c1, r1) = ~tf * (min(x) - pad_m, max(y) + pad_m), ~tf * (max(x) + pad_m, min(y) - pad_m)
    rows, cols = slice(max(0, int(r0)), min(shape[0], int(r1))), slice(max(0, int(c0)), min(shape[1], int(c1)))
    return rows, cols, tf * Affine.translation(cols.start, rows.start)


def bounds_of(group):
    south, west, north, east = np.array([sheet.bounds for sheet in group]).T
    return south.min(), west.min(), north.max(), east.max()


def load_survey(groups, shifts, tf, shape):
    """The groups, each moved by its own shifts and joined, as RGB; NaN where none reaches."""
    out = np.full((*shape, 3), np.nan, np.float32)
    for group, found in zip(groups, shifts):
        rows, cols, part_tf = part_of(tf, shape, bounds_of(group))
        size = (rows.stop - rows.start, cols.stop - cols.start)
        rgb = load_sheets(group, part_tf, size, UTM_CRS, fit_shift(found, part_tf, size)[0])
        paper = paper_color(rgb, cells=round(3200 / tf.a))
        # The sheets are yellowed along their edges: follow the paper more closely there
        inner = ndimage.distance_transform_edt(np.pad(np.isfinite(rgb).all(axis=2), 1))[1:-1, 1:-1, None] * tf.a
        for window_m, reach_m in ((600.0, STAIN_M), (240.0, STAIN_M / 4)):
            close = paper_color(rgb, cells=round(window_m / tf.a), step=max(1, round(window_m / 8 / tf.a)))
            edge = np.clip(2 - 2 * inner / reach_m, 0, 1)
            paper = paper * (1 - edge) + close * edge
        rgb = np.clip(rgb / paper, 0, 1)
        np.copyto(out[rows, cols], rgb, where=np.isfinite(rgb))
    missing = np.isnan(out).any(axis=2)
    away, near = ndimage.distance_transform_edt(missing, return_indices=True)
    seam = ndimage.binary_closing(~missing, iterations=round(SEAM_M / 2 / tf.a)) & missing & (away * tf.a < SEAM_M)
    out[seam] = out[near[0][seam], near[1][seam]]
    return out


def fit_survey(groups):
    """Match the survey to today's ground.

    Returns:
        Each group's shifts; and the land made since 1904 and today's water, as masks on the grid of
        the transform.
    """
    # The fit takes minutes; it is kept until anything it depends on changes
    kept, key = DATA_DIR / "survey_fit.npz", repr((SHEETS, BBOX, MATCH_CELL_M, WATER_SEEDS, FRAME_WEST, BORDER))
    if kept.exists():
        with np.load(kept) as fit:
            if str(fit["key"]) == key:
                return [Shifts(*found) for found in (fit[f"shifts{i}"] for i in range(len(groups)))], fit["made"], fit["now"], Affine(*fit["tf"])
    dem, tf, _ = tile_dem(BBOX, 13, UTM_CRS, MATCH_CELL_M, TILE_CACHE, path=DATA_DIR / "match_dem_county.tif")
    shifts = []
    for group in groups:
        rows, cols, part_tf = part_of(tf, dem.shape, bounds_of(group))
        ground = dem[rows, cols]
        rgb = load_sheets(group, part_tf, ground.shape, UTM_CRS)
        shifts.append(measure_shifts(contour_ink(rgb, paper_color(rgb)), ground, part_tf))
        move, rms = fit_shift(shifts[-1], part_tf, ground.shape)
        print(f"{Path(group[0].path).name[3:12]}: moved {move[0].mean():.0f} m east and {move[1].mean():.0f} m north; windows agree to {rms:.0f} m RMS")
    group = groups[COAST]
    rows, cols, tf = part_of(tf, dem.shape, bounds_of(group))
    dem = dem[rows, cols]
    rgb = load_sheets(group, tf, dem.shape, UTM_CRS, fit_shift(shifts[COAST], tf, dem.shape)[0])
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    cells = [~tf * to_utm.transform(lon, lat) for lat, lon in WATER_SEEDS]
    # The printed frame of the sheets has ink of its own
    inside = ndimage.binary_erosion(np.isfinite(rgb).all(axis=2), iterations=3)
    # Past the frame the drawn coastline has gaps, and no bay has been filled there: leave it out
    col, row = np.meshgrid(np.arange(dem.shape[1]) + 0.5, np.arange(dem.shape[0]) + 0.5)
    lon, lat = Transformer.from_crs(UTM_CRS, "EPSG:4326", always_xy=True).transform(*(tf * (col, row)))
    inside &= (lon > FRAME_WEST) & (lat > BORDER)
    water, marsh = mapped_water(water_ink(rgb, paper_color(rgb)), [(int(r), int(c)) for c, r in cells], MATCH_CELL_M, inside)
    now = rasterize(todays_water(), out_shape=dem.shape, transform=tf).astype(bool)
    # Slivers narrower than the survey's own error say nothing
    made = ndimage.binary_opening((water | (marsh & (dem < 10))) & ~now, iterations=round(40 / MATCH_CELL_M))
    made = ndimage.binary_closing(made, iterations=round(60 / MATCH_CELL_M)) & ~now
    patches, _ = ndimage.label(made)
    big = np.bincount(patches.ravel()) * MATCH_CELL_M ** 2 > 1e5   # 0.1 km2
    made &= big[patches]
    np.savez_compressed(kept, key=key, made=made, now=now, tf=np.array(tf[:6]),
                        **{f"shifts{i}": np.array(found) for i, found in enumerate(shifts)})
    return shifts, made, now, tf


def todays_water():
    """Today's ocean and bays, as UTM polygons."""
    table = download_overture(BBOX, "base", "water", ["geometry", "subtype"], OVERTURE_RELEASE,
                              DATA_DIR / f"water_county_{OVERTURE_RELEASE}.parquet")
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    return [shapely.transform(shapely.make_valid(shapely.from_wkb(w["geometry"])),
                              lambda a: np.column_stack(to_utm.transform(*a.T)))
            for w in table.to_pylist() if w["subtype"] == "ocean"]


def render(path, width, cell, samples, style, plain):
    scans = sheets()
    shifts, made, water, match_tf = fit_survey(scans)
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    south, west, north, east = VIEW
    (x0, y0), (x1, y1) = to_utm.transform(west, south), to_utm.transform(east, north)
    big, tf, _ = tile_dem(BBOX, 14 if cell < 14 else 13, UTM_CRS, cell, TILE_CACHE, path=DATA_DIR / f"dem_county_{cell:g}m.tif")
    (c0, r0), (c1, r1) = (~tf * p for p in ((x0, y1), (x1, y0)))
    dem = np.maximum(big[int(r0):int(r1), int(c0):int(c1)], 0)
    tf = tf * Affine.translation(int(c0), int(r0))
    rgb = load_survey(scans, shifts, tf, dem.shape)
    empty = np.isnan(rgb).any(axis=2)
    if (empty & (dem > 5)).any():
        raise RuntimeError(f"The sheets leave {(empty & (dem > 5)).sum() * cell ** 2 / 1e6:.2f} km2 of land empty")
    # The margins are stained in patches: over the sea there, follow the paper more closely
    col, _ = np.meshgrid(np.arange(dem.shape[1]) + 0.5, np.arange(dem.shape[0]))
    margin = np.clip((to_utm.transform(FRAME_WEST, south)[0] - (tf.c + col * cell)) / PAPER_EDGE_M, 0, 1)
    margin = (margin * ndimage.gaussian_filter((dem <= 0).astype(np.float32), 100 / cell))[..., None]
    paper = 1 - margin + paper_color(rgb, cells=round(500 / cell), step=max(2, round(80 / cell))) * margin
    rgb = np.clip(rgb / paper, 0, 1) ** 1.8
    # West of the paper there is only ocean: blank paper, which the scans fade into
    drawn = np.clip(ndimage.distance_transform_edt(~empty) * cell / PAPER_EDGE_M, 0, 1)[..., None]
    drawn = np.maximum(drawn, np.clip(dem, 0, 1)[..., None] * ~empty[..., None])
    rgb = (np.where(empty[..., None], 1, rgb) * drawn + (1 - drawn)) * PAPER_RGB

    def on_grid(mask):
        """A mask of the matching grid, with soft edges, on this one."""
        out = np.zeros(dem.shape, np.float32)
        reproject(ndimage.gaussian_filter(mask.astype(np.float32), 3), out, src_transform=match_tf, src_crs=UTM_CRS,
                  dst_transform=tf, dst_crs=UTM_CRS, resampling=Resampling.bilinear)
        return np.clip(4 * out - 1.5, 0, 1)

    # The line that was drawn for the road, made stronger, with some clear paper beside it
    points = [tuple(int(v) for v in (~tf * to_utm.transform(lon, lat))[::-1]) for lat, lon in POWAY_ROAD]
    inside = [0 <= r < dem.shape[0] and 0 <= c < dem.shape[1] for r, c in points]
    first = inside.index(True)
    black = np.clip((0.75 - rgb[..., 0] / PAPER_RGB[0]) / 0.5, 0, 1)
    line = follow_line(black, [p for p, there in zip(points, inside) if there])
    line = ndimage.gaussian_filter1d(line.astype(float), 25 / cell, axis=0, mode="nearest")
    line = [(col + 0.5, row + 0.5) for row, col in line]
    if first:       # it goes on over the edge of the map
        line.insert(0, (points[first - 1][1] + 0.5, points[first - 1][0] + 0.5))
    away = ndimage.distance_transform_edt(~rasterize([shapely.LineString(line)], dem.shape, all_touched=True).astype(bool)) * cell
    road = np.clip((ROAD_M / 2 - away) / cell + 0.5, 0, 1).astype(np.float32)
    beside = np.clip((1.3 * ROAD_M - away) / (0.6 * ROAD_M), 0, 1)[..., None] * 0.5
    rgb = rgb * (1 - beside) + PAPER_RGB * beside
    made, water = on_grid(made), on_grid(water)
    # West of the sheets the water of the ocean goes on
    water = np.maximum(water, ndimage.gaussian_filter((empty & (dem <= 5)).astype(np.float32), 1.5))
    # Marsh that is still at the height of the tides is still marsh
    made_km2 = float((made * (dem > TIDE_M)).sum()) * cell ** 2 / 1e6
    print(f"Land made since 1904: {made_km2:.1f} km2")
    path.with_suffix(".facts.json").write_text(json.dumps({"made_km2": made_km2, "style": style}))
    pen = np.zeros(dem.shape, np.float32)
    if style == "hatch":
        row, col = np.mgrid[:dem.shape[0], :dem.shape[1]]
        across = ((row + col) * cell / 2 ** 0.5) % 110.0   # a line every 110 m
        pen = np.clip((22.0 - np.abs(across - 55.0)) / cell + 0.5, 0, 1).astype(np.float32) * made * 0.6
    if style in ("hatch", "line"):
        # Today's shore, where it runs through what was water
        reach = round(45 / cell)
        near = ndimage.binary_dilation(made > 0.5, iterations=reach) & (np.abs(ndimage.gaussian_filter(water, 14 / cell) - 0.5) < 0.42)
        pen = np.maximum(pen, ndimage.gaussian_filter(near.astype(np.float32), 0.6) * SHORE_OPACITY)
    layers = {"pen": pen, "red": rgb[..., 0], "green": rgb[..., 1], "blue": rgb[..., 2], "made": made, "water": water, "road": road}

    water_tint, made_tint = (np.array(t) for t in TINTS[style])

    def colors(z, pen, red, green, blue, made, water, road):
        out = np.stack([red, green, blue], -1)
        if not plain:
            height = z / ELEV_SCALE
            tint = np.stack([np.interp(height, HEIGHTS_M, band) for band in HEIGHT_TINTS.T], -1)
            out = out * (1 - (1 - tint) * (1 - np.clip(np.maximum(water, made), 0, 1))[..., None])
        for cover, tint in ((water, water_tint), (made, made_tint)):
            out = out * (1 - np.clip(cover, 0, 1)[..., None] * (1 - tint))
        part = np.clip(pen, 0, 1)[..., None]
        out = out * (1 - part) + LINE_RGB * part
        part = ROAD_OPACITY * np.clip(road, 0, 1)[..., None]
        out = out * (1 - part) + ROAD_RGB * part
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    terrain = terrain_from_grid(dem, tf, UTM_CRS, colors, layers, target_vertices=int(1.05 * dem.size),
                                elevation_scale=ELEV_SCALE)
    across = dem.shape[1] * cell
    return render_perspective(terrain, path, width, round(width * 0.8), look_at=((x0 + x1) / 2, (y0 + y1) / 2),
                              heading=HEADING, pitch=PITCH, distance=2.35 * across, focal_length=74,
                              height_scale=EXAGGERATION / (cell * 100 * ELEV_SCALE), samples=samples,
                              sun_elevation=36, sun_azimuth=305, sun_intensity=.10, sky_strength=.17,
                              boundary_extension=True)


def compose(path):
    image = Image.open(path).convert("RGB")
    view = ViewImage.load(path.with_suffix(".view.json"))
    facts = json.loads(path.with_suffix(".facts.json").read_text())
    made_km2, style = facts["made_km2"], facts["style"]
    solid = np.asarray(image).max(axis=2) > 12
    rows, cols = np.flatnonzero(solid.any(axis=1)), np.flatnonzero(solid.any(axis=0))
    top, left = rows[0], cols[0]
    image = image.crop((left, top, cols[-1] + 1, rows[-1] + 1))
    k = image.width / 4200          # everything is laid out on a page 4400 wide

    def px(v):
        return round(v * k)

    def font(name, size):
        return _font(f"Inter{name}.otf", px(size))

    margin, head, foot = px(100), px(800), px(310)
    at_x = margin
    poster = Image.new("RGB", (image.width + 2 * margin, head + image.height + foot), BG)
    poster.paste(image, (at_x, head), Image.fromarray(solid[top:rows[-1] + 1, left:cols[-1] + 1]))
    x, y = view.lonlat(HERE[1], HERE[0], 0) + (at_x - left, head - top)
    # A pin stuck in at an angle: a fine needle with a small round head
    row, col = np.mgrid[:poster.height, :poster.width]
    lean = np.array([np.sin(np.radians(PIN_LEAN)), -np.cos(np.radians(PIN_LEAN))])
    up = np.clip((lean[0] * (col - x) + lean[1] * (row - y)) / k, 0, PIN_LENGTH)
    needle = np.hypot(col - x - lean[0] * up * k, row - y - lean[1] * up * k) / k
    head = np.hypot(col - x - lean[0] * PIN_LENGTH * k, row - y - lean[1] * PIN_LENGTH * k) / k
    halo = 0.32 * np.exp(-(head / 20) ** 2) + 0.12 * np.exp(-(head / 46) ** 2) + 0.12 * np.exp(-(needle / 6) ** 2)
    line = 0.85 * np.clip(PIN_WIDTH / 2 + 0.5 - needle, 0, 1)
    light = np.maximum(halo, np.maximum(line, 0.95 * np.clip(PIN_HEAD + 0.5 - head, 0, 1)))
    poster.paste(LIGHT_RGB, mask=Image.fromarray((255 * light).astype(np.uint8)))
    d = ImageDraw.Draw(poster)
    d.text((margin - px(12), px(90)), "SAN DIEGO, 1904", font=font("Display-Bold", 350), fill=INK)
    d.multiline_text((margin, px(500)), "The government survey of 1901\N{EN DASH}02, laid over the ground as it is today.\n"
                     "About 17,700 people lived here in 1900.", font=font("-Light", 84), fill=INK, spacing=px(22))
    y = poster.height - px(225)
    now, then = (tuple(int(v) for v in np.array(t) * (199, 201, 189)) for t in TINTS[style])
    box = (margin, y, margin + px(120), y + px(66))
    d.rectangle(box, fill=then)
    if style == "hatch":
        swatch = Image.new("RGB", (px(120), px(66)), then)
        pen = ImageDraw.Draw(swatch)
        for x in range(0, px(200), px(22)):
            pen.line([x, 0, x - px(66), px(66)], fill=(70, 62, 62), width=px(6))
        poster.paste(swatch, box[:2])
    if style == "line":
        d.line([margin, y + px(33), margin + px(120), y + px(33)], fill=tuple(int(SHORE_OPACITY * a + (1 - SHORE_OPACITY) * b) for a, b in zip((33, 26, 30), then)), width=px(12))
    lost = {"line": f"Today's shore. About {made_km2:.0f} km\u00b2 of the old water and marsh is land now"}.get(
        style, f"Water or marsh then, land today: about {made_km2:.0f} km\u00b2")
    for x, text in ((margin, lost),) if style == "line" else ((margin, lost), (margin + px(1720), "Water today")):
        if x != margin:
            d.rectangle([x, y, x + px(120), y + px(66)], fill=now)
        d.text((x + px(155), y + px(33)), text, font=font("-SemiBold", 56), fill=INK, anchor="lm")
    d.text((margin, y + px(100)), f"Map: USGS La Jolla, El Cajon and Cuyamaca (1903) and San Diego (1904, reprinted 1908), surveyed 1901\N{EN DASH}02, moved "
           f"to fit today's terrain. Heights \N{MULTIPLICATION SIGN}{EXAGGERATION:g}. Data: Terrain Tiles, Overture Maps.",
           font=font("-Regular", 42), fill=MUTED)
    return poster


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--output-dir", type=Path, default=project_root / "output" / "san_diego_1904")
    p.add_argument("--compose-only", action="store_true", help="Lay out the last render again")
    p.add_argument("--width", type=int, default=5000)
    p.add_argument("--cell", type=float, default=13.0, help="Grid cell in metres")
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--made", choices=list(TINTS), default="line", help="How to show land that was water or marsh")
    p.add_argument("--plain", action="store_true", help="Leave out the color by height")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "render.png"
    if not args.compose_only:
        render(path, args.width, args.cell, args.samples, args.made, args.plain)
    poster = compose(path)
    poster.save(args.output_dir / "san_diego_1904.png")
    print(f"Poster: {args.output_dir / 'san_diego_1904.png'} {poster.size}")


if __name__ == "__main__":
    main()

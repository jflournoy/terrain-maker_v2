"""
San Diego, 1904: the government survey of 1901-02, laid over today's ground.

Two USGS sheets surveyed in 1901-02 (La Jolla, edition of Dec. 1903, and San Diego, edition of
June 1904 as reprinted in May 1908) are moved into place by matching their contours to a modern
DEM, joined, and draped on that DEM. --made picks how land that was water or marsh in 1904 is shown.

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
    Sheet, contour_ink, fit_shift, load_sheets, mapped_water, measure_shifts, paper_color, water_ink)

DATA_DIR = project_root / "data" / "san_diego_1904"
SCANS = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Maps/HistoricalTopo/GeoTIFF/CA/"
# Early printings: later ones of the same edition add streets and buildings from 1930
# The frames are at 117.25 W, but the surveyors drew the coast on past them, to the edge of the paper
SHEETS = {"CA_La Jolla_297910_1903_62500_geo.tif": (32.75, -117.2885, 33.00, -117.00),
          "CA_San Diego_298878_1904_62500_geo.tif": (32.50, -117.2875, 32.75, -117.00)}
BBOX = (32.60, -117.38, 32.90, -116.99)       # everything the sheets need for matching
VIEW = (32.650, -117.338, 32.868, -117.012)   # what is drawn: open ocean to Mission Trails
FRAME_WEST = -117.249
PAPER_EDGE_M = 500.0         # the scans fade into open ocean over this distance
MATCH_CELL_M = 8.0
ELEV_SCALE = 1e-4
EXAGGERATION = 3.0
PAPER_RGB = np.array([.975, .885, .690])
# Tints multiply the paper. Water today, and water or marsh that is land today, by style
TINTS = {"ghost": ((.42, .66, .76), (.80, .92, .95)),
         "hatch": ((.60, .78, .83), (.88, .93, .92)),
         "line": ((.56, .77, .84), (.56, .77, .84))}
LINE_RGB = np.array([.13, .10, .12])
SHORE_OPACITY = 0.6              # today's shore, over the old water
# Open water in 1904: the ocean, San Diego Bay (three places), False Bay on both sides of Crown Point,
# and Spanish Bight
WATER_SEEDS = [(32.655, -117.20), (32.72, -117.205), (32.7279, -117.1859), (32.6782, -117.1346),
               (32.7863, -117.2219), (32.7862, -117.2436), (32.6965, -117.1935)]
HEADING, PITCH = 0.0, 56.0
BG, INK, MUTED = (12, 11, 14), (240, 232, 214), (172, 164, 148)

# Then, now, latitude, longitude, height (m), and the latitude and longitude of the text (None: above the map)
LABELS = [
    ("False Bay", "Mission Bay today", 32.7775, -117.2235, 0, (32.796, -117.333)),
    ("Tidal flats", "The airport today", 32.7335, -117.188, 0, (32.757, -117.333)),
    ("Open water", "Harbor Island today", 32.7245, -117.205, 0, (32.718, -117.333)),
    ("Spanish Bight", "Filled in the 1940s", 32.6965, -117.1937, 0, (32.6715, -117.2185)),
    ("Cowles Mountain", "Mission Trails today", 32.8125, -117.0312, 485, None),
]
MAP_INK = (28, 22, 27)


def sheets():
    """The two scans, downloaded once."""
    out = []
    for name, bounds in SHEETS.items():
        path = DATA_DIR / name.replace(" ", "")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            response = requests.get(SCANS + name.replace(" ", "%20"), timeout=120)
            response.raise_for_status()
            path.write_bytes(response.content)
        out.append(Sheet(str(path), bounds))
    return out


def fit_survey(scans):
    """Match the survey to today's ground.

    Returns:
        Function giving how far the survey must move, (east, north) in metres, on any grid; and the
        land made since 1904 and today's water, as masks on the grid of the transform.
    """
    dem, tf, _ = tile_dem(BBOX, 14, UTM_CRS, MATCH_CELL_M, TILE_CACHE, path=DATA_DIR / "match_dem_wide.tif")
    rgb = load_sheets(scans, tf, dem.shape, UTM_CRS)
    shifts = measure_shifts(contour_ink(rgb, paper_color(rgb)), dem, tf)
    move, rms = fit_shift(shifts, tf, dem.shape)
    print(f"Survey moved {move[0].mean():.0f} m east and {move[1].mean():.0f} m north; windows agree to {rms:.0f} m RMS")
    rgb = load_sheets(scans, tf, dem.shape, UTM_CRS, move)
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    cells = [~tf * to_utm.transform(lon, lat) for lat, lon in WATER_SEEDS]
    # The printed frame of the sheets has ink of its own
    inside = ndimage.binary_erosion(np.isfinite(rgb).all(axis=2), iterations=3)
    # Past the frame the drawn coastline has gaps, and no bay has been filled there: leave it out
    col, row = np.meshgrid(np.arange(dem.shape[1]) + 0.5, np.arange(dem.shape[0]) + 0.5)
    inside &= Transformer.from_crs(UTM_CRS, "EPSG:4326", always_xy=True).transform(*(tf * (col, row)))[0] > FRAME_WEST
    water, marsh = mapped_water(water_ink(rgb, paper_color(rgb)), [(int(r), int(c)) for c, r in cells], MATCH_CELL_M, inside)
    now = rasterize(todays_water(), out_shape=dem.shape, transform=tf).astype(bool)
    # Slivers narrower than the survey's own error say nothing
    made = ndimage.binary_opening((water | (marsh & (dem < 10))) & ~now, iterations=round(40 / MATCH_CELL_M))
    made = ndimage.binary_closing(made, iterations=round(60 / MATCH_CELL_M)) & ~now
    patches, _ = ndimage.label(made)
    big = np.bincount(patches.ravel()) * MATCH_CELL_M ** 2 > 1e5   # 0.1 km2
    made &= big[patches]
    return lambda transform, shape: fit_shift(shifts, transform, shape)[0], made, now, tf


def todays_water():
    """Today's ocean and bays, as UTM polygons."""
    table = download_overture(BBOX, "base", "water", ["geometry", "subtype"], OVERTURE_RELEASE,
                              DATA_DIR / f"water_wide_{OVERTURE_RELEASE}.parquet")
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    return [shapely.transform(shapely.make_valid(shapely.from_wkb(w["geometry"])),
                              lambda a: np.column_stack(to_utm.transform(*a.T)))
            for w in table.to_pylist() if w["subtype"] == "ocean"]


def render(path, width, cell, samples, style):
    scans = sheets()
    move, made, water, match_tf = fit_survey(scans)
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    south, west, north, east = VIEW
    (x0, y0), (x1, y1) = to_utm.transform(west, south), to_utm.transform(east, north)
    big, tf, _ = tile_dem(BBOX, 14, UTM_CRS, cell, TILE_CACHE, path=DATA_DIR / f"dem_wide_{cell:g}m.tif")
    (c0, r0), (c1, r1) = (~tf * p for p in ((x0, y1), (x1, y0)))
    dem = np.maximum(big[int(r0):int(r1), int(c0):int(c1)], 0)
    tf = tf * Affine.translation(int(c0), int(r0))
    rgb = load_sheets(scans, tf, dem.shape, UTM_CRS, move(tf, dem.shape))
    empty = np.isnan(rgb).any(axis=2)
    if (empty & (dem > 5)).any():
        raise RuntimeError(f"The sheets leave {(empty & (dem > 5)).sum() * cell ** 2 / 1e6:.2f} km2 of land empty")
    # Same clean paper on both sheets, and slightly stronger ink
    paper = paper_color(rgb, cells=round(3200 / cell))
    # The margins are stained in patches: over the sea there, follow the paper more closely
    col, _ = np.meshgrid(np.arange(dem.shape[1]) + 0.5, np.arange(dem.shape[0]))
    margin = np.clip((to_utm.transform(FRAME_WEST, south)[0] - (tf.c + col * cell)) / PAPER_EDGE_M, 0, 1)
    margin = (margin * ndimage.gaussian_filter((dem <= 0).astype(np.float32), 100 / cell))[..., None]
    paper = paper * (1 - margin) + paper_color(rgb, cells=round(500 / cell), step=max(2, round(80 / cell))) * margin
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

    made, water = on_grid(made), on_grid(water)
    made_km2 = float(made.sum()) * cell ** 2 / 1e6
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
    layers = {"pen": pen, "red": rgb[..., 0], "green": rgb[..., 1], "blue": rgb[..., 2], "made": made, "water": water}

    water_tint, made_tint = (np.array(t) for t in TINTS[style])

    def colors(z, pen, red, green, blue, made, water):
        out = np.stack([red, green, blue], -1)
        for cover, tint in ((water, water_tint), (made, made_tint)):
            out = out * (1 - np.clip(cover, 0, 1)[..., None] * (1 - tint))
        part = np.clip(pen, 0, 1)[..., None]
        out = out * (1 - part) + LINE_RGB * part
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
    veil = Image.new("RGBA", poster.size)
    d = ImageDraw.Draw(veil)
    bold, light = font("-SemiBold", 74), font("-Regular", 54)
    for title, note, lat, lon, height, at in LABELS:
        x, y = view.lonlat(lon, lat, height * ELEV_SCALE) + (at_x - left, head - top)
        if at is None:
            tx, ty, ink = x - d.textlength(title, font=bold) / 2, head - px(260), INK
            start = (x, ty + px(160))
        else:
            (tx, ty), ink = view.lonlat(at[1], at[0], 0) + (at_x - left, head - top), MAP_INK
            start = (d.textbbox((tx, ty), title, font=bold)[2] + px(22), ty + px(48))
            if x < start[0]:          # the text is below the place
                start = (x, ty - px(8))
        d.line([start, (x, y)], fill=(*ink, 190), width=px(5))
        d.ellipse([x - px(13), y - px(13), x + px(13), y + px(13)], fill=(*INK, 255), outline=(*MAP_INK, 255), width=px(5))
        d.text((tx, ty), title, font=bold, fill=ink)
        d.text((tx, ty + px(88)), note, font=light, fill=ink if at else MUTED)
    poster.paste(veil, mask=veil)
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
    d.text((margin, y + px(100)), f"Map: USGS La Jolla (1903) and San Diego (1904, reprinted 1908), surveyed 1901\N{EN DASH}02, moved about "
           f"270 m to fit today's terrain. Heights \N{MULTIPLICATION SIGN}{EXAGGERATION:g}. Data: Terrain Tiles, Overture Maps.",
           font=font("-Regular", 42), fill=MUTED)
    return poster


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--output-dir", type=Path, default=project_root / "output" / "san_diego_1904")
    p.add_argument("--compose-only", action="store_true", help="Lay out the last render again")
    p.add_argument("--width", type=int, default=5000)
    p.add_argument("--cell", type=float, default=8.5, help="Grid cell in metres")
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--made", choices=list(TINTS), default="line", help="How to show land that was water or marsh")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "render.png"
    if not args.compose_only:
        render(path, args.width, args.cell, args.samples, args.made)
    poster = compose(path)
    poster.save(args.output_dir / "san_diego_1904.png")
    print(f"Poster: {args.output_dir / 'san_diego_1904.png'} {poster.size}")


if __name__ == "__main__":
    main()

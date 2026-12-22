"""
San Diego, 1904: the government survey of 1901-02, laid over today's ground.

Two USGS sheets surveyed in 1901-02 (La Jolla, edition of Dec. 1903, and San Diego, edition of
June 1904 as reprinted in May 1908) are moved into place by matching their contours to a modern
DEM, joined, and draped on that DEM. Land that was water or marsh in 1904 is tinted red.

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
SHEETS = {"CA_La Jolla_297910_1903_62500_geo.tif": (32.75, -117.25, 33.00, -117.00),
          "CA_San Diego_298878_1904_62500_geo.tif": (32.50, -117.25, 32.75, -117.00)}
BBOX = (32.60, -117.27, 32.88, -116.99)       # everything the sheets need for matching
VIEW = (32.655, -117.244, 32.845, -117.012)   # what is drawn: Coronado to Mission Trails
MATCH_CELL_M = 8.0
ELEV_SCALE = 1e-4
EXAGGERATION = 3.0
PAPER_RGB = np.array([.975, .885, .690])
WATER_TINT, MADE_TINT = np.array([.60, .78, .83]), np.array([1.0, .47, .34])   # multiply the paper
# Open water in 1904: the ocean, San Diego Bay (three places), False Bay on both sides of Crown Point,
# and Spanish Bight
WATER_SEEDS = [(32.655, -117.20), (32.72, -117.205), (32.7279, -117.1859), (32.6782, -117.1346),
               (32.7863, -117.2219), (32.7862, -117.2436), (32.6965, -117.1935)]
HEADING, PITCH = 0.0, 56.0
BG, INK, MUTED = (12, 11, 14), (240, 232, 214), (172, 164, 148)

# Title, note, latitude, longitude, height (m), and where the text goes, as a share of the picture
LABELS = [
    ("False Bay", "Mission Bay today,\ndredged from 1946\ninto a park with\nman-made islands.", 32.7775, -117.2235, 0, (0, .16)),
    ("Tidal flats", "The airport today,\non fill dredged\nfrom the bay.", 32.7335, -117.188, 0, (0, .42)),
    ("Open water", "Harbor Island today,\nbuilt in 1961.", 32.7245, -117.205, 0, (0, .57)),
    ("Spanish Bight", "Filled in during\nWorld War II, joining\nCoronado to\nNorth Island.", 32.6965, -117.1937, 0, (0, .69)),
    ("Cowles Mountain", "Mission Trails today", 32.8125, -117.0312, 485, (.80, -.075)),
]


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
    dem, tf, _ = tile_dem(BBOX, 14, UTM_CRS, MATCH_CELL_M, TILE_CACHE, path=DATA_DIR / "match_dem.tif")
    rgb = load_sheets(scans, tf, dem.shape, UTM_CRS)
    shifts = measure_shifts(contour_ink(rgb, paper_color(rgb)), dem, tf)
    move, rms = fit_shift(shifts, tf, dem.shape)
    print(f"Survey moved {move[0].mean():.0f} m east and {move[1].mean():.0f} m north; windows agree to {rms:.0f} m RMS")
    rgb = load_sheets(scans, tf, dem.shape, UTM_CRS, move)
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    cells = [~tf * to_utm.transform(lon, lat) for lat, lon in WATER_SEEDS]
    # The printed frame of the sheets has ink of its own
    inside = ndimage.binary_erosion(np.isfinite(rgb).all(axis=2), iterations=3)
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
                              DATA_DIR / f"water_{OVERTURE_RELEASE}.parquet")
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    return [shapely.transform(shapely.make_valid(shapely.from_wkb(w["geometry"])),
                              lambda a: np.column_stack(to_utm.transform(*a.T)))
            for w in table.to_pylist() if w["subtype"] == "ocean"]


def render(path, width, cell, samples):
    scans = sheets()
    move, made, water, match_tf = fit_survey(scans)
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    south, west, north, east = VIEW
    (x0, y0), (x1, y1) = to_utm.transform(west, south), to_utm.transform(east, north)
    big, tf, _ = tile_dem(BBOX, 14, UTM_CRS, cell, TILE_CACHE, path=DATA_DIR / f"dem_{cell:g}m.tif")
    (c0, r0), (c1, r1) = (~tf * p for p in ((x0, y1), (x1, y0)))
    dem = np.maximum(big[int(r0):int(r1), int(c0):int(c1)], 0)
    tf = tf * Affine.translation(int(c0), int(r0))
    rgb = load_sheets(scans, tf, dem.shape, UTM_CRS, move(tf, dem.shape))
    if np.isnan(rgb).any():
        raise RuntimeError(f"The sheets leave {np.isnan(rgb).any(axis=2).mean():.1%} of the view empty")
    # Same clean paper on both sheets, and slightly stronger ink
    rgb = np.clip(rgb / paper_color(rgb, cells=round(3200 / cell)), 0, 1) ** 1.8 * PAPER_RGB

    def on_grid(mask):
        """A mask of the matching grid, with soft edges, on this one."""
        out = np.zeros(dem.shape, np.float32)
        reproject(ndimage.gaussian_filter(mask.astype(np.float32), 3), out, src_transform=match_tf, src_crs=UTM_CRS,
                  dst_transform=tf, dst_crs=UTM_CRS, resampling=Resampling.bilinear)
        return np.clip(4 * out - 1.5, 0, 1)

    made, water = on_grid(made), on_grid(water)
    made_km2 = float(made.sum()) * cell ** 2 / 1e6
    print(f"Land made since 1904: {made_km2:.1f} km2")
    path.with_suffix(".facts.json").write_text(json.dumps({"made_km2": made_km2}))
    layers = {"red": rgb[..., 0], "green": rgb[..., 1], "blue": rgb[..., 2], "made": made, "water": water}

    def colors(z, red, green, blue, made, water):
        out = np.stack([red, green, blue], -1)
        for cover, tint in ((water, WATER_TINT), (made, MADE_TINT)):
            out = out * (1 - np.clip(cover, 0, 1)[..., None] * (1 - tint))
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    terrain = terrain_from_grid(dem, tf, UTM_CRS, colors, layers, target_vertices=int(1.05 * dem.size),
                                elevation_scale=ELEV_SCALE)
    across = dem.shape[1] * cell
    return render_perspective(terrain, path, width, round(width * 0.92), look_at=((x0 + x1) / 2, (y0 + y1) / 2),
                              heading=HEADING, pitch=PITCH, distance=2.45 * across, focal_length=74,
                              height_scale=EXAGGERATION / (cell * 100 * ELEV_SCALE), samples=samples,
                              sun_elevation=36, sun_azimuth=305, sun_intensity=.10, sky_strength=.17,
                              boundary_extension=True)


def compose(path):
    image = Image.open(path).convert("RGB")
    view = ViewImage.load(path.with_suffix(".view.json"))
    made_km2 = json.loads(path.with_suffix(".facts.json").read_text())["made_km2"]
    solid = np.asarray(image).max(axis=2) > 12
    rows, cols = np.flatnonzero(solid.any(axis=1)), np.flatnonzero(solid.any(axis=0))
    top, left = rows[0], cols[0]
    image = image.crop((left, top, cols[-1] + 1, rows[-1] + 1))
    k = image.width / 3560          # everything is laid out on a page 4500 wide

    def px(v):
        return round(v * k)

    def font(name, size):
        return _font(f"Inter{name}.otf", px(size))

    w, margin, head, foot = px(4500), px(150), px(900), px(400)
    at_x = w - margin - image.width
    poster = Image.new("RGB", (w, head + image.height + foot), BG)
    poster.paste(image, (at_x, head), Image.fromarray(solid[top:rows[-1] + 1, left:cols[-1] + 1]))
    veil = Image.new("RGBA", poster.size)
    d = ImageDraw.Draw(veil)
    for title, note, lat, lon, height, (tx, ty) in LABELS:
        x, y = view.lonlat(lon, lat, height * ELEV_SCALE) + (at_x - left, head - top)
        tx, ty = max(margin, tx * w), head + ty * image.height
        end = d.textbbox((tx, ty), title, font=font("-SemiBold", 66))[2]
        start = (end + px(24), ty + px(42)) if x > end else (x, ty + px(160))   # beside the title, or under the note
        d.line([start, (x, y)], fill=(25, 15, 10, 150), width=px(12))
        d.line([start, (x, y)], fill=(*INK, 235), width=px(5))
        d.ellipse([x - px(14), y - px(14), x + px(14), y + px(14)], fill=(*INK, 255), outline=(40, 25, 15, 255), width=px(4))
        d.text((tx, ty), title, font=font("-SemiBold", 66), fill=INK)
        d.multiline_text((tx, ty + px(80)), note, font=font("-Regular", 50), fill=MUTED, spacing=px(12))
    poster.paste(veil, mask=veil)
    d = ImageDraw.Draw(poster)
    d.text((margin - px(12), px(130)), "SAN DIEGO, 1904", font=font("Display-Bold", 350), fill=INK)
    d.multiline_text((margin, px(545)), "The government survey of 1901\N{EN DASH}02, laid over the ground as it is today.\n"
                     "About 17,700 people lived here in 1900.", font=font("-Light", 84), fill=INK, spacing=px(22))
    y = poster.height - px(290)
    for x, tint, text in ((margin, (222, 92, 62), f"Water or marsh then, land today: about {made_km2:.0f} km\u00b2"),
                          (margin + px(1720), (116, 160, 160), "Water today")):
        d.rectangle([x, y, x + px(120), y + px(66)], fill=tint)
        d.text((x + px(155), y + px(33)), text, font=font("-SemiBold", 56), fill=INK, anchor="lm")
    d.text((margin, y + px(125)), f"Map: USGS La Jolla (1903) and San Diego (1904, reprinted 1908), surveyed 1901\N{EN DASH}02, moved about "
           f"260 m to fit today's terrain. Heights \N{MULTIPLICATION SIGN}{EXAGGERATION:g}. Data: Terrain Tiles, Overture Maps.",
           font=font("-Regular", 42), fill=MUTED)
    return poster


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--output-dir", type=Path, default=project_root / "output" / "san_diego_1904")
    p.add_argument("--compose-only", action="store_true", help="Lay out the last render again")
    p.add_argument("--width", type=int, default=4500)
    p.add_argument("--cell", type=float, default=7.0, help="Grid cell in metres")
    p.add_argument("--samples", type=int, default=48)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "render.png"
    if not args.compose_only:
        render(path, args.width, args.cell, args.samples)
    poster = compose(path)
    poster.save(args.output_dir / "san_diego_1904.png")
    print(f"Poster: {args.output_dir / 'san_diego_1904.png'} {poster.size}")


if __name__ == "__main__":
    main()

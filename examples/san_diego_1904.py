"""
San Diego, 1904: the government survey of 1901-02, laid over today's ground.

Two USGS sheets surveyed in 1901-02 (La Jolla, edition of Dec. 1903, and San Diego, edition of
June 1904 as reprinted in May 1908) are moved into place by matching their contours to a modern
DEM, joined, and draped on that DEM. A red line marks today's shoreline.

Usage:
    python examples/san_diego_1904.py
    python examples/san_diego_1904.py --width 1200 --cell 20 --samples 8
    python examples/san_diego_1904.py --compose-only
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import requests
import shapely
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.transform import Affine

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from san_diego_drowned_coast import OVERTURE_RELEASE, TILE_CACHE, UTM_CRS, _font  # noqa: E402
from terrain_maker.terrain.elevation_tiles import tile_dem  # noqa: E402
from terrain_maker.terrain.map_render import ViewImage, render_perspective, terrain_from_grid  # noqa: E402
from terrain_maker.terrain.overture import download_overture  # noqa: E402
from terrain_maker.terrain.road_styling import road_coverage  # noqa: E402
from terrain_maker.terrain.scanned_maps import (  # noqa: E402
    Sheet, contour_ink, fit_shift, load_sheets, measure_shifts, paper_color)

DATA_DIR = project_root / "data" / "san_diego_1904"
SCANS = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Maps/HistoricalTopo/GeoTIFF/CA/"
# Early printings: later ones of the same edition add streets and buildings from 1930
SHEETS = {"CA_La Jolla_297910_1903_62500_geo.tif": (32.75, -117.25, 33.00, -117.00),
          "CA_San Diego_298878_1904_62500_geo.tif": (32.50, -117.25, 32.75, -117.00)}
BBOX = (32.60, -117.27, 32.88, -116.99)       # everything the sheets need for matching
VIEW = (32.640, -117.244, 32.855, -117.004)   # what is drawn: Coronado to Mission Trails
MATCH_CELL_M = 8.0
ELEV_SCALE = 1e-4
EXAGGERATION = 3.0
PAPER_RGB = np.array([.975, .885, .690])
SHORE_RGB = np.array([.84, .16, .10])
HEADING, PITCH = 14.0, 47.0
INK, MUTED = (240, 232, 214), (172, 164, 148)

# Title, note, latitude, longitude, height (m), and where the text goes, as a share of the picture
LABELS = [
    ("False Bay", "Marsh and mudflat\nthen, dredged into\nMission Bay from\nthe 1940s", 32.779, -117.226, 0, (.012, .36)),
    ("Tidal marsh", "Filled land today,\nbeside the airport", 32.7385, -117.199, 0, (.012, .545)),
    ("Spanish Bight", "Filled in the 1940s,\njoining Coronado\nto North Island", 32.697, -117.1935, 0, (.012, .695)),
    ("Mission Trails", "Cowles Mountain", 32.8125, -117.0312, 485, (.80, .045)),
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


def survey_shift(scans):
    """Function giving how far the survey must move, (east, north) in metres, on any grid."""
    dem, tf, _ = tile_dem(BBOX, 14, UTM_CRS, MATCH_CELL_M, TILE_CACHE, path=DATA_DIR / "match_dem.tif")
    rgb = load_sheets(scans, tf, dem.shape, UTM_CRS)
    shifts = measure_shifts(contour_ink(rgb, paper_color(rgb)), dem, tf)
    move, rms = fit_shift(shifts, tf, dem.shape)
    print(f"Survey moved {move[0].mean():.0f} m east and {move[1].mean():.0f} m north; windows agree to {rms:.0f} m RMS")
    return lambda transform, shape: fit_shift(shifts, transform, shape)[0]


def shorelines():
    """Today's shoreline, as UTM coordinate arrays."""
    table = download_overture(BBOX, "base", "water", ["geometry", "subtype"], OVERTURE_RELEASE,
                              DATA_DIR / f"water_{OVERTURE_RELEASE}.parquet")
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    south, west, north, east = BBOX
    ocean = shapely.union_all([shapely.make_valid(shapely.from_wkb(w["geometry"]))
                               for w in table.to_pylist() if w["subtype"] == "ocean"])
    # Cut at the box so that the edges of the data are not taken for shore
    edge = shapely.intersection(shapely.boundary(ocean), shapely.box(west, south, east, north))
    lines = shapely.get_parts(shapely.line_merge(edge) if edge.geom_type == "MultiLineString" else edge)
    return [np.column_stack(to_utm.transform(*shapely.get_coordinates(g).T)) for g in lines if g.length > 0]


def render(path, width, cell, samples):
    scans = sheets()
    move = survey_shift(scans)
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
    rgb = np.clip(rgb / paper_color(rgb, cells=round(3200 / cell)), 0, 1) ** 1.5 * PAPER_RGB
    shore = shore_cover(tf, dem.shape, cell)
    layers = {"red": rgb[..., 0], "green": rgb[..., 1], "blue": rgb[..., 2], "shore": shore}

    def colors(z, red, green, blue, shore):
        a = 0.9 * np.clip(shore, 0, 1)[..., None]
        return (np.clip(np.stack([red, green, blue], -1) * (1 - a) + SHORE_RGB * a, 0, 1) * 255).astype(np.uint8)

    terrain = terrain_from_grid(dem, tf, UTM_CRS, colors, layers, target_vertices=int(1.05 * dem.size),
                                elevation_scale=ELEV_SCALE)
    across = dem.shape[1] * cell
    return render_perspective(terrain, path, width, round(width * 0.92), look_at=((x0 + x1) / 2, (y0 + y1) / 2),
                              heading=HEADING, pitch=PITCH, distance=2.88 * across, focal_length=74,
                              height_scale=EXAGGERATION / (cell * 100 * ELEV_SCALE), samples=samples,
                              sun_elevation=36, sun_azimuth=305, sun_intensity=.10, sky_strength=.17,
                              boundary_extension=True)


def shore_cover(tf, shape, cell):
    lines = shorelines()
    return road_coverage(lines, [max(38.0, 2.0 * cell)] * len(lines), tf, shape).astype(np.float32)


def compose(path):
    image = Image.open(path).convert("RGB")
    view = ViewImage.load(path.with_suffix(".view.json"))
    w, k = image.width, image.width / 4500

    def px(v):
        return round(v * k)

    def font(name, size):
        return _font(f"Inter{name}.otf", px(size))

    rows = np.flatnonzero((np.asarray(image).max(axis=2) > 12).any(axis=1))
    top, head, foot = max(rows[0] - px(60), 0), px(560), px(330)
    image = image.crop((0, top, w, min(rows[-1] + px(60), image.height)))
    poster = Image.new("RGB", (w, head + image.height + foot))
    poster.paste(image, (0, head))
    veil = Image.new("RGBA", poster.size)
    d, margin = ImageDraw.Draw(veil), px(150)
    for title, note, lat, lon, height, (tx, ty) in LABELS:
        x, y = view.lonlat(lon, lat, height * ELEV_SCALE)
        y += head - top
        tx, ty = max(margin, tx * w), head + ty * image.height
        box = d.multiline_textbbox((tx, ty + px(72)), note, font=font("-Regular", 46), spacing=px(12))
        start = (d.textbbox((tx, ty), title, font=font("-SemiBold", 62))[2] + px(24), ty + px(40))
        if x < tx:
            start = (tx - px(24), ty + px(40))
        d.line([start, (x, y)], fill=(25, 15, 10, 150), width=px(13))
        d.line([start, (x, y)], fill=(*INK, 235), width=px(5))
        d.ellipse([x - px(13), y - px(13), x + px(13), y + px(13)], fill=(*INK, 255), outline=(40, 25, 15, 255), width=px(4))
        d.text((tx, ty), title, font=font("-SemiBold", 62), fill=INK)
        d.multiline_text((tx, ty + px(72)), note, font=font("-Regular", 46), fill=MUTED, spacing=px(12))
    poster.paste(veil, mask=veil)
    d = ImageDraw.Draw(poster)
    d.text((margin, px(150)), "SAN DIEGO, 1904", font=font("Display-Bold", 330), fill=INK)
    d.text((margin + px(10), px(520)), "The city's old survey, on the ground as it is now.", font=font("-Light", 96), fill=INK)
    y = poster.height - px(250)
    d.line([margin, y + px(32), margin + px(170), y + px(32)], fill=tuple(int(v * 255) for v in SHORE_RGB), width=px(14))
    d.text((margin + px(210), y), "Today's shoreline", font=font("-SemiBold", 54), fill=INK)
    d.text((margin, y + px(100)), f"Map: USGS La Jolla (1903) and San Diego (1904, reprinted 1908), surveyed 1901\N{EN DASH}02, moved about "
           f"260 m to fit today's terrain. Heights \N{MULTIPLICATION SIGN}{EXAGGERATION:g}. Data: Terrain Tiles, Overture Maps.",
           font=font("-Regular", 40), fill=MUTED)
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

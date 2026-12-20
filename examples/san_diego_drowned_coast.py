#!/usr/bin/env python3
"""
The Drowned Coast of San Diego — the seafloor colored by when the sea flooded it.

At the Last Glacial Maximum, about 21,000 years ago, so much water was locked in ice
sheets that global sea level stood roughly 130 m below today's. Off San Diego that put
the shoreline kilometres to the west, on what is now the continental shelf. As the ice
melted, the Pacific climbed back across that shelf and drowned the river valleys that
became San Diego Bay, Mission Bay and the coastal lagoons.

This map renders land and seafloor together as one 3D surface (topo-bathymetry) and
colors every point on the shelf by the date the rising sea reached it, read off a
global mean sea-level curve. Bathymetry becomes a map of time: the outer edge of the
colored band is the ice-age shoreline, and isochrone lines trace the coast at
2,000-year steps.

This is an ordinary Python script that renders through Blender's Python module.

Requirements:
- bpy (``uv sync`` installs it; Python 3.11 to match Blender)
- Internet access to s3.amazonaws.com for the first run (tiles are cached)

Data:
- Elevation: AWS Terrain Tiles ("terrarium" encoding), a public mosaic of USGS 3DEP /
  SRTM on land and NOAA Coastal Relief Model / GEBCO bathymetry offshore.
  https://registry.opendata.aws/terrain-tiles/
- Sea level: an approximate global mean (eustatic) sea-level curve after Lambeck et
  al. (2014, PNAS 111:15296) and Fairbanks (1989, Nature 342:637), see SEA_LEVEL_CURVE.

Caveats, stated on the map's legend too: the curve is global, not local. Relative sea
level at San Diego also reflects glacial isostatic adjustment, slow tectonic uplift and
sediment deposited on the shelf since flooding, so ages are approximate, more so for
the last few thousand years where the curve is nearly flat.

Usage:
    python examples/san_diego_drowned_coast.py
    python examples/san_diego_drowned_coast.py --no-render      # data + 2D preview only
    python examples/san_diego_drowned_coast.py --samples 64 --width 1200 --height 1500
"""

import argparse
import io
import json
import logging
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
import rasterio
import requests
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from pyproj import Transformer
from rasterio import Affine
from scipy import ndimage

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from terrain_maker.terrain.core import (  # noqa: E402
    Terrain,
    load_dem_files,
    reproject_raster,
    flip_raster,
    scale_elevation,
    clear_scene,
    setup_hdri_lighting,
    setup_render_settings,
    render_scene_to_file,
)
from terrain_maker.terrain.scene_setup import (  # noqa: E402
    frame_camera_to_objects,
    create_background_plane,
)
from terrain_maker.terrain.materials import apply_colormap_material  # noqa: E402
from terrain_maker.terrain import color_mapping  # noqa: E402,F401  registers custom cmaps

logger = logging.getLogger(__name__)

# =============================================================================
# CONFIGURATION
# =============================================================================

# (south, west, north, east): Oceanside to just south of Tijuana, Coronado Bank to
# the Cuyamaca foothills.
BBOX = (32.40, -117.62, 33.26, -116.86)
UTM_CRS = "EPSG:32611"
TILE_ZOOM = 12  # land: ~31 m pixels at this latitude
BATHY_ZOOM = 10  # deepest zoom whose tiles still carry seafloor depths (~120 m)
TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
DATA_DIR = project_root / "data" / "san_diego_topobathy"
TILE_CACHE = project_root / "data" / "cache" / "terrarium"
ELEV_SCALE = 0.0001  # scale_elevation factor used by the transform pipeline
MESH_SCALE_FACTOR = 100.0  # grid cells per Blender unit

# Global mean sea level (m relative to present) by age (thousand years before present).
# Approximate, after Lambeck et al. 2014 and Fairbanks 1989; includes the abrupt
# Meltwater Pulse 1A rise near 14.5 ka.
SEA_LEVEL_CURVE = [
    (21.0, -134.0), (20.0, -132.0), (19.0, -128.0), (18.0, -122.0), (17.0, -118.0),
    (16.0, -110.0), (15.0, -100.0), (14.7, -96.0), (14.3, -78.0), (13.5, -70.0),
    (12.5, -62.0), (11.7, -58.0), (11.0, -50.0), (10.0, -38.0), (9.0, -24.0),
    (8.0, -14.0), (7.0, -6.0), (6.0, -3.0), (4.0, -1.5), (2.0, -0.5), (0.0, 0.0),
]
LGM_SEA_LEVEL = min(sl for _, sl in SEA_LEVEL_CURVE)
ISOCHRONES_KA = (20, 16, 14, 12, 10, 8)

# Places to label: (text, lat, lon, kind). kind picks the label style.
PLACES = [
    ("Oceanside", 33.196, -117.380, "city"),
    ("Carlsbad", 33.158, -117.350, "city"),
    ("Escondido", 33.119, -117.086, "city"),
    ("Del Mar", 32.959, -117.265, "city"),
    ("La Jolla", 32.842, -117.274, "city"),
    ("San Diego", 32.716, -117.150, "city"),
    ("Tijuana", 32.515, -117.030, "city"),
    ("Point Loma", 32.672, -117.241, "feature"),
    ("San Diego Bay", 32.660, -117.140, "water"),
    ("Mission Bay", 32.785, -117.225, "water"),
    ("La Jolla Canyon", 32.860, -117.300, "sea"),
    ("Coronado Bank", 32.565, -117.350, "sea"),
    ("Islas Coronado", 32.415, -117.255, "sea"),
    ("Mt. Woodson", 33.009, -116.971, "feature"),
]


# =============================================================================
# DATA: terrarium tiles → GeoTIFF (EPSG:3857), cached
# =============================================================================

WEB_MERC_HALF = 20037508.342789244


def _lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return int(math.floor(x)), int(math.floor(y))


def _fetch_tile(z, x, y):
    path = TILE_CACHE / str(z) / str(x) / f"{y}.png"
    if not path.exists():
        url = TERRARIUM_URL.format(z=z, x=x, y=y)
        for attempt in range(1, 5):
            try:
                resp = requests.get(url, timeout=60)
                resp.raise_for_status()
                break
            except requests.exceptions.ConnectionError as err:
                if attempt == 4:
                    raise
                print(f"    WARNING: {url} failed ({type(err).__name__}), retry {attempt}/3")
                time.sleep(2 * attempt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resp.content)
    rgb = np.asarray(Image.open(io.BytesIO(path.read_bytes())).convert("RGB"), dtype=np.float32)
    return rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0


def _mosaic(zoom, x0, y0, x1, y1):
    rows = [np.hstack([_fetch_tile(zoom, x, y) for x in range(x0, x1 + 1)])
            for y in range(y0, y1 + 1)]
    return np.vstack(rows).astype(np.float32)


def build_topobathy_geotiff(bbox, land_zoom, bathy_zoom, out_path):
    """Mosaic terrarium tiles into one float32 topo-bathymetric GeoTIFF in EPSG:3857.

    The public tiles carry seafloor depths only up to zoom 10; from zoom 11 on, the
    ocean is flat 0. So land comes from ``land_zoom`` and every cell that is exactly
    within 1 m of 0 and connected to open water takes the (bilinearly upsampled) ``bathy_zoom`` depth instead, kept
    strictly below sea level.
    """
    if out_path.exists():
        print(f"  Using cached {out_path}")
        return out_path
    south, west, north, east = bbox
    x0, y0 = _lonlat_to_tile(west, north, land_zoom)
    x1, y1 = _lonlat_to_tile(east, south, land_zoom)
    print(f"  Fetching {(x1 - x0 + 1) * (y1 - y0 + 1)} land tiles at z{land_zoom}...")
    land = _mosaic(land_zoom, x0, y0, x1, y1)

    k = 2 ** (land_zoom - bathy_zoom)
    bx0, by0, bx1, by1 = x0 // k, y0 // k, x1 // k, y1 // k
    print(f"  Fetching {(bx1 - bx0 + 1) * (by1 - by0 + 1)} bathymetry tiles at z{bathy_zoom}...")
    bathy = _mosaic(bathy_zoom, bx0, by0, bx1, by1)
    bathy = ndimage.zoom(bathy, k, order=1, grid_mode=True, mode="nearest")
    r_off, c_off = (y0 - by0 * k) * 256, (x0 - bx0 * k) * 256
    bathy = bathy[r_off:r_off + land.shape[0], c_off:c_off + land.shape[1]]

    # At land_zoom the sea surface is ~0 m but not exactly 0 (tiny +/- values, and
    # bays sit a few decimetres up), so take near-zero cells connected to open water.
    near_zero, _ = ndimage.label(np.abs(land) < 1.0)
    open_water = np.unique(near_zero[(bathy < -50) & (near_zero > 0)])
    sea = np.isin(near_zero, open_water)
    if bathy.min() >= 0:
        raise RuntimeError(f"z{bathy_zoom} tiles carry no bathymetry for {bbox}")
    mosaic = np.where(sea, np.minimum(bathy, -0.5), land).astype(np.float32)
    print(f"  {sea.mean():.0%} of cells take z{bathy_zoom} depths")

    tile_m = 2 * WEB_MERC_HALF / 2 ** land_zoom
    px = tile_m / 256.0
    transform = Affine(px, 0.0, -WEB_MERC_HALF + x0 * tile_m,
                       0.0, -px, WEB_MERC_HALF - y0 * tile_m)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", driver="GTiff", height=mosaic.shape[0],
                       width=mosaic.shape[1], count=1, dtype="float32",
                       crs="EPSG:3857", transform=transform, compress="deflate") as dst:
        dst.write(mosaic, 1)
    print(f"  Wrote {out_path} {mosaic.shape}, {mosaic.min():.0f} to {mosaic.max():.0f} m")
    return out_path


def crop_to_bbox(dem, transform, bbox):
    """Crop an EPSG:3857 grid to a WGS84 bbox."""
    south, west, north, east = bbox
    to_merc = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    (mx0, mx1), (my0, my1) = to_merc.transform([west, east], [south, north])
    inv = ~transform
    c0, r0 = inv * (mx0, my1)
    c1, r1 = inv * (mx1, my0)
    r0, r1, c0, c1 = int(r0), int(math.ceil(r1)), int(c0), int(math.ceil(c1))
    ox, oy = transform * (c0, r0)
    return dem[r0:r1, c0:c1].copy(), Affine(transform.a, 0, ox, 0, transform.e, oy)


# =============================================================================
# SEA LEVEL → FLOOD AGE
# =============================================================================


def flood_age_ka(elev_m):
    """Age (ka) at which global sea level rose past this elevation; NaN where never dry."""
    ages = np.array([a for a, _ in SEA_LEVEL_CURVE])[::-1]
    levels = np.array([s for _, s in SEA_LEVEL_CURVE])[::-1]
    order = np.argsort(levels)
    age = np.interp(elev_m, levels[order], ages[order])
    age = np.where((elev_m < LGM_SEA_LEVEL) | (elev_m >= 0), np.nan, age)
    return age


# =============================================================================
# COLOR
# =============================================================================

# Land: muted, light, monotonic-luminance ramp so the shelf is the loudest thing.
LAND_CMAP = LinearSegmentedColormap.from_list("sd_land", [
    (0.00, (0.53, 0.55, 0.47)),  # coastal mesa sage
    (0.25, (0.62, 0.61, 0.50)),  # chaparral olive
    (0.55, (0.72, 0.67, 0.55)),  # dry foothill tan
    (0.80, (0.80, 0.76, 0.67)),  # granite
    (1.00, (0.90, 0.88, 0.83)),  # peaks
])
# Deep ocean, never exposed: dark slate that deepens with depth.
DEEP_CMAP = LinearSegmentedColormap.from_list("sd_deep", [
    (0.0, (0.04, 0.06, 0.12)),
    (1.0, (0.13, 0.20, 0.30)),
])
AGE_CMAP_NAME = "inferno"  # viridis family: old = deep violet, recent = pale gold
AGE_CMAP_RANGE = (0.22, 0.95)
ISOCHRONE_RGB = (0.98, 0.96, 0.90)
COAST_RGB = (1.0, 1.0, 1.0)


def _ocean_connected(elev_m):
    """Below-sea-level cells connected to the open ocean (left/bottom edges)."""
    below = elev_m < 0
    labels, _ = ndimage.label(below)
    edge = np.concatenate([labels[:, 0], labels[0, :], labels[-1, :]])
    keep = np.unique(edge[edge > 0])
    return np.isin(labels, keep)


def _contour_mask(field, level, region):
    """Cells inside region where field crosses `level` with a 4-neighbour."""
    above = field >= level
    edge = np.zeros_like(above)
    edge[:-1, :] |= above[:-1, :] != above[1:, :]
    edge[:, :-1] |= above[:, :-1] != above[:, 1:]
    return edge & region


def drowned_coast_colors(dem_scaled, land_max_m=1600.0, deep_min_m=-1400.0):
    """Color function for Terrain.set_color_mapping (receives the scaled DEM)."""
    elev = dem_scaled / ELEV_SCALE
    ocean = _ocean_connected(elev)
    land = ~ocean
    shelf = ocean & (elev >= LGM_SEA_LEVEL)
    deep = ocean & (elev < LGM_SEA_LEVEL)

    rgb = np.zeros((*elev.shape, 3), dtype=np.float32)
    t_land = np.clip(elev / land_max_m, 0, 1) ** 0.7
    rgb[land] = LAND_CMAP(t_land[land])[:, :3]

    t_deep = np.clip((elev - deep_min_m) / (LGM_SEA_LEVEL - deep_min_m), 0, 1)
    rgb[deep] = DEEP_CMAP(t_deep[deep])[:, :3]

    age = flood_age_ka(np.minimum(elev, -1e-3))
    lo, hi = AGE_CMAP_RANGE
    t_age = lo + (hi - lo) * (1.0 - np.clip(age / 21.0, 0, 1))
    rgb[shelf] = colormaps[AGE_CMAP_NAME](t_age[shelf])[:, :3]

    for ka in ISOCHRONES_KA:
        level = float(np.interp(ka, *zip(*sorted(SEA_LEVEL_CURVE))))
        line = _contour_mask(elev, level, ocean)
        rgb[line] = 0.55 * rgb[line] + 0.45 * np.array(ISOCHRONE_RGB)

    lgm_line = _contour_mask(elev, LGM_SEA_LEVEL, ocean)
    rgb[lgm_line] = np.array(ISOCHRONE_RGB)
    coast = ndimage.binary_dilation(ocean) & land
    rgb[coast] = COAST_RGB

    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


# =============================================================================
# PIPELINE
# =============================================================================


def build_terrain(dem, transform, target_vertices):
    terrain = Terrain(dem, transform, dem_crs="EPSG:3857")
    terrain.configure_for_target_vertices(target_vertices, method="average")
    terrain.add_transform(reproject_raster(src_crs="EPSG:3857", dst_crs=UTM_CRS, num_threads=4))
    terrain.add_transform(flip_raster(axis="horizontal"))
    terrain.add_transform(scale_elevation(scale_factor=ELEV_SCALE))
    terrain.apply_transforms()
    terrain.set_color_mapping(drowned_coast_colors, source_layers=["dem"])
    return terrain


def write_preview(terrain, path):
    """2D preview of the color grid with a simple hillshade (no Blender)."""
    from matplotlib.colors import LightSource
    dem = terrain.data_layers["dem"]["transformed_data"] / ELEV_SCALE
    colors = drowned_coast_colors(dem * ELEV_SCALE).astype(np.float32) / 255
    shade = LightSource(azdeg=315, altdeg=35).hillshade(np.nan_to_num(dem), vert_exag=3, dx=60, dy=60)
    img = colors * (0.55 + 0.45 * shade[..., None])
    Image.fromarray((np.flipud(img) * 255).astype(np.uint8)).save(path)
    print(f"  Preview: {path}")


def geo_to_image(terrain, mesh, camera, lat, lon):
    """Pixel fraction (x, y from top-left) of a WGS84 point in the rendered frame."""
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    ux, uy = to_utm.transform(lon, lat)
    dem_info = terrain.data_layers["dem"]
    col, row = ~dem_info["transformed_transform"] * (ux, uy)
    r, c = int(round(row)), int(round(col))
    hit = np.nonzero((terrain.y_valid == r) & (terrain.x_valid == c))[0]
    if hit.size == 0:
        raise ValueError(f"({lat}, {lon}) is outside the mesh (grid cell {r}, {c})")
    world = mesh.matrix_world @ mesh.data.vertices[int(hit[0])].co
    ndc = world_to_camera_view(bpy.context.scene, camera, world)
    return ndc.x, 1.0 - ndc.y


# =============================================================================
# POSTER: title, legend (the sea-level curve is the color key), labels, credits
# =============================================================================

FONT_DIR = Path("/usr/share/fonts/opentype/inter")
INK = (236, 232, 222)
INK_MUTED = (160, 166, 176)
LABEL_STYLE = {  # kind: (font file, size, fill, uppercase, letter spacing)
    "city": ("Inter-SemiBold.otf", 40, (250, 248, 242), False, 0),
    "feature": ("Inter-Medium.otf", 32, (235, 230, 218), False, 0),
    "water": ("Inter-MediumItalic.otf", 32, (255, 226, 170), False, 0),
    "sea": ("Inter-MediumItalic.otf", 34, (190, 205, 225), False, 0),
}


def _font(name, size):
    path = FONT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Poster font not found: {path}")
    from PIL import ImageFont
    return ImageFont.truetype(str(path), size)


def _legend_png(path, width_px, height_px, bg_rgb, dpi=200):
    """Sea-level curve whose filled area is colored by flood age: the map's color key."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg = "#%02x%02x%02x" % tuple(bg_rgb)
    ages = np.linspace(21, 0, 600)
    curve = np.interp(ages, *zip(*sorted(SEA_LEVEL_CURVE)))
    lo, hi = AGE_CMAP_RANGE
    cmap = colormaps[AGE_CMAP_NAME]

    fig, ax = plt.subplots(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    floor = -140
    from matplotlib.patches import Polygon
    gradient = (lo + (hi - lo) * (1 - ages / 21))[None, :]
    img = ax.imshow(gradient, cmap=cmap, vmin=0, vmax=1, aspect="auto",
                    extent=(21, 0, floor, 12), interpolation="bilinear")
    area = Polygon(np.column_stack([np.r_[ages, 0, 21], np.r_[curve, floor, floor]]),
                   closed=True, transform=ax.transData, facecolor="none", edgecolor="none")
    ax.add_patch(area)
    img.set_clip_path(area)
    ax.plot(ages, curve, color="#f3efe6", lw=1.2)
    ax.axhline(0, color="#a0a6b0", lw=0.6, ls=(0, (2, 3)))
    ax.set_xlim(21, 0)
    ax.set_ylim(floor, 12)
    ax.set_xticks([20, 16, 12, 8, 4, 0])
    ax.set_xticklabels(["20,000\nyears ago", "16,000", "12,000", "8,000", "4,000", "today"])
    ax.set_yticks([-120, -80, -40, 0])
    ax.set_yticklabels(["−120 m", "−80 m", "−40 m", "0 m"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#4a5262")
    ax.tick_params(colors="#b4bac4", labelsize=10, length=0, pad=5)
    ax.grid(axis="y", color="#505a6c", lw=0.5)
    ax.set_axisbelow(True)
    ax.annotate("Meltwater Pulse 1A\n~18 m in ~400 years", xy=(14.5, -87), xytext=(12.6, -118),
                color="#e8e4da", fontsize=9.5, ha="left",
                arrowprops=dict(arrowstyle="-", color="#e8e4da", lw=0.6))
    ax.set_title("Global sea level since the last ice age  ·  color = when the sea reached that depth",
                 color="#e8e4da", fontsize=11.5, loc="left", pad=10)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, facecolor=bg)
    plt.close(fig)


def _scale_px_per_m(labels):
    """Image pixels per metre, from label pairs' pixel and geodesic distances."""
    from pyproj import Geod
    geod = Geod(ellps="WGS84")
    where = {text: (lat, lon) for text, lat, lon, _ in PLACES}
    for lab in labels:
        lab["lat"], lab["lon"] = where[lab["text"]]
    ratios = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            _, _, d = geod.inv(a["lon"], a["lat"], b["lon"], b["lat"])
            px = math.hypot(a["px"] - b["px"], a["py"] - b["py"])
            if d > 20_000:
                ratios.append(px / d)
    return float(np.median(ratios)), float(np.std(ratios) / np.median(ratios))


def compose_poster(output_dir):
    from PIL import ImageDraw

    render = Image.open(output_dir / "drowned_coast_render.png").convert("RGB")
    labels = json.loads((output_dir / "labels.json").read_text())
    meta = json.loads((output_dir / "meta.json").read_text())
    rw, rh = render.size
    bg = render.getpixel((4, 4))

    margin, top, bottom = 200, 560, 1000
    W, H = rw + 2 * margin, rh + top + bottom
    poster = Image.new("RGB", (W, H), bg)
    poster.paste(render, (margin, top))
    draw = ImageDraw.Draw(poster)

    # Title block
    draw.text((margin, 170), "THE DROWNED COAST", font=_font("InterDisplay-Bold.otf", 150),
              fill=INK)
    draw.text((margin, 350), "San Diego, and the shore the Pacific swallowed after the last ice age",
              font=_font("Inter-Light.otf", 58), fill=INK)
    draw.text((margin, 440),
              "Seafloor colored by when the rising sea flooded it.  "
              "Every warm-colored patch below was dry land 20,000 years ago.",
              font=_font("Inter-Regular.otf", 36), fill=INK_MUTED)

    # Place labels (dot + text with a soft halo)
    for lab in labels:
        lab["px"], lab["py"] = margin + lab["x"] * rw, top + lab["y"] * rh
        fname, size, fill, upper, _ = LABEL_STYLE[lab["kind"]]
        font = _font(fname, size)
        text = lab["text"].upper() if upper else lab["text"]
        x, y = lab["px"], lab["py"]
        if lab["kind"] == "city":
            draw.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(250, 248, 242), outline=(20, 20, 24), width=3)
            anchor, x = "lm", x + 16
        else:
            anchor = "mm"
        draw.text((x, y), text, font=font, fill=fill, anchor=anchor,
                  stroke_width=5, stroke_fill=(12, 14, 20))

    # Callout on the most surprising thing in the frame
    cb = next(l for l in labels if l["text"] == "Coronado Bank")
    note = "an island at the\nglacial maximum"
    draw.multiline_text((cb["px"], cb["py"] + 30), note, font=_font("Inter-Italic.otf", 27),
                        fill=(200, 210, 228), anchor="ma", align="center",
                        stroke_width=4, stroke_fill=(12, 14, 20))

    # Scale bar and north arrow, bottom-left of the map
    px_per_m, spread = _scale_px_per_m(labels)
    if spread > 0.02:
        raise RuntimeError(f"Label positions disagree on map scale ({spread:.1%}); check geo_to_image")
    bar_m = 10_000
    x0, y0 = margin + 70, top + rh - 110
    x1 = x0 + bar_m * px_per_m
    draw.rectangle([x0, y0, (x0 + x1) / 2, y0 + 12], fill=INK)
    draw.rectangle([(x0 + x1) / 2, y0, x1, y0 + 12], outline=INK, width=3)
    small = _font("Inter-Medium.otf", 28)
    for xx, t in ((x0, "0"), ((x0 + x1) / 2, "5"), (x1, "10 km")):
        draw.text((xx, y0 - 14), t, font=small, fill=INK, anchor="mb",
                  stroke_width=4, stroke_fill=(12, 14, 20))
    nx, ny = x0 + 20, y0 - 210
    draw.polygon([(nx, ny), (nx - 22, ny + 70), (nx, ny + 52), (nx + 22, ny + 70)], fill=INK)
    draw.text((nx, ny + 80), "N", font=small, fill=INK, anchor="ma")

    # Legend
    legend_path = output_dir / "legend.png"
    _legend_png(legend_path, width_px=int(rw * 0.62), height_px=600, bg_rgb=bg)
    legend = Image.open(legend_path).convert("RGB")
    ly = top + rh + 70
    poster.paste(legend, (margin - 20, ly))

    # Key to the line work, right of the legend
    kx, ky = margin + int(rw * 0.66), ly + 40
    key_font = _font("Inter-Regular.otf", 30)
    draw.line([kx, ky + 18, kx + 70, ky + 18], fill=(255, 255, 255), width=5)
    draw.text((kx + 90, ky + 18), "today's coastline", font=key_font, fill=INK, anchor="lm")
    draw.line([kx, ky + 78, kx + 70, ky + 78], fill=(250, 245, 230), width=3)
    draw.text((kx + 90, ky + 78), "coast ~21,000 years ago (−134 m)", font=key_font, fill=INK, anchor="lm")
    draw.line([kx, ky + 138, kx + 70, ky + 138], fill=(200, 190, 175), width=2)
    draw.text((kx + 90, ky + 138), "coast every 2,000 years", font=key_font, fill=INK, anchor="lm")
    draw.rectangle([kx, ky + 180, kx + 70, ky + 216], fill=(26, 38, 58))
    draw.text((kx + 90, ky + 198), "deeper than the ice-age shore", font=key_font, fill=INK, anchor="lm")

    notes = (
        f"3D relief, vertical exaggeration {meta['vertical_exaggeration']:.1f}×. "
        "Elevation: AWS Terrain Tiles (USGS 3DEP on land; NOAA Coastal Relief Model / GEBCO offshore, "
        "~120 m). Sea level: approximate global curve after Lambeck et al. 2014 and Fairbanks 1989. "
        "Ages assume today's seafloor and a global curve: local isostatic rebound, tectonic uplift "
        "and post-flooding sediment are not modeled, so treat dates as approximate.  "
        "Made with terrain-maker."
    )
    import textwrap
    draw.multiline_text((margin, H - 210), "\n".join(textwrap.wrap(notes, 150)),
                        font=_font("Inter-Regular.otf", 25), fill=INK_MUTED, spacing=10)

    out = output_dir / "san_diego_drowned_coast_poster.png"
    poster.save(out)
    poster.convert("RGB").resize((W // 2, H // 2), Image.LANCZOS).save(
        output_dir / "san_diego_drowned_coast_poster_small.jpg", quality=90)
    print(f"Poster: {out} ({W}x{H})")
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--no-render", action="store_true", help="Data pipeline + 2D preview only")
    p.add_argument("--poster-only", action="store_true",
                   help="Re-compose the poster from an existing render, labels.json and meta.json")
    p.add_argument("--output-dir", type=Path, default=project_root / "examples" / "output" / "drowned_coast")
    p.add_argument("--target-vertices", type=int, default=3_000_000)
    p.add_argument("--height-scale", type=float, default=10.0)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--width", type=int, default=2400)
    p.add_argument("--height", type=int, default=3000)
    p.add_argument("--sun-azimuth", type=float, default=300.0)
    p.add_argument("--sun-elevation", type=float, default=22.0)
    p.add_argument("--sky-strength", type=float, default=0.2)
    p.add_argument("--sun-intensity", type=float, default=0.2)
    p.add_argument("--frame-padding", type=float, default=1.03)
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.poster_only:
        compose_poster(args.output_dir)
        return 0

    print("[1/5] Topo-bathymetry")
    fetch_bbox = (BBOX[0] - 0.02, BBOX[1] - 0.02, BBOX[2] + 0.02, BBOX[3] + 0.02)
    build_topobathy_geotiff(fetch_bbox, TILE_ZOOM, BATHY_ZOOM, DATA_DIR / f"topobathy_z{TILE_ZOOM}.tif")
    dem, tf = load_dem_files(DATA_DIR, pattern=f"topobathy_z{TILE_ZOOM}.tif")
    dem, tf = crop_to_bbox(dem, tf, BBOX)
    print(f"  DEM {dem.shape}, {np.nanmin(dem):.0f} to {np.nanmax(dem):.0f} m")

    print("[2/5] Terrain pipeline")
    terrain = build_terrain(dem, tf, args.target_vertices)
    print(f"  Transformed grid {terrain.data_layers['dem']['transformed_data'].shape}")
    write_preview(terrain, args.output_dir / "preview_2d.png")
    cell_m = abs(terrain.data_layers["dem"]["transformed_transform"].a)
    meta = {"cell_size_m": cell_m,
            "vertical_exaggeration": args.height_scale * ELEV_SCALE * MESH_SCALE_FACTOR * cell_m}
    (args.output_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"  Cell {cell_m:.1f} m, vertical exaggeration {meta['vertical_exaggeration']:.1f}x")
    if args.no_render:
        return 0

    print("[3/5] Mesh")
    clear_scene()
    mesh = terrain.create_mesh(scale_factor=MESH_SCALE_FACTOR, height_scale=args.height_scale,
                               center_model=True, boundary_extension=True,
                               base_depth=0.3, edge_base_material=(0.08, 0.09, 0.11))
    apply_colormap_material(mesh.data.materials[0], terrain_material="eggshell")

    print("[4/5] Scene")
    camera = frame_camera_to_objects([mesh], padding=1.0)
    corners = [mesh.matrix_world @ Vector(c) for c in mesh.bound_box]
    w = max(v.x for v in corners) - min(v.x for v in corners)
    h = max(v.y for v in corners) - min(v.y for v in corners)
    # Blender's ortho_scale spans the longer side of the frame
    if args.width >= args.height:
        span = max(w, h * args.width / args.height)
    else:
        span = max(h, w * args.height / args.width)
    camera.data.ortho_scale = span * args.frame_padding
    create_background_plane(camera, [mesh], color="#0B0F17", flat_color=True)
    setup_hdri_lighting(sun_elevation=args.sun_elevation, sun_rotation=args.sun_azimuth,
                        sun_intensity=args.sun_intensity, sky_strength=args.sky_strength, air_density=0.3)
    setup_render_settings(use_gpu=False, samples=args.samples, use_denoising=True,
                          denoiser="OPENIMAGEDENOISE")

    print("[5/5] Render")
    out = args.output_dir / "drowned_coast_render.png"
    render_scene_to_file(output_path=out, width=args.width, height=args.height,
                         file_format="PNG", color_mode="RGB", save_blend_file=False)
    print(f"Done: {out}")

    # After the render: world_to_camera_view reads the scene's output resolution, which
    # render_scene_to_file sets. Before it, Blender's default 1920x1080 frame skews y.
    labels = []
    for text, lat, lon, kind in PLACES:
        x, y = geo_to_image(terrain, mesh, camera, lat, lon)
        labels.append({"text": text, "x": x, "y": y, "kind": kind})
    (args.output_dir / "labels.json").write_text(json.dumps(labels, indent=1))
    compose_poster(args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
The Drowned Coast of San Diego — the seafloor colored by when the sea flooded it.

At the Last Glacial Maximum, about 21,000 years ago, so much water was locked in ice
sheets that global sea level stood roughly 130 m below today's. Off San Diego that put
the shoreline kilometres to the west, on what is now the continental shelf. As the ice
melted, the Pacific climbed back across that shelf and drowned the river valleys that
became San Diego Bay, Mission Bay and the coastal lagoons.

The poster shows that ice-age coast as a plain binary. The sea is drawn as flat water at
the ice-age level (-134 m), the shelf it exposed is colored amber as "dry then, seafloor
now", and today's coastline is a bold white line, so the lost land reads at a glance.
Amber steps show when each strip of shelf drowned, read off a global mean sea-level
curve.

With --web-dir, the script instead writes a glTF model of the true topo-bathymetry and
a metadata file for the three.js viewer in examples/web/drowned_coast, where a sea
surface rises through time over the same surface.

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
    python examples/san_diego_drowned_coast.py --web-dir examples/web/drowned_coast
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
from terrain_maker.terrain.web_export import mesh_to_glb  # noqa: E402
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
# USGS CoNED Southern California topo-bathymetric model (1 m, NAD83 / UTM 11N), from
# NOAA's open-data bucket. Multibeam and lidar seafloor, far sharper offshore than the
# ~120 m terrarium bathymetry. It stops near 117.05 W on land and at the Mexican border.
CONED_VRT = ("https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/"
             "CA_Southern_CoNED_DEM_2016_8658/CA_Southern_CoNED_DEM_2016_m8658_EPSG-26911.vrt")
HIRES_RES_M = 16.0  # merged grid spacing; CoNED is read from its 16 m overview
FEATHER_M = 3000.0  # width of the blend from CoNED into terrarium at CoNED's edges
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

# Heights are NAVD88, whose zero is not the sea: mean sea level at the San Diego tide gauge
# (NOAA 9410170) is 0.896 m above MLLW and NAVD88 zero is 0.132 m above it.
MEAN_SEA_NAVD88_M = 0.764

# CO2 in the air, ppm, by thousands of years ago. Ice-core means within 250 years of each
# millennium: Bereiter et al. 2015 (doi:10.1002/2014GL061957), as compiled at
# github.com/datasets/co2-ice-cores. Then ~1750 from the same record.
CO2_CURVE = [
    (21.0, 190.5), (20.0, 193.5), (19.0, 190.7), (18.0, 188.8), (17.0, 202.4), (16.0, 223.7),
    (15.0, 228.7), (14.0, 238.2), (13.0, 239.2), (12.0, 253.3), (11.0, 265.5), (10.0, 264.0),
    (9.0, 260.3), (8.0, 259.7), (7.0, 260.6), (6.0, 264.9), (5.0, 270.0), (4.0, 273.0),
    (3.0, 275.2), (2.0, 277.5), (1.0, 280.7), (0.28, 277.0),
]
CO2_NOW = {"ppm": 427, "year": 2025}   # NOAA GML, Mauna Loa annual mean

# Sea level at the San Diego tide gauge (PSMSL 158), m above 1995-2014, every ten years from
# 2020: median and likely range, with the scenario's CO2. From the IPCC AR6 projections
# (Garner et al. 2021, doi:10.5281/zenodo.5914709), full samples at
# gs://ar6-lsl-simulations-public-standard. Median: mean of the medium-confidence workflows'
# medians; range: their widest 17th-83rd percentiles. "Ice sheets fail fast" is the 83rd
# percentile with the low-confidence ice-sheet workflows included, which IPCC says cannot be
# ruled out. CO2: Meinshausen et al. 2020, as shipped with the FaIR 1.6.4 climate model.
FUTURE_YEARS = list(range(2020, 2151, 10))
_VERY_HIGH_PPM = [415, 452, 500, 563, 643, 744, 864, 998, 1135, 1269, 1398, 1519, 1632, 1737]
SAN_DIEGO_FUTURE = [
    {"name": "Low", "ssp": "SSP1-2.6",
     "ppm": [414, 440, 458, 469, 474, 473, 467, 457, 446, 436, 428, 422, 416, 411],
     "m": [.06, .10, .15, .20, .24, .30, .35, .40, .45, .51, .55, .60, .65, .70],
     "low": [.03, .07, .11, .15, .18, .21, .25, .28, .31, .33, .36, .39, .41, .43],
     "high": [.09, .14, .20, .27, .34, .42, .50, .59, .68, .76, .84, .93, 1.01, 1.09]},
    {"name": "Middle", "ssp": "SSP2-4.5",
     "ppm": [414, 444, 475, 507, 537, 564, 585, 598, 603, 606, 610, 615, 621, 626],
     "m": [.06, .10, .15, .21, .26, .32, .40, .47, .54, .61, .69, .76, .82, .89],
     "low": [.03, .07, .12, .15, .20, .24, .29, .34, .37, .42, .46, .50, .54, .58],
     "high": [.09, .14, .20, .28, .36, .45, .56, .68, .80, .91, 1.03, 1.14, 1.25, 1.37]},
    {"name": "Very high", "ssp": "SSP5-8.5", "ppm": _VERY_HIGH_PPM,
     "m": [.06, .11, .16, .23, .30, .39, .49, .61, .73, .83, .95, 1.06, 1.18, 1.28],
     "low": [.04, .08, .13, .17, .23, .29, .36, .43, .50, .58, .65, .73, .80, .86],
     "high": [.09, .14, .22, .31, .41, .54, .68, .85, 1.04, 1.23, 1.41, 1.59, 1.76, 1.93]},
    {"name": "Ice sheets fail fast", "ssp": "SSP5-8.5, low confidence", "ppm": _VERY_HIGH_PPM,
     "m": [.09, .16, .27, .41, .58, .80, 1.04, 1.32, 1.62, 1.92, 2.27, 3.07, 4.16, 5.34]},
]
# Average daily higher high tide above mean sea level at San Diego (NOAA 9410170)
HIGH_TIDE_M = 1.745 - 0.896
# Rise over the next 2,000 years by peak warming (IPCC AR6 WGI SPM B.5.4)
SEA_2000_YEARS = [
    {"name": "1.5 °C", "low": 2.0, "high": 3.0},
    {"name": "2 °C", "low": 2.0, "high": 6.0},
    {"name": "5 °C", "low": 19.0, "high": 22.0},
]
# Mid-Pliocene Warm Period, 3.3-3.0 million years ago (IPCC AR6 WGI Ch. 2)
PLIOCENE = {"ppm_low": 360, "ppm_high": 420, "low": 5.0, "high": 25.0}


def climate_meta():
    """The sea-level and CO2 record and projections, for the viewer's meta.json."""
    return {
        "sea_level_curve": [{"ka": a, "m": m} for a, m in sorted(SEA_LEVEL_CURVE)],
        "co2_curve": [{"ka": a, "ppm": c} for a, c in sorted(CO2_CURVE)],
        "co2_now": CO2_NOW,
        "mean_sea_elevation_m": MEAN_SEA_NAVD88_M,
        "future_years": FUTURE_YEARS,
        "san_diego_future": SAN_DIEGO_FUTURE,
        "high_tide_m": round(HIGH_TIDE_M, 3),
        "sea_2000_years": SEA_2000_YEARS,
        "pliocene": PLIOCENE,
    }

# Places to label: (text, lat, lon, kind, label_at). lat/lon is the feature itself;
# kind picks the label style. label_at, when given, is where the label goes instead
# (lat, lon), joined to the feature by a leader line, so the label does not hide a
# feature worth seeing.
PLACES = [
    ("Oceanside", 33.196, -117.380, "city", None),
    ("Carlsbad", 33.158, -117.350, "city", None),
    ("Escondido", 33.119, -117.086, "city", None),
    ("Del Mar", 32.959, -117.265, "city", None),
    ("La Jolla", 32.842, -117.274, "city", None),
    ("San Diego", 32.716, -117.150, "city", None),
    ("Tijuana", 32.515, -117.030, "city", None),
    ("Point Loma", 32.700, -117.243, "feature", (32.705, -117.335)),
    ("San Diego Bay", 32.660, -117.140, "water", None),
    ("Mission Bay", 32.785, -117.228, "water", (32.792, -117.325)),
    ("La Jolla Canyon", 32.872, -117.278, "sea", (32.905, -117.385)),
    ("Coronado Bank", 32.563, -117.353, "sea", (32.590, -117.470)),
    ("Islas Coronado", 32.418, -117.252, "sea", (32.440, -117.370)),
    ("Mt. Woodson", 33.009, -116.971, "feature", None),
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


def _bbox_grid_utm(bbox, res_m):
    """Transform and shape of a north-up UTM grid covering a WGS84 bbox."""
    south, west, north, east = bbox
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    xs, ys = to_utm.transform([west, east, west, east], [south, south, north, north])
    left, right, bottom, top = min(xs), max(xs), min(ys), max(ys)
    shape = (int(math.ceil((top - bottom) / res_m)), int(math.ceil((right - left) / res_m)))
    return Affine(res_m, 0, left, 0, -res_m, top), shape


def build_hires_topobathy(bbox, base_path, out_path, res_m=HIRES_RES_M, feather_m=FEATHER_M):
    """Merge CoNED (where it has data) over the terrarium mosaic on a UTM grid, cached.

    Inside CoNED's footprint its values are used; across feather_m from its edge they
    blend linearly into the terrarium mosaic, so there is no step at the seam.
    """
    from rasterio.warp import Resampling, reproject
    from rasterio.windows import from_bounds
    from terrain_maker.terrain._memory import EDT_DISTANCES_AND_INDICES, check_memory

    if out_path.exists():
        return out_path
    tf, shape = _bbox_grid_utm(bbox, res_m)
    left, top = tf.c, tf.f
    right, bottom = left + shape[1] * res_m, top - shape[0] * res_m

    base = np.full(shape, np.nan, dtype=np.float32)
    with rasterio.open(base_path) as src:
        reproject(rasterio.band(src, 1), base, dst_transform=tf, dst_crs=UTM_CRS,
                  resampling=Resampling.bilinear, dst_nodata=np.nan)
    if np.isnan(base).any():
        raise RuntimeError(f"{base_path} does not cover the bbox {bbox}")

    print(f"  Reading CoNED at {res_m:.0f} m (remote overviews)...")
    with rasterio.open("/vsicurl/" + CONED_VRT) as ds:
        win = from_bounds(left - 2 * res_m, bottom - 2 * res_m, right + 2 * res_m, top + 2 * res_m,
                          ds.transform).round_offsets().round_lengths()
        out_shape = (int(round(win.height / res_m)), int(round(win.width / res_m)))
        src = ds.read(1, window=win, out_shape=out_shape, boundless=True,
                      fill_value=ds.nodata, masked=True).filled(np.nan).astype(np.float32)
        src_tf = rasterio.windows.transform(win, ds.transform) * Affine.scale(
            win.width / out_shape[1], win.height / out_shape[0])
        src_crs = ds.crs
    coned = np.full(shape, np.nan, dtype=np.float32)
    reproject(src, coned, src_transform=src_tf, src_crs=src_crs, src_nodata=np.nan,
              dst_transform=tf, dst_crs=UTM_CRS, resampling=Resampling.bilinear, dst_nodata=np.nan)
    valid = np.isfinite(coned)
    if not valid.any():
        raise RuntimeError("CoNED returned no data inside the bbox")

    # Feather weight from the distance to CoNED's edge, at 1/4 resolution then upsampled
    coarse = valid[::4, ::4]
    check_memory(coarse.size, EDT_DISTANCES_AND_INDICES, "CoNED feather distance")
    dist = ndimage.distance_transform_edt(coarse) * 4 * res_m
    weight = ndimage.zoom(np.clip(dist / feather_m, 0, 1), 4, order=1, grid_mode=True,
                          mode="nearest")[:shape[0], :shape[1]]
    if weight.shape != shape:
        weight = np.pad(weight, [(0, shape[0] - weight.shape[0]), (0, shape[1] - weight.shape[1])],
                        mode="edge")
    weight = np.where(valid, weight, 0.0).astype(np.float32)
    merged = np.where(valid, weight * np.nan_to_num(coned) + (1 - weight) * base, base)
    print(f"  CoNED covers {valid.mean():.0%} of the grid; merged {shape} at {res_m:.0f} m")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", driver="GTiff", height=shape[0], width=shape[1], count=1,
                       dtype="float32", crs=UTM_CRS, transform=tf, compress="deflate",
                       predictor=3, tiled=True) as dst:
        dst.write(merged.astype(np.float32), 1)
    return out_path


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

# The ice-age world as land vs sea. Everything that was land at the glacial maximum,
# today's land and the drowned shelf alike, is colored by elevation on one continuous
# earth ramp, from deep copper at the ice-age shore (-134 m) to pale stone on the
# peaks, with luminance rising monotonically. The sea is blue. Today's coastline is a
# white line, and thin darker lines mark the coast at a few ages.
EARTH_CMAP = LinearSegmentedColormap.from_list("sd_earth", [
    (0.00, (0.55, 0.27, 0.12)),  # copper: the ice-age shore
    (0.36, (0.90, 0.62, 0.27)),  # amber: today's sea level
    (0.46, (0.82, 0.72, 0.48)),  # coastal mesa gold
    (0.72, (0.87, 0.81, 0.65)),  # foothill sand
    (1.00, (0.95, 0.93, 0.88)),  # granite peaks
])
SEA_LEVEL_T = 0.36  # EARTH_CMAP position of 0 m: the drowned shelf gets 0-0.36
LAND_MAX_M = 1600.0


def earth_t(elev_m):
    """EARTH_CMAP position for an elevation: piecewise, continuous at 0 m.

    The shelf (134 m of relief) gets as much of the ramp as land above sea level
    stretched by a power curve, so both read; the ramp has no gap or step at 0 m.
    """
    e = np.asarray(elev_m, dtype=np.float64)
    below = SEA_LEVEL_T * np.clip((e - LGM_SEA_LEVEL) / -LGM_SEA_LEVEL, 0, 1)
    above = SEA_LEVEL_T + (1 - SEA_LEVEL_T) * np.clip(e / LAND_MAX_M, 0, 1) ** 0.6
    return np.where(e < 0, below, above)


def earth_rgb(elev_m):
    """Color of ice-age land at an elevation in metres."""
    return np.asarray(EARTH_CMAP(earth_t(elev_m)))[..., :3]


# Ice-age sea: depth tint below the -134 m surface, shallow = lighter.
SEA_CMAP = LinearSegmentedColormap.from_list("sd_sea", [
    (0.0, (0.05, 0.12, 0.24)),
    (1.0, (0.16, 0.34, 0.52)),
])
ISOCHRONES_KA = (16.0, 14.0, 12.0, 10.0, 8.0)
COAST_RGB = (1.0, 1.0, 1.0)
CASING_RGB = (0.08, 0.07, 0.06)
ICE_COAST_RGB = (0.99, 0.93, 0.78)
COAST_ALPHA = 0.6  # opacity of the coastlines, so the ground shows through


def _ocean_connected(elev_m):
    """Below-sea-level cells connected to the open ocean (left/top/bottom edges)."""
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


def classify(seafloor_m):
    """Masks for today's land, lost (drowned) land and the ice-age sea."""
    ocean = _ocean_connected(seafloor_m)
    land = ~ocean
    lost = ocean & (seafloor_m >= LGM_SEA_LEVEL)
    sea = ocean & ~lost
    return land, lost, sea


def _over(under, line_rgb, alpha):
    """Colors with a line laid over them at the given opacity."""
    return (1 - alpha) * under + alpha * np.asarray(line_rgb)


def ground_colors(dem_scaled, seafloor_m, deep_min_m=-1000.0):
    """Elevation colors alone, as float RGB, with no shorelines drawn.

    The web viewer uses this: its colors never change, and it draws the one moving
    shoreline itself.

    dem_scaled is the mesh surface (scaled, with the sea clamped flat at the ice-age
    level); seafloor_m is today's unclamped seafloor in metres, aligned to the DEM.
    """
    if dem_scaled.shape != seafloor_m.shape:
        raise ValueError(f"DEM {dem_scaled.shape} and seafloor {seafloor_m.shape} grids differ")
    elev = seafloor_m
    land, lost, sea = classify(elev)

    rgb = np.zeros((*elev.shape, 3), dtype=np.float32)
    ever_land = land | lost
    # Today's land takes its height from the mesh surface; the shelf from the seafloor
    height = np.where(land, dem_scaled / ELEV_SCALE, elev)
    rgb[ever_land] = earth_rgb(height[ever_land])

    t_sea = np.clip((elev - deep_min_m) / (LGM_SEA_LEVEL - deep_min_m), 0, 1) ** 1.5
    rgb[sea] = SEA_CMAP(t_sea[sea])[:, :3]
    return np.clip(rgb, 0, 1)


def drowned_coast_colors(dem_scaled, seafloor_m):
    """ground_colors plus the poster's fixed lines: past shorelines and today's coast."""
    rgb = ground_colors(dem_scaled, seafloor_m)
    elev = seafloor_m
    land, lost, sea = classify(elev)

    for ka in ISOCHRONES_KA:
        level = float(np.interp(ka, *zip(*sorted(SEA_LEVEL_CURVE))))
        line = _contour_mask(elev, level, lost)
        rgb[line] = 0.82 * rgb[line]

    ice_coast = ndimage.binary_dilation(sea) & lost
    rgb[ice_coast] = _over(rgb[ice_coast], ICE_COAST_RGB, COAST_ALPHA)

    # Today's shoreline: 3 cells of white on the land side, cased in dark on both sides.
    coast = ndimage.binary_dilation(lost | sea, iterations=3) & land
    casing = (ndimage.binary_dilation(coast, iterations=1) & ~coast)
    rgb[casing] = _over(rgb[casing], CASING_RGB, 0.35)
    rgb[coast] = _over(rgb[coast], COAST_RGB, COAST_ALPHA)

    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


# =============================================================================
# PIPELINE
# =============================================================================


def build_terrain(dem, transform, crs, target_vertices, flat_ice_age_sea, color_func):
    """Terrain whose seafloor is kept as a "seafloor" layer in metres.

    flat_ice_age_sea=True clamps the mesh surface at the ice-age sea level (the poster);
    False keeps the true seafloor, for the web viewers.
    """
    surface = np.maximum(dem, LGM_SEA_LEVEL) if flat_ice_age_sea else dem
    terrain = Terrain(surface, transform, dem_crs=crs)
    terrain.configure_for_target_vertices(target_vertices, method="average")
    if crs != UTM_CRS:
        terrain.add_transform(reproject_raster(src_crs=crs, dst_crs=UTM_CRS, num_threads=4))
    terrain.add_transform(flip_raster(axis="horizontal"))
    terrain.add_transform(scale_elevation(scale_factor=ELEV_SCALE))
    terrain.apply_transforms()
    terrain.add_data_layer("seafloor", dem, transform, crs=crs, target_layer="dem")
    check_alignment(terrain)
    terrain.set_color_mapping(color_func, source_layers=["dem", "seafloor"])
    return terrain


def _layer_array(terrain, name):
    layer = terrain.data_layers[name]
    return layer["transformed_data"] if layer.get("transformed") else layer["data"]


def check_alignment(terrain):
    """The seafloor layer must sit on the DEM's grid: unshifted, it should match the
    surface better than when shifted by one cell in any direction (where unclamped).
    Resampling differences (averaged DEM vs bilinear layer) set the floor, not zero."""
    surface = _layer_array(terrain, "dem") / ELEV_SCALE
    seafloor = _layer_array(terrain, "seafloor")
    if surface.shape != seafloor.shape:
        raise RuntimeError(f"seafloor layer {seafloor.shape} != dem {surface.shape}")

    def mismatch(dr, dc):
        a = surface[1:-1, 1:-1]
        b = seafloor[1 + dr:seafloor.shape[0] - 1 + dr, 1 + dc:seafloor.shape[1] - 1 + dc]
        ok = np.isfinite(a) & np.isfinite(b) & (b > LGM_SEA_LEVEL + 20) & (a > LGM_SEA_LEVEL + 20)
        if not ok.any():
            raise RuntimeError("No cells above the ice-age sea to compare")
        return float(np.median(np.abs(a[ok] - b[ok])))

    here = mismatch(0, 0)
    shifted = min(mismatch(dr, dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)))
    if here >= shifted:
        raise RuntimeError(f"seafloor layer is misaligned with the DEM: median |diff| {here:.1f} m "
                           f"in place vs {shifted:.1f} m shifted one cell")
    print(f"  Seafloor layer aligned (median |diff| {here:.2f} m; {shifted:.2f} m shifted)")


def write_preview(terrain, path):
    """2D preview of the color grid with a simple hillshade (no Blender)."""
    from matplotlib.colors import LightSource
    dem = _layer_array(terrain, "dem")
    seafloor = _layer_array(terrain, "seafloor")
    colors = drowned_coast_colors(dem, seafloor).astype(np.float32) / 255
    shade = LightSource(azdeg=315, altdeg=35).hillshade(
        np.nan_to_num(dem / ELEV_SCALE), vert_exag=3, dx=60, dy=60)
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
    "water": ("Inter-MediumItalic.otf", 32, (250, 248, 242), False, 0),
    "sea": ("Inter-MediumItalic.otf", 34, (190, 205, 225), False, 0),
}


def _font(name, size):
    path = FONT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Poster font not found: {path}")
    from PIL import ImageFont
    return ImageFont.truetype(str(path), size)


def _legend_png(path, width_px, height_px, bg_rgb, dpi=200):
    """CO2 above sea level, from three million years ago to 2,000 years from now.

    The sea-level fill uses the map's elevation ramp: each depth drowned when the curve
    rose past it, so the fill reads as the map's colors by age. The columns have their own
    time scales; each row shares one value axis.
    """
    from matplotlib.figure import Figure
    from matplotlib.patches import Polygon

    bg = "#%02x%02x%02x" % tuple(bg_rgb)
    ink, mute, blue = "#f3efe6", "#b4bac4", "#6fb0e6"
    ages = np.linspace(21, 0, 600)
    curve = np.interp(ages, *zip(*sorted(SEA_LEVEL_CURVE)))
    fig = Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor(bg)
    ax = fig.subplots(2, 4, sharex="col", gridspec_kw={
        "width_ratios": [1.1, 4.6, 3.9, 2.0], "height_ratios": [1, 1.35], "wspace": 0.17, "hspace": 0.30})
    fig.subplots_adjust(left=0.065, right=0.995, top=0.90, bottom=0.115)
    for a in ax.flat:
        a.set_facecolor(bg)
        for side in ("top", "right", "left"):
            a.spines[side].set_visible(False)
        a.spines["bottom"].set_color("#4a5262")
        a.tick_params(colors=mute, labelsize=9, length=0, pad=5)
        a.grid(axis="y", color="#566076", lw=0.5)
        a.set_axisbelow(True)
    air, sea = ax
    floor = -140
    for k in range(4):
        air[k].set_ylim(0, 1300)
        air[k].set_yticks([0, 400, 800, 1200])
        air[k].set_yticklabels(["0", "400", "800", "1,200 ppm"] if k == 0 else [])
        if k != 2:
            sea[k].set_ylim(floor, 30)
            sea[k].set_yticks([-120, -80, -40, 0])
            sea[k].set_yticklabels(["−120 m", "−80 m", "−40 m", "0 m"] if k == 0 else [])
    head = dict(color=ink, fontsize=11, loc="left", pad=7)
    air[1].set_title("Carbon dioxide in the air", **head)
    sea[1].set_title("Sea level  ·  fill uses the map's colors", **head)
    text = dict(color=ink, fontsize=9, va="center")

    air[0].plot([0.5, 0.5], [PLIOCENE["ppm_low"], PLIOCENE["ppm_high"]], color=ink, lw=5, solid_capstyle="butt")
    air[0].text(0.5, 500, f"{PLIOCENE['ppm_low']}–{PLIOCENE['ppm_high']}", ha="center", **text)
    sea[0].plot([0.5, 0.5], [PLIOCENE["low"], PLIOCENE["high"]], color=blue, lw=5, solid_capstyle="butt")
    sea[0].text(0.5, -10, f"+{PLIOCENE['low']:.0f} to {PLIOCENE['high']:.0f} m", ha="center", **text)
    sea[0].set_xlim(0, 1)
    sea[0].set_xticks([0.5])
    sea[0].set_xticklabels(["3 million\nyears ago"])

    air[1].plot(*zip(*(CO2_CURVE + [(0.0, CO2_NOW["ppm"])])), color=ink, lw=1.4)
    air[1].plot(0, CO2_NOW["ppm"], "o", color=ink, ms=5, clip_on=False, zorder=5)
    air[1].text(0.35, CO2_NOW["ppm"] + 95, f"now {CO2_NOW['ppm']}", ha="right", fontweight="bold", **text)
    air[1].text(20.8, 285, "ice age 190", ha="left", **text)
    air[1].text(7, 370, "before industry 280", ha="center", **text)
    img = sea[1].imshow(earth_rgb(np.linspace(floor, 12, 400))[:, None, :], aspect="auto",
                        extent=(21, 0, floor, 12), origin="lower", interpolation="bilinear",
                        zorder=2)
    area = Polygon(np.column_stack([np.r_[ages, 0, 21], np.r_[curve, floor, floor]]), closed=True,
                   transform=sea[1].transData, facecolor="none", edgecolor="none")
    sea[1].add_patch(area)
    img.set_clip_path(area)
    sea[1].plot(ages, curve, color=ink, lw=1.4)
    sea[1].plot(0, 0, "o", color=ink, ms=5, clip_on=False, zorder=5)
    sea[1].text(20.8, -118, "−134 m", ha="left", **text)
    sea[1].set_ylim(floor, 30)
    sea[1].set_xlim(21, 0)
    sea[1].set_xticks([20, 15, 10, 5, 0.6])
    sea[1].set_xticklabels(["20,000\nyears ago", "15,000", "10,000", "5,000", "today"])

    x = np.arange(3)
    tones = ["#a9cdec", "#6fb0e6", "#3f86d0", "#f0a860"]
    names = ["low emissions", "middle", "very high", "very high, and ice sheets fail fast"]
    middle = SAN_DIEGO_FUTURE[1]
    sea[2].fill_between(FUTURE_YEARS, middle["low"], middle["high"], color=tones[1], alpha=0.16, lw=0)
    for r, tone, name in zip(SAN_DIEGO_FUTURE, tones, names):
        fast = "low" not in r
        sea[2].plot(FUTURE_YEARS, r["m"], color=tone, lw=1.8, ls=(0, (4, 2)) if fast else "-")
        if not fast:
            air[2].plot(FUTURE_YEARS, r["ppm"], color=tone, lw=1.6)
            up = {"low emissions": -95, "middle": 95, "very high": 0}[name]
            yr = 2077 if name == "very high" else 2134
            air[2].text(yr, np.interp(yr, FUTURE_YEARS, r["ppm"]) + up, f"{name}  {r['ppm'][8]:,}", color=ink,
                        fontsize=9, ha="right", va="center")
    sea[2].text(2101, 2.05, names[3], color=ink, fontsize=9, ha="right", va="center")
    for yr in (2050, 2100):
        k = FUTURE_YEARS.index(yr)
        a, b = SAN_DIEGO_FUTURE[0]["m"][k], SAN_DIEGO_FUTURE[2]["m"][k]
        sea[2].text(yr, -0.16, f"+{a:.1f} to {b:.1f} m" if round(a, 1) != round(b, 1) else f"+{a:.1f} m",
                    color=ink, fontsize=9, ha="center", va="center")
    sea[2].set_ylim(-0.3, 2.5)
    sea[2].set_yticks([0, 1, 2])
    sea[2].set_yticklabels(["0", "1", "2 m"])
    sea[2].tick_params(axis="y", pad=2)
    sea[2].set_xlim(2020, 2135)
    sea[2].set_xticks([2025, 2050, 2075, 2100, 2125])
    air[2].set_title("The next century  ·  labels give 2100", **head)
    sea[2].set_title("San Diego, up close: new scale", **head)
    for k, r in enumerate(SEA_2000_YEARS):
        sea[3].plot([k, k], [r["low"], r["high"]], color=blue, lw=5, solid_capstyle="butt")
        sea[3].text(k, -12, f"+{r['low']:.0f}–{r['high']:.0f} m", ha="center", **text)
    sea[3].set_xlim(-0.6, 2.6)
    sea[3].set_xticks(x)
    sea[3].set_xticklabels([r["name"] + ("\nof warming" if k == 1 else "") for k, r in enumerate(SEA_2000_YEARS)])
    air[3].grid(False)
    air[3].spines["bottom"].set_visible(False)
    air[3].set_title("Over 2,000 years", **head)
    air[3].text(-0.55, 1090, "Ice sheets take centuries to\nanswer the air. The sea has\nnot caught up with today's\nCO₂ yet.",
                color=mute, fontsize=9, va="top", linespacing=1.4)
    fig.savefig(path, facecolor=bg)


def _image_affine(anchors, max_residual_px=2.0):
    """Least-squares affine from UTM metres to render pixels, from projected anchors.

    The camera looks straight down orthographically, so the mapping is exactly affine;
    a residual above max_residual_px means it is not, and positions would be wrong.
    Returns a function (lat, lon) -> (x_px, y_px) and the pixels per metre.
    """
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    utm = np.array([to_utm.transform(a["lon"], a["lat"]) for a in anchors])
    A = np.column_stack([utm, np.ones(len(utm))])
    B = np.array([[a["x"], a["y"]] for a in anchors])
    M, *_ = np.linalg.lstsq(A, B, rcond=None)
    resid = float(np.abs(A @ M - B).max())
    if resid > max_residual_px:
        raise RuntimeError(f"Label anchors are not an affine image of the map (max residual "
                           f"{resid:.1f} px); is the camera still straight down?")

    def to_px(lat, lon):
        x, y = to_utm.transform(lon, lat)
        return tuple(np.array([x, y, 1.0]) @ M)

    return to_px, float(np.sqrt(abs(np.linalg.det(M[:2, :2]))))


def compose_poster(output_dir):
    from PIL import ImageDraw

    render = Image.open(output_dir / "drowned_coast_render.png").convert("RGB")
    meta = json.loads((output_dir / "meta.json").read_text())
    rw, rh = render.size
    bg = render.getpixel((4, 4))

    margin, top, bottom = 200, 560, 1330
    W, H = rw + 2 * margin, rh + top + bottom
    poster = Image.new("RGB", (W, H), bg)
    poster.paste(render, (margin, top))
    draw = ImageDraw.Draw(poster)

    # Title block
    draw.text((margin, 170), "THE DROWNED COAST", font=_font("InterDisplay-Bold.otf", 150),
              fill=INK)
    draw.text((margin, 350), "San Diego 20,000 years ago, when the sea stood 134 m lower",
              font=_font("Inter-Light.otf", 58), fill=INK)
    draw.text((margin, 440),
              "All of this was land: the ice-age shore lay at the edge of the blue. Everything seaward of "
              "the white line has drowned since.",
              font=_font("Inter-Regular.otf", 34), fill=INK_MUTED)

    # Place labels: features from their own coordinates, through the render's affine
    anchors = json.loads((output_dir / "labels.json").read_text())
    for a in anchors:
        a["x"], a["y"] = a["x"] * rw, a["y"] * rh
    to_px, px_per_m = _image_affine(anchors)

    def poster_px(lat, lon):
        x, y = to_px(lat, lon)
        return margin + x, top + y

    halo = (12, 14, 20)
    placed, leaders = {}, []
    for text, lat, lon, kind, label_at in PLACES:
        fx, fy = poster_px(lat, lon)
        x, y = (fx, fy) if label_at is None else poster_px(*label_at)
        if label_at is not None:
            leaders.append((x, y, fx, fy))
        placed[text] = (x, y)

    veil = Image.new("RGBA", poster.size, (0, 0, 0, 0))
    vd = ImageDraw.Draw(veil)
    for seg in leaders:
        vd.line(seg, fill=(*halo, 70), width=6)
    for seg in leaders:
        vd.line(seg, fill=(236, 232, 222, 140), width=3)
    poster.paste(veil, (0, 0), veil)
    for _, _, fx, fy in leaders:
        draw.ellipse([fx - 6, fy - 6, fx + 6, fy + 6], fill=(236, 232, 222), outline=halo, width=2)

    for text, lat, lon, kind, label_at in PLACES:
        fname, size, fill, upper, _ = LABEL_STYLE[kind]
        font = _font(fname, size)
        x, y = placed[text]
        if kind == "city":
            draw.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(250, 248, 242), outline=(20, 20, 24), width=3)
            anchor, x = "lm", x + 16
        else:
            anchor = "mm"
        draw.text((x, y), text.upper() if upper else text, font=font, fill=fill, anchor=anchor,
                  stroke_width=5, stroke_fill=halo)

    # Callout on the most surprising thing in the frame
    cbx, cby = placed["Coronado Bank"]
    note = "an island at the\nglacial maximum"
    draw.multiline_text((cbx, cby + 30), note, font=_font("Inter-Italic.otf", 27),
                        fill=(200, 210, 228), anchor="ma", align="center",
                        stroke_width=4, stroke_fill=halo)

    # Scale bar and north arrow, bottom-left of the map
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
    _legend_png(legend_path, width_px=rw + 20, height_px=780, bg_rgb=bg)
    legend = Image.open(legend_path).convert("RGB")
    ly = top + rh + 70
    poster.paste(legend, (margin - 20, ly))

    # Key to the colors and line work, in two columns under the legend
    kx, ky = margin, ly + 830
    key_font = _font("Inter-Regular.otf", 30)
    def swatch(y, rgb):
        draw.rectangle([kx, y, kx + 70, y + 36], fill=tuple(int(255 * c) for c in rgb),
                       outline=(70, 76, 88), width=1)

    bar_w = 460
    # The bar is linear in colormap position, so 0 m sits where the map's ramp puts it
    ramp = (np.asarray(EARTH_CMAP(np.linspace(0, 1, bar_w)))[:, :3] * 255).astype(np.uint8)
    poster.paste(Image.fromarray(np.repeat(ramp[None], 36, axis=0)), (kx, ky))
    small_key = _font("Inter-Regular.otf", 24)
    for elev, anchor in ((LGM_SEA_LEVEL, "la"), (0.0, "ma"), (LAND_MAX_M, "ra")):
        xx = kx + float(earth_t(elev)) * bar_w
        draw.line([xx, ky + 36, xx, ky + 44], fill=INK_MUTED, width=2)
        draw.text((xx, ky + 48), f"{elev:,.0f} m".replace("-", "−"), font=small_key,
                  fill=INK_MUTED, anchor=anchor)
    draw.text((kx + bar_w + 24, ky + 18), "ice-age land, by elevation", font=key_font, fill=INK, anchor="lm")
    swatch(ky + 100, SEA_CMAP(0.6)[:3])
    draw.text((kx + 90, ky + 118), "ice-age sea (surface at −134 m)", font=key_font, fill=INK, anchor="lm")
    kx, ky = margin + rw // 2 + 100, ky - 160
    draw.rectangle([kx - 2, ky + 170, kx + 72, ky + 186], fill=(20, 18, 16))
    draw.line([kx, ky + 178, kx + 70, ky + 178], fill=(255, 255, 255), width=8)
    draw.text((kx + 90, ky + 178), "today's coastline", font=key_font, fill=INK, anchor="lm")
    draw.line([kx, ky + 238, kx + 70, ky + 238], fill=(150, 90, 45), width=3)
    draw.text((kx + 90, ky + 238), "coast 16, 14, 12, 10, 8 thousand years ago",
              font=key_font, fill=INK, anchor="lm")

    notes = (
        f"3D relief, vertical exaggeration {meta['vertical_exaggeration']:.1f}×. "
        "Elevation: USGS CoNED Southern California topobathymetric model (multibeam and lidar, via "
        "NOAA), elsewhere AWS Terrain Tiles (USGS 3DEP; NOAA CRM / GEBCO offshore). Sea level: approximate global curve after Lambeck et al. 2014 and Fairbanks 1989. "
        "Past CO₂: Bereiter et al. 2015, NOAA. Future: IPCC AR6 for the San Diego tide gauge (SSP1-2.6, 2-4.5, 5-8.5); 2,000 years is global. "
        "Ages assume today's seafloor and a global curve: local isostatic rebound, tectonic uplift "
        "and post-flooding sediment are not modeled, so treat dates as approximate.  "
        "Made with terrain-maker."
    )
    import textwrap
    draw.multiline_text((margin, H - 250), "\n".join(textwrap.wrap(notes, 150)),
                        font=_font("Inter-Regular.otf", 25), fill=INK_MUTED, spacing=10)

    out = output_dir / "san_diego_drowned_coast_poster.png"
    poster.save(out)
    poster.convert("RGB").resize((W // 2, H // 2), Image.LANCZOS).save(
        output_dir / "san_diego_drowned_coast_poster_small.jpg", quality=90)
    print(f"Poster: {out} ({W}x{H})")
    return out


# =============================================================================
# WEB: glTF terrain + metadata for a three.js viewer with a moving sea
# =============================================================================


def _grid_cell(terrain, lat, lon):
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    ux, uy = to_utm.transform(lon, lat)
    col, row = ~terrain.data_layers["dem"]["transformed_transform"] * (ux, uy)
    return int(round(row)), int(round(col))


def export_web(dem, transform, crs, out_dir, target_vertices):
    """Write terrain.glb (true seafloor, no clamping, true vertical scale) and meta.json.

    The viewer applies vertical exaggeration itself, by scaling the model's y axis.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    terrain = build_terrain(dem, transform, crs, target_vertices, flat_ice_age_sea=False,
                            color_func=drowned_coast_colors)
    cell_m = abs(terrain.data_layers["dem"]["transformed_transform"].a)
    rows, cols = terrain.data_layers["dem"]["transformed_data"].shape
    scale_factor = max(rows, cols) / 2.0  # model spans about 2 units on its long side
    # z = elevation_scaled * height_scale in model units; 1 unit = cell_m * scale_factor m
    height_scale = 1.0 / (ELEV_SCALE * cell_m * scale_factor)
    mesh = terrain.build_mesh(scale_factor=scale_factor, height_scale=height_scale,
                              center_model=True, boundary_extension=True, base_depth=0.001,
                              edge_base_material=(0.08, 0.09, 0.11), verbose=False)
    glb = mesh_to_glb(mesh, out_dir / "terrain.glb", name="san_diego_topobathy")

    # Vertical mapping metres -> glTF y, fitted on the surface vertices (exact if linear)
    n = len(mesh.y_valid)
    elev_m = _layer_array(terrain, "dem")[mesh.y_valid, mesh.x_valid] / ELEV_SCALE
    z = mesh.vertices[:n, 2]
    ok = np.isfinite(elev_m)
    slope, intercept = np.polyfit(elev_m[ok], z[ok], 1)
    resid = np.max(np.abs(z[ok] - (slope * elev_m[ok] + intercept)))
    if resid > 1e-6:
        raise RuntimeError(f"Mesh height is not linear in elevation (max residual {resid:.2e})")

    index = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(mesh.y_valid, mesh.x_valid))}
    places = []
    for text, lat, lon, kind in PLACES:
        cell = _grid_cell(terrain, lat, lon)
        if cell not in index:
            raise ValueError(f"{text} ({lat}, {lon}) is outside the web mesh")
        x, y, zz = mesh.vertices[index[cell]]
        places.append({"text": text, "kind": kind, "pos": [float(x), float(zz), float(-y)]})

    meta = {
        "y_per_metre": float(slope), "y_at_sea_level": float(intercept),
        "metres_per_unit": cell_m * scale_factor,
        "vertical_exaggeration": float(slope) * cell_m * scale_factor,
        "lgm_sea_level_m": LGM_SEA_LEVEL,
        "sea_level_curve": [{"ka": a, "m": m} for a, m in sorted(SEA_LEVEL_CURVE)],
        "places": places,
        "vertices": int(len(mesh.vertices)),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"  Web mesh {len(mesh.vertices):,} vertices -> {glb} "
          f"({glb.stat().st_size / 1e6:.1f} MB), VE {meta['vertical_exaggeration']:.1f}x")
    return glb



def _web_heights(out_dir):
    """Heights exactly as the viewer decodes them."""
    rgb = np.asarray(Image.open(Path(out_dir) / "heightmap.png").convert("RGB")).astype(np.float64)
    return rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768


def sea_entry_level(z, sea_floor_m):
    """Lowest sea level at which open water reaches each cell.

    Usually the cell's own height; behind a barrier, the height of the lowest way in. The
    open sea is every cell at or below sea_floor_m.
    """
    from terrain_maker.terrain.hydrology.drainage_tree import drainage_tree

    tree = drainage_tree(z, z <= sea_floor_m)
    parent = tree.parent.reshape(-1).tolist()
    entry = z.reshape(-1).tolist()
    for cell in np.asarray(tree.order).tolist():
        p = parent[cell]
        if p >= 0 and entry[p] > entry[cell]:
            entry[cell] = entry[p]
    entry = np.array(entry).reshape(z.shape)
    entry[tree.parent.reshape(z.shape) == -2] = np.inf
    return entry


def export_barriers(out_dir):
    """Write barrier.png: how far above each cell the sea must stand to reach it.

    Centimetres in two bytes, R*256 + G, capped at 655.35 m. Zero nearly everywhere.
    """
    z = _web_heights(out_dir)
    extra = sea_entry_level(z, LGM_SEA_LEVEL - 1) - z
    # Round up, so a cell right at the lip of its barrier stays dry
    cm = np.ceil(np.clip(extra, 0, 655.35) * 100 - 1e-6).clip(0, 65535).astype(np.uint16)
    rgb = np.stack([cm >> 8, cm & 255, np.zeros_like(cm)], axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(Path(out_dir) / "barrier.png", optimize=True)


def export_flow(out_dir):
    """Write flow.png: which neighbour rain runs to from each heightmap cell.

    Codes 0-7 go clockwise from east (E, SE, S, SW, W, NW, N, NE); 8 is an outlet, 9 has no
    route. The seafloor is included down to the ice-age shore, so routes carry on across the
    shelf when the sea is lower. Outlets are that shore and the edges of the map.
    """
    from terrain_maker.terrain.hydrology.drainage_tree import drainage_tree

    out_dir = Path(out_dir)
    z = _web_heights(out_dir)
    deep = z <= LGM_SEA_LEVEL - 1
    edge = np.zeros(z.shape, bool)
    edge[[0, -1]] = True
    edge[:, [0, -1]] = True
    outlets = (deep & ndimage.binary_dilation(~deep, np.ones((3, 3)))) | (edge & ~deep)
    parent = drainage_tree(z, outlets, ~deep | outlets).parent.reshape(-1)
    w = z.shape[1]
    code = np.where(parent == -1, 8, 9).astype(np.uint8)
    step = parent - np.arange(parent.size)
    for k, d in enumerate((1, w + 1, w, w - 1, -1, -w - 1, -w, -w + 1)):
        code[(parent >= 0) & (step == d)] = k
    if (code[parent >= 0] > 7).any():
        raise RuntimeError("A flow step does not lead to a neighbouring cell")
    Image.fromarray(code.reshape(z.shape)).save(out_dir / "flow.png", optimize=True)


def export_heightmap_web(dem, transform, crs, out_dir, target_vertices):
    """Write height and color images plus viewer metadata for the GPU-meshed viewer.

    The true seafloor is kept (no clamping) and no shoreline is baked into the colors; the
    viewer draws the shoreline for the chosen time.
    """
    terrain = build_terrain(dem, transform, crs, target_vertices, flat_ice_age_sea=False,
                            color_func=ground_colors)
    hm = terrain.export_heightmap(out_dir, height_layer="dem", metres_per_unit=1.0 / ELEV_SCALE)
    north_up = Affine(*hm["transform"])
    to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
    places = []
    def uv(text, lat, lon):
        col, row = ~north_up * to_utm.transform(lon, lat)
        if not (0 <= col < hm["width"] and 0 <= row < hm["height"]):
            raise ValueError(f"{text} ({lat}, {lon}) is outside the heightmap")
        return col / hm["width"], row / hm["height"]

    for text, lat, lon, kind, label_at in PLACES:
        u, v = uv(text, lat, lon)
        place = {"text": text, "kind": kind, "u": u, "v": v}
        if label_at is not None:
            place["label_u"], place["label_v"] = uv(text, *label_at)
        places.append(place)
    meta = {
        "heightmap": hm,
        "metres_per_pixel": abs(north_up.a),
        "lgm_sea_level_m": LGM_SEA_LEVEL,
        **climate_meta(),
        "flow_image": "flow.png",
        "barrier_image": "barrier.png",
        "places": places,
    }
    (Path(out_dir) / "meta.json").write_text(json.dumps(meta, indent=1))
    export_flow(out_dir)
    export_barriers(out_dir)
    sizes = {k: (Path(out_dir) / hm[k]).stat().st_size / 1e6 for k in ("height_image", "color_image")}
    print(f"  Heightmap {hm['width']}x{hm['height']} at {abs(north_up.a):.1f} m: "
          f"heights {sizes['height_image']:.1f} MB, colors {sizes['color_image']:.1f} MB")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--no-render", action="store_true", help="Data pipeline + 2D preview only")
    p.add_argument("--poster-only", action="store_true",
                   help="Re-compose the poster from an existing render, labels.json and meta.json")
    p.add_argument("--output-dir", type=Path, default=project_root / "examples" / "output" / "drowned_coast")
    p.add_argument("--target-vertices", type=int, default=3_000_000)
    p.add_argument("--web-dir", type=Path, default=None,
                   help="Write a glTF terrain + meta.json for the WebGL viewer here, then stop")
    p.add_argument("--web-vertices", type=int, default=200_000)
    p.add_argument("--heightmap-dir", type=Path, default=None,
                   help="Write height/color images + meta.json for the GPU-meshed viewer, then stop")
    p.add_argument("--heightmap-pixels", type=int, default=6_000_000)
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
    hires = build_hires_topobathy(BBOX, DATA_DIR / f"topobathy_z{TILE_ZOOM}.tif",
                                  DATA_DIR / "hires" / f"topobathy_coned_{HIRES_RES_M:.0f}m.tif")
    dem, tf, dem_crs = load_dem_files(hires.parent, pattern=hires.name)
    print(f"  DEM {dem.shape}, {np.nanmin(dem):.0f} to {np.nanmax(dem):.0f} m")

    if args.heightmap_dir is not None:
        export_heightmap_web(dem, tf, dem_crs, args.heightmap_dir, args.heightmap_pixels)
        return 0
    if args.web_dir is not None:
        export_web(dem, tf, dem_crs, args.web_dir, args.web_vertices)
        return 0

    print("[2/5] Terrain pipeline")
    terrain = build_terrain(dem, tf, dem_crs, args.target_vertices, flat_ice_age_sea=True,
                            color_func=drowned_coast_colors)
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
    camera = frame_camera_to_objects([mesh], width=args.width, height=args.height,
                                     padding=args.frame_padding)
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
    # Projected anchors (fractions of the frame) that fix the map-to-image affine
    anchors = []
    for text, lat, lon, kind, _ in PLACES:
        x, y = geo_to_image(terrain, mesh, camera, lat, lon)
        anchors.append({"text": text, "lat": lat, "lon": lon, "x": x, "y": y})
    (args.output_dir / "labels.json").write_text(json.dumps(anchors, indent=1))
    compose_poster(args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

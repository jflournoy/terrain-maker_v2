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
import json
import logging
import sys
from pathlib import Path

import numpy as np
import rasterio
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from pyproj import Transformer
from rasterio import Affine
from scipy import ndimage

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from terrain_maker.terrain import color_mapping  # noqa: E402,F401  registers custom cmaps
from terrain_maker.terrain.core import (  # noqa: E402
    Terrain, flip_raster, load_dem_files, reproject_raster, scale_elevation)
from terrain_maker.terrain.elevation_tiles import (  # noqa: E402
    TILE_PX, bbox_grid, bbox_tiles, tile_block)
from terrain_maker.terrain.hydrology.conditioning import detect_ocean_mask  # noqa: E402
from terrain_maker.terrain.hydrology.drainage_tree import drainage_tree, flood_level  # noqa: E402
from terrain_maker.terrain.map_render import MapImage, render_map  # noqa: E402
from terrain_maker.terrain.overture import download_overture  # noqa: E402
from terrain_maker.terrain.web_export import (  # noqa: E402
    decode_terrarium, mesh_to_glb, write_flood_barriers, write_flow_directions)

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
# Mid-Pliocene Warm Period, 3.3-3.0 million years ago (IPCC AR6 WGI Ch. 2)
PLIOCENE = {"ppm_low": 360, "ppm_high": 420, "low": 5.0, "high": 25.0}


# One entry per row of SAN_DIEGO_FUTURE. Warming in 2081-2100 over 1850-1900 (best, very likely
# range) and sea level after 2,000 years: IPCC AR6 WGI, SPM.1 and B.5.4. Storm (change in the
# five-year wettest day) and hottest coastal day, 2070-2100: California's Fourth Climate Change
# Assessment, San Diego region.
WARMING = [
    {'best': 1.8, 'low': 1.3, 'high': 2.4, 'storm': 'no estimate', 'hot': 'no estimate', 'long': '2–6 m at 2 °C'},
    {'best': 2.7, 'low': 2.1, 'high': 3.5, 'storm': '+10–25%', 'hot': 'no estimate', 'long': 'no estimate'},
    {'best': 4.4, 'low': 3.3, 'high': 5.7, 'storm': '+15–30%', 'hot': '100–110 °F', 'long': '19–22 m at 5 °C'},
    {'best': 4.4, 'low': 3.3, 'high': 5.7, 'storm': '+15–30%', 'hot': '100–110 °F', 'long': '19–22 m at 5 °C'},
]

# Warming (C) that could set off lasting change: lowest, best and highest estimate, read from the
# figure in Armstrong McKay et al. (2022), https://doi.org/10.1126/science.abn7950
TIPPING = [
    {'name': 'Greenland ice sheet collapses', 'low': 0.8, 'best': 1.5, 'high': 3},
    {'name': 'West Antarctic ice sheet collapses', 'low': 1, 'best': 1.5, 'high': 3},
    {'name': 'East Antarctic basins collapse', 'low': 2, 'best': 3, 'high': 6},
    {'name': 'Tropical coral reefs die off', 'low': 1, 'best': 1.5, 'high': 2},
    {'name': 'Permafrost thaws abruptly', 'low': 1, 'best': 1.5, 'high': 2.3},
    {'name': 'Labrador Sea current collapses', 'low': 1.1, 'best': 1.8, 'high': 3.8},
    {'name': 'Mountain glaciers disappear', 'low': 1.5, 'best': 2, 'high': 3},
    {'name': 'Amazon rainforest dies back', 'low': 2, 'best': 3.5, 'high': 6},
    {'name': 'Atlantic overturning (AMOC) collapses', 'low': 1.4, 'best': 4, 'high': 8},
]

OVERTURE_RELEASE = "2026-12-16.0"
MAIN_ROADS = ("motorway", "trunk", "primary", "secondary", "tertiary")
BORDER = ((-117.1235, 32.5343), (-114.7196, 32.7187))   # US-Mexico line, lon/lat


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
        "pliocene": PLIOCENE,
        "warming": WARMING,
        "tipping": TIPPING,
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
    ("Mt. Woodson", 33.009, -116.971, "peak", None),
]


# =============================================================================
# DATA: terrarium tiles → GeoTIFF (EPSG:3857), cached
# =============================================================================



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
    x0, y0, x1, y1 = bbox_tiles(bbox, land_zoom)
    print(f"  Fetching {(x1 - x0 + 1) * (y1 - y0 + 1)} land tiles at z{land_zoom}...")
    land, transform, tile_crs = tile_block(land_zoom, x0, y0, x1, y1, TILE_CACHE)

    k = 2 ** (land_zoom - bathy_zoom)
    bx0, by0 = x0 // k, y0 // k
    bathy = tile_block(bathy_zoom, bx0, by0, x1 // k, y1 // k, TILE_CACHE).data
    bathy = ndimage.zoom(bathy, k, order=1, grid_mode=True, mode="nearest")
    r_off, c_off = (y0 - by0 * k) * TILE_PX, (x0 - bx0 * k) * TILE_PX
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

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", driver="GTiff", height=mosaic.shape[0],
                       width=mosaic.shape[1], count=1, dtype="float32",
                       crs=tile_crs, transform=transform, compress="deflate") as dst:
        dst.write(mosaic, 1)
    print(f"  Wrote {out_path} {mosaic.shape}, {mosaic.min():.0f} to {mosaic.max():.0f} m")
    return out_path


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
    tf, shape = bbox_grid(bbox, UTM_CRS, res_m)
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


def topobathy_grid():
    """Path to the merged land and seafloor grid over BBOX, built on first use."""
    path = DATA_DIR / "hires" / f"topobathy_coned_{HIRES_RES_M:.0f}m.tif"
    if path.exists():
        return path
    fetch_bbox = (BBOX[0] - 0.02, BBOX[1] - 0.02, BBOX[2] + 0.02, BBOX[3] + 0.02)
    coarse = DATA_DIR / f"topobathy_z{TILE_ZOOM}.tif"
    build_topobathy_geotiff(fetch_bbox, TILE_ZOOM, BATHY_ZOOM, coarse)
    return build_hires_topobathy(BBOX, coarse, path)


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


def _contour_mask(field, level, region):
    """Cells inside region where field crosses `level` with a 4-neighbour."""
    above = field >= level
    edge = np.zeros_like(above)
    edge[:-1, :] |= above[:-1, :] != above[1:, :]
    edge[:, :-1] |= above[:, :-1] != above[:, 1:]
    return edge & region


def classify(seafloor_m):
    """Masks for today's land, lost (drowned) land and the ice-age sea."""
    # The grid runs south to north here, and open water never enters from the east
    ocean = detect_ocean_mask(seafloor_m, np.nextafter(0, -1), borders=("top", "bottom", "left"))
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


# =============================================================================
# POSTER: title, legend (the sea-level curve is the color key), labels, credits
# =============================================================================

FONT_DIR = Path("/usr/share/fonts/opentype/inter")
CHALK = (247, 243, 235)      # lettering on the map's sea and shelf
NIGHT = (38, 40, 52)         # and on its pale land
LABEL_STYLE = {  # kind: (size in thousandths of the page, weight, italic, fill)
    "city": (17, 500, False, NIGHT),
    "peak": (13.5, 500, False, NIGHT),
    "feature": (13.5, 500, False, CHALK),
    "water": (13.5, 500, True, CHALK),
    "sea": (14.5, 500, True, (200, 214, 232)),
}


def _font(name, size):
    path = FONT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Poster font not found: {path}")
    from PIL import ImageFont
    return ImageFont.truetype(str(path), size)


def _legend_png(path, width_px, height_px, dpi=200):
    """CO2 above sea level, from three million years ago to the next century.

    The sea-level fill uses the map's elevation ramp: each depth drowned when the curve
    rose past it, so the fill reads as the map's colors by age. The columns have their own
    time scales; each row shares one value axis.
    """
    from poster_style import FONT_DIR, HAIRLINE, INK, MUTED, PAPER
    from matplotlib import font_manager, rc_context
    from matplotlib.figure import Figure
    from matplotlib.patches import Polygon

    bg, ink, mute, line = ("#%02x%02x%02x" % c for c in (PAPER, INK, MUTED, HAIRLINE))
    blue = "#4a8fca"
    ages = np.linspace(21, 0, 600)
    curve = np.interp(ages, *zip(*sorted(SEA_LEVEL_CURVE)))
    font_manager.fontManager.addfont(FONT_DIR / "EBGaramond.ttf")
    with rc_context({"font.family": "EB Garamond"}):
        fig = Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
        fig.patch.set_facecolor(bg)
        ax = fig.subplots(2, 3, sharex="col", gridspec_kw={
            "width_ratios": [1.1, 5.2, 5.0], "height_ratios": [1, 1.35], "wspace": 0.17, "hspace": 0.30})
        fig.subplots_adjust(left=0.065, right=0.995, top=0.90, bottom=0.115)
        for a in ax.flat:
            a.set_facecolor(bg)
            for side in ("top", "right", "left"):
                a.spines[side].set_visible(False)
            a.spines["bottom"].set_color(line)
            a.tick_params(colors=mute, labelsize=10.5, length=0, pad=5)
            a.grid(axis="y", color=line, lw=0.5)
            a.set_axisbelow(True)
        air, sea = ax
        floor = -140
        for k in range(3):
            air[k].set_ylim(0, 1300)
            air[k].set_yticks([0, 400, 800, 1200])
            air[k].set_yticklabels(["0", "400", "800", "1,200 ppm"] if k == 0 else [])
            if k != 2:
                sea[k].set_ylim(floor, 30)
                sea[k].set_yticks([-120, -80, -40, 0])
                sea[k].set_yticklabels(["−120 m", "−80 m", "−40 m", "0 m"] if k == 0 else [])
        head = dict(color=ink, fontsize=13, loc="left", pad=7)
        air[1].set_title("Carbon dioxide in the air", **head)
        sea[1].set_title("Sea level  ·  fill uses the map's colors", **head)
        text = dict(color=ink, fontsize=10.5, va="center")

        air[0].plot([0.5, 0.5], [PLIOCENE["ppm_low"], PLIOCENE["ppm_high"]], color=ink, lw=5, solid_capstyle="butt")
        air[0].text(0.5, 500, f"{PLIOCENE['ppm_low']}–{PLIOCENE['ppm_high']}", ha="center", **text)
        sea[0].plot([0.5, 0.5], [PLIOCENE["low"], PLIOCENE["high"]], color=blue, lw=5, solid_capstyle="butt")
        sea[0].text(0.5, -10, f"+{PLIOCENE['low']:.0f} to {PLIOCENE['high']:.0f} m", ha="center", **text)
        sea[0].set_xlim(0, 1)
        sea[0].set_xticks([0.5])
        sea[0].set_xticklabels(["3 million\nyears ago"])

        air[1].plot(*zip(*(CO2_CURVE + [(0.0, CO2_NOW["ppm"])])), color=ink, lw=1.4)
        air[1].plot(0, CO2_NOW["ppm"], "o", color=ink, ms=5, clip_on=False, zorder=5)
        air[1].text(0.35, CO2_NOW["ppm"] + 95, f"now {CO2_NOW['ppm']}", ha="right", **text)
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
        sea[1].text(20.8, -106, "−134 m", ha="left", **text)
        sea[1].set_ylim(floor, 30)
        sea[1].set_xlim(21, 0)
        sea[1].set_xticks([20, 15, 10, 5, 0.6])
        sea[1].set_xticklabels(["20,000\nyears ago", "15,000", "10,000", "5,000", "today"])

        tones = ["#86b4dc", "#4a8fca", "#1f5c9e", "#c56a1c"]
        names = ["low emissions", "middle", "very high", "very high, and ice sheets fail fast"]
        middle = SAN_DIEGO_FUTURE[1]
        sea[2].fill_between(FUTURE_YEARS, middle["low"], middle["high"], color=tones[1], alpha=0.16, lw=0)
        for r, tone, name in zip(SAN_DIEGO_FUTURE, tones, names):
            fast = "low" not in r
            sea[2].plot(FUTURE_YEARS, r["m"], color=tone, lw=1.8, ls=(0, (4, 2)) if fast else "-")
            if not fast:
                air[2].plot(FUTURE_YEARS, r["ppm"], color=tone, lw=1.6)
                up = {"low emissions": -95, "middle": 95, "very high": 40}[name]
                yr = 2071 if name == "very high" else 2134
                air[2].text(yr, np.interp(yr, FUTURE_YEARS, r["ppm"]) + up, f"{name}  {r['ppm'][8]:,}", color=ink,
                            fontsize=10.5, ha="right", va="center")
        sea[2].text(2101, 2.05, names[3], color=ink, fontsize=10.5, ha="right", va="center")
        for yr in (2050, 2100):
            k = FUTURE_YEARS.index(yr)
            a, b = SAN_DIEGO_FUTURE[0]["m"][k], SAN_DIEGO_FUTURE[2]["m"][k]
            sea[2].text(yr, -0.16, f"+{a:.1f} to {b:.1f} m" if round(a, 1) != round(b, 1) else f"+{a:.1f} m",
                        color=ink, fontsize=10.5, ha="center", va="center")
        sea[2].set_ylim(-0.3, 2.5)
        sea[2].set_yticks([0, 1, 2])
        sea[2].set_yticklabels(["0", "1", "2 m"])
        sea[2].tick_params(axis="y", pad=2)
        sea[2].set_xlim(2020, 2135)
        sea[2].set_xticks([2025, 2050, 2075, 2100, 2125])
        air[2].set_title("The next century  ·  labels give 2100", **head)
        sea[2].set_title("San Diego, up close: new scale", **head)
        fig.savefig(path, facecolor=bg)


def compose_poster(output_dir):
    from PIL import ImageDraw

    from poster_style import INK, MUTED, Page

    render = Image.open(output_dir / "drowned_coast_render.png").convert("RGB")
    meta = json.loads((output_dir / "meta.json").read_text())
    ground = MapImage.load(output_dir / "drowned_coast_render.map.json")
    # The render leaves a plain border around the terrain
    pixels = np.asarray(render).astype(int)
    terrain = np.abs(pixels - pixels[4, 4]).max(axis=2) > 10
    rows, cols = np.flatnonzero(terrain.mean(axis=1) > 0.5), np.flatnonzero(terrain.mean(axis=0) > 0.5)
    left, up = cols[0] + 2, rows[0] + 2
    render = render.crop((left, up, cols[-1] - 1, rows[-1] - 1))
    rw, rh = render.size

    page = Page.around(render, "The Drowned Coast", "San Diego 20,000 years ago, when the sea stood 134 m lower.\n"
                       "The ice-age shore lay at the edge of the blue. Everything seaward of the white line has drowned since.")
    margin, top, poster, draw, px = page.margin, page.top, page.image, page.draw, page.px
    poster.paste(render, (margin, top))
    page.heading()

    # Place labels: features from their own coordinates, through the render's affine
    px_per_m = ground.px_per_unit

    def poster_px(lat, lon):
        x, y = ground.lonlat(lon, lat)
        return margin + x - left, top + y - up

    halo = (12, 14, 20)
    placed, leaders = {}, []
    for text, lat, lon, kind, label_at in PLACES:
        fx, fy = poster_px(lat, lon)
        x, y = (fx, fy) if label_at is None else poster_px(*label_at)
        if label_at is not None:
            # From the edge of the label, not through it
            size, weight, italic, _ = LABEL_STYLE[kind]
            box = draw.textbbox((x, y), text, font=page.font(size, weight, italic), anchor="mm")
            half = np.array([(box[2] - box[0]) / 2 + px(3), (box[3] - box[1]) / 2 + px(3)])
            step = np.array([fx - x, fy - y])
            step = step * min(1, *(half / np.maximum(np.abs(step), 1e-6)).clip(0).tolist()) if (np.abs(step) > half).any() else step
            leaders.append((x + step[0], y + step[1], fx, fy))
        placed[text] = (x, y)

    veil = Image.new("RGBA", poster.size, (0, 0, 0, 0))
    vd = ImageDraw.Draw(veil)
    for seg in leaders:
        vd.line(seg, fill=(*halo, 70), width=6)
    for seg in leaders:
        vd.line(seg, fill=(*CHALK, 140), width=3)
    poster.paste(veil, (0, 0), veil)
    for _, _, fx, fy in leaders:
        draw.ellipse([fx - 6, fy - 6, fx + 6, fy + 6], fill=CHALK, outline=halo, width=2)

    for text, lat, lon, kind, label_at in PLACES:
        size, weight, italic, fill = LABEL_STYLE[kind]
        x, y = placed[text]
        if kind == "city":
            draw.ellipse([x - 7, y - 7, x + 7, y + 7], fill=CHALK, outline=(20, 20, 24), width=3)
            anchor, x = "lm", x + 16
        else:
            anchor = "mm"
        draw.text((x, y), text, font=page.font(size, weight, italic), fill=fill, anchor=anchor,
                  stroke_width=2, stroke_fill=(250, 238, 208) if fill == NIGHT else halo)

    # Callout on the most surprising thing in the frame
    cbx, cby = placed["Coronado Bank"]
    draw.multiline_text((cbx, cby + px(9)), "an island at the\nglacial maximum", font=page.font(11.5, italic=True),
                        fill=(208, 218, 234), anchor="ma", align="center", stroke_width=2, stroke_fill=halo)

    # Scale bar and north arrow, bottom-left of the map
    bar_m = 10_000
    x0, y0 = margin + px(16), top + rh - px(18)
    x1 = x0 + bar_m * px_per_m
    draw.rectangle([x0, y0, (x0 + x1) / 2, y0 + 10], fill=CHALK)
    draw.rectangle([(x0 + x1) / 2, y0, x1, y0 + 10], outline=CHALK, width=3)
    small = page.font(11.5, 500)
    for xx, t in ((x0, "0"), ((x0 + x1) / 2, "5"), (x1, "10 km")):
        draw.text((xx, y0 - 10), t, font=small, fill=CHALK, anchor="mb", stroke_width=3, stroke_fill=halo)
    nx, ny = x0 + 20, y0 - 190
    draw.polygon([(nx, ny), (nx - 20, ny + 62), (nx, ny + 46), (nx + 20, ny + 62)], fill=CHALK)
    draw.text((nx, ny + 68), "N", font=small, fill=CHALK, anchor="ma")

    # Legend
    legend_path = output_dir / "legend.png"
    _legend_png(legend_path, width_px=rw, height_px=px(320))
    ly = page.bottom + px(16)
    poster.paste(Image.open(legend_path).convert("RGB"), (margin, ly))

    # Key to the colors and line work, in two columns under the legend
    key_font, small_key = page.font(13.5), page.font(11)
    kx, ky, high, bar_w = margin, ly + px(334), px(14), px(170)
    # The bar is linear in colormap position, so 0 m sits where the map's ramp puts it
    ramp = (np.asarray(EARTH_CMAP(np.linspace(0, 1, bar_w)))[:, :3] * 255).astype(np.uint8)
    poster.paste(Image.fromarray(np.repeat(ramp[None], high, axis=0)), (kx, ky))
    for elev, anchor in ((LGM_SEA_LEVEL, "la"), (0.0, "ma"), (LAND_MAX_M, "ra")):
        xx = kx + float(earth_t(elev)) * bar_w
        draw.line([xx, ky + high, xx, ky + high + px(3)], fill=MUTED, width=2)
        draw.text((xx, ky + high + px(3)), f"{elev:,.0f} m".replace("-", "−"), font=small_key, fill=MUTED, anchor=anchor)
    draw.text((kx + bar_w + px(9), ky + high / 2), "ice-age land, by elevation", font=key_font, fill=INK, anchor="lm")
    y = ky + px(37)
    draw.rectangle([kx, y, kx + px(26), y + high], fill=tuple(int(255 * c) for c in SEA_CMAP(0.6)[:3]))
    draw.text((kx + px(35), y + high / 2), "ice-age sea (surface at −134 m)", font=key_font, fill=INK, anchor="lm")
    kx = margin + rw // 2 + px(20)
    chip = tuple(int(255 * c) for c in EARTH_CMAP(float(earth_t(-20.0)))[:3])
    for y, color, width, text in ((ky, (255, 255, 255), 7, "today's coastline"),
                                  (ky + px(37), (150, 90, 45), 3, "coast 16, 14, 12, 10, 8 thousand years ago")):
        draw.rectangle([kx, y, kx + px(26), y + high], fill=chip)
        draw.line([kx, y + high / 2, kx + px(26), y + high / 2], fill=color, width=width)
        draw.text((kx + px(35), y + high / 2), text, font=key_font, fill=INK, anchor="lm")

    poster = page.finish(
        ky + px(66),
        f"3D relief, vertical exaggeration {meta['vertical_exaggeration']:.1f}×. "
        "Elevation: USGS CoNED Southern California topobathymetric model (multibeam and lidar, via "
        "NOAA), elsewhere AWS Terrain Tiles (USGS 3DEP; NOAA CRM / GEBCO offshore). Sea level: approximate global curve after Lambeck et al. 2014 and Fairbanks 1989. "
        "Past CO₂: Bereiter et al. 2015, NOAA. Future: IPCC AR6 for the San Diego tide gauge (SSP1-2.6, 2-4.5, 5-8.5). "
        "Ages assume today's seafloor and a global curve: local isostatic rebound, tectonic uplift "
        "and post-flooding sediment are not modeled, so treat dates as approximate. "
        "Made with terrain-maker.")

    out = output_dir / "san_diego_drowned_coast_poster.png"
    poster.save(out)
    poster.resize((poster.width // 2, poster.height // 2), Image.LANCZOS).save(
        output_dir / "san_diego_drowned_coast_poster_small.jpg", quality=90)
    print(f"Poster: {out} ({poster.width}x{poster.height})")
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



def export_water(out_dir):
    """Write flow.png (where rain runs) and barrier.png (what holds the sea back).

    Both cover the seafloor down to the ice-age shore, so routes carry on across the shelf
    when the sea is lower. Rain leaves at that shore and at the edges of the map.
    """
    out_dir = Path(out_dir)
    z = decode_terrarium(np.asarray(Image.open(out_dir / "heightmap.png").convert("RGB")))
    deep = z <= LGM_SEA_LEVEL - 1
    edge = np.ones(z.shape, bool)
    edge[1:-1, 1:-1] = False
    outlets = (deep & ndimage.binary_dilation(~deep, np.ones((3, 3)))) | (edge & ~deep)
    write_flow_directions(drainage_tree(z, outlets, ~deep | outlets), out_dir / "flow.png")
    write_flood_barriers(z, flood_level(z, drainage_tree(z, deep)), out_dir / "barrier.png")


def count_exposure(out_dir, hm):
    """Buildings, km of main road and land (km2) that an average high tide reaches, US side only.

    Counted for each 0.1 m of sea level rise up to 6 m, from Overture Maps and the flood
    barriers written by export_water. Bridges and tunnels do not count. The entry at 0 is what
    this grid already puts under today's high tide, so report differences from it.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import shapely

    out_dir, tf = Path(out_dir), Affine(*hm["transform"])
    heights = decode_terrarium(np.asarray(Image.open(out_dir / "heightmap.png").convert("RGB")))
    barrier = np.asarray(Image.open(out_dir / "barrier.png").convert("RGB")).astype(float)
    reached = heights + (barrier[..., 0] * 256 + barrier[..., 1]) / 100 - MEAN_SEA_NAVD88_M - HIGH_TIDE_M
    to_utm = Transformer.from_crs("EPSG:4326", hm["crs"], always_xy=True)
    (bx0, by0), (bx1, by1) = (to_utm.transform(*p) for p in BORDER)

    def in_us(x, y):
        return y > by0 + (by1 - by0) * (x - bx0) / (bx1 - bx0)

    def rise_reaching(x, y):
        c, r = (np.floor(v).astype(int) for v in ~tf * (x, y))
        ok = (c >= 0) & (r >= 0) & (c < hm["width"]) & (r < hm["height"]) & in_us(x, y)
        return reached[r[ok], c[ok]], ok

    data = project_root / "data" / "san_diego_drowned_coast"
    box = download_overture(BBOX, "buildings", "building", ["id"], OVERTURE_RELEASE,
                            data / f"buildings_{OVERTURE_RELEASE}.parquet")["bbox"]
    west, east, south, north = (pc.struct_field(box, k).to_numpy() for k in ("xmin", "xmax", "ymin", "ymax"))
    buildings, _ = rise_reaching(*to_utm.transform((west + east) / 2, (south + north) / 2))

    table = download_overture(BBOX, "transportation", "segment", ["geometry", "class", "road_flags"],
                              OVERTURE_RELEASE, data / f"segments_{OVERTURE_RELEASE}.parquet")
    points, km = [], []
    for road in table.filter(pc.is_in(table["class"], pa.array(MAIN_ROADS))).to_pylist():
        line = shapely.transform(shapely.from_wkb(road["geometry"]),
                                 lambda a: np.column_stack(to_utm.transform(a[:, 0], a[:, 1])))
        n = max(2, int(line.length / 20))
        at = (np.arange(n) + 0.5) / n
        raised = np.zeros(n, bool)
        for flag in road["road_flags"] or []:
            if {"is_bridge", "is_tunnel"} & set(flag["values"]):
                start, end = flag["between"] or (0, 1)
                raised |= (at >= start) & (at <= end)
        points.append(shapely.get_coordinates(shapely.line_interpolate_point(line, at[~raised], normalized=True)))
        km.append(np.full(len(points[-1]), line.length / n / 1000))
    roads, ok = rise_reaching(*np.vstack(points).T)
    order, km = np.argsort(roads), np.concatenate(km)[ok]
    km_so_far = np.r_[0, np.cumsum(km[order])]

    row, col = np.mgrid[:hm["height"], :hm["width"]]
    land = np.sort(reached[in_us(tf.c + (col + 0.5) * tf.a, tf.f + (row + 0.5) * tf.e)])
    rise = np.round(np.arange(0, 6.01, 0.1), 1)
    return {
        "rise_m": rise.tolist(),
        "buildings": np.searchsorted(np.sort(buildings), rise, side="right").tolist(),
        "road_km": np.round(km_so_far[np.searchsorted(roads[order], rise, side="right")], 1).tolist(),
        "km2": np.round(np.searchsorted(land, rise, side="right") * abs(tf.a * tf.e) / 1e6, 2).tolist(),
    }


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
    export_water(out_dir)
    meta = {
        "heightmap": hm,
        "metres_per_pixel": abs(north_up.a),
        "lgm_sea_level_m": LGM_SEA_LEVEL,
        **climate_meta(),
        "exposure": count_exposure(out_dir, hm),
        "flow_image": "flow.png",
        "barrier_image": "barrier.png",
        "places": places,
    }
    (Path(out_dir) / "meta.json").write_text(json.dumps(meta, indent=1))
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

    print("[1/3] Topo-bathymetry")
    hires = topobathy_grid()
    dem, tf, dem_crs = load_dem_files(hires.parent, pattern=hires.name)
    print(f"  DEM {dem.shape}, {np.nanmin(dem):.0f} to {np.nanmax(dem):.0f} m")

    if args.heightmap_dir is not None:
        export_heightmap_web(dem, tf, dem_crs, args.heightmap_dir, args.heightmap_pixels)
        return 0
    if args.web_dir is not None:
        export_web(dem, tf, dem_crs, args.web_dir, args.web_vertices)
        return 0

    print("[2/3] Terrain pipeline")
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

    print("[3/3] Render")
    render_map(terrain, args.output_dir / "drowned_coast_render.png", args.width, args.height,
               scale_factor=MESH_SCALE_FACTOR, height_scale=args.height_scale, padding=args.frame_padding,
               sun_elevation=args.sun_elevation, sun_azimuth=args.sun_azimuth,
               sun_intensity=args.sun_intensity, sky_strength=args.sky_strength, samples=args.samples,
               boundary_extension=True, base_depth=0.3, edge_base_material=(0.08, 0.09, 0.11))
    compose_poster(args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

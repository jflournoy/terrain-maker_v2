"""Land and seafloor off San Diego on one 16 m grid, from two public sources.

- USGS CoNED Southern California model: 1 m multibeam and lidar, from NOAA's open-data bucket. It
  stops near 117.05 W on land and at the Mexican border.
- AWS Terrain Tiles everywhere else. Their seafloor (about 120 m) is far coarser.
"""

import numpy as np
import rasterio
from rasterio import Affine
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds
from rasterio.windows import transform as window_transform
from scipy import ndimage

from region import DATA, TILE_CACHE, UTM
from terrain_maker.terrain.data_loading import load_dem_files
from terrain_maker.terrain.elevation_tiles import TILE_PX, bbox_grid, bbox_tiles, tile_block

BBOX = (32.40, -117.62, 33.26, -116.80)   # Oceanside to Tijuana, Coronado Bank to the Cuyamaca foothills
CELL_M = 16.0
PATH = DATA / "san_diego_topobathy" / "hires" / "topobathy_coned_16m.tif"
CONED = ("https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/"
         "CA_Southern_CoNED_DEM_2016_8658/CA_Southern_CoNED_DEM_2016_m8658_EPSG-26911.vrt")
LAND_ZOOM, SEA_ZOOM = 12, 10   # the tiles carry depths only up to zoom 10; from 11 on, the sea is flat
FEATHER_M = 3000.0             # width of the blend at the edges of CoNED


def seafloor(bbox=BBOX, cell=CELL_M, path=PATH):
    """Heights in metres over a (south, west, north, east) box, with their transform and CRS; built the first time."""
    if not path.exists():
        _build(bbox, cell, path)
    return load_dem_files(path.parent, pattern=path.name)


def seafloor_on(grid, resampling=Resampling.bilinear):
    """The same heights on another Grid; NaN outside BBOX."""
    dem, tf, crs = seafloor()
    out = np.full(grid.shape, np.nan, np.float32)
    reproject(dem, out, src_transform=tf, src_crs=crs, dst_transform=grid.tf, dst_crs=UTM, dst_nodata=np.nan,
              resampling=resampling)
    return out


def _build(bbox, cell, path):
    tf, shape = bbox_grid(bbox, UTM, cell)
    coarse, fine = _tiles(bbox, tf, shape), _coned(tf, shape)
    known = np.isfinite(fine)
    # Across FEATHER_M from its edge, CoNED blends into the tiles. A quarter of the detail is plenty for that
    inside = ndimage.distance_transform_edt(known[::4, ::4]) * 4 * cell
    weight = ndimage.zoom(np.clip(inside / FEATHER_M, 0, 1), 4, order=1, grid_mode=True, mode="nearest")
    weight = weight[:shape[0], :shape[1]] * known
    merged = weight * np.nan_to_num(fine) + (1 - weight) * coarse
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=shape[0], width=shape[1], count=1, dtype="float32",
                       crs=UTM, transform=tf, compress="deflate", predictor=3, tiled=True) as out:
        out.write(merged.astype(np.float32), 1)


def _tiles(bbox, tf, shape):
    """Terrain Tiles, with the sea's depths from the zoom that has them."""
    south, west, north, east = bbox
    x0, y0, x1, y1 = bbox_tiles((south - 0.02, west - 0.02, north + 0.02, east + 0.02), LAND_ZOOM)
    land, land_tf, crs = tile_block(LAND_ZOOM, x0, y0, x1, y1, TILE_CACHE)
    k = 2 ** (LAND_ZOOM - SEA_ZOOM)
    depth = tile_block(SEA_ZOOM, x0 // k, y0 // k, x1 // k, y1 // k, TILE_CACHE).data
    depth = ndimage.zoom(depth, k, order=1, grid_mode=True, mode="nearest")
    top, left = y0 % k * TILE_PX, x0 % k * TILE_PX
    depth = depth[top:top + land.shape[0], left:left + land.shape[1]]
    # The sea is only nearly flat, and the bays stand a few decimetres up: take what joins deep water
    flat, _ = ndimage.label(np.abs(land) < 1.0)
    sea = np.isin(flat, np.unique(flat[(depth < -50) & (flat > 0)]))
    out = np.full(shape, np.nan, np.float32)
    reproject(np.where(sea, np.minimum(depth, -0.5), land).astype(np.float32), out, src_transform=land_tf, src_crs=crs,
              dst_transform=tf, dst_crs=UTM, dst_nodata=np.nan, resampling=Resampling.bilinear)
    if np.isnan(out).any():
        raise RuntimeError("The tiles leave gaps in the grid")
    return out


def _coned(tf, shape):
    """CoNED from the overview nearest the grid's cells; NaN where it has no data."""
    cell = tf.a
    pad = 2 * cell
    bounds = (tf.c - pad, tf.f - shape[0] * cell - pad, tf.c + shape[1] * cell + pad, tf.f + pad)
    with rasterio.open("/vsicurl/" + CONED) as src:
        window = from_bounds(*bounds, src.transform).round_offsets().round_lengths()
        size = round(window.height / cell), round(window.width / cell)
        data = src.read(1, window=window, out_shape=size, boundless=True, fill_value=src.nodata, masked=True)
        data = data.filled(np.nan).astype(np.float32)
        data_tf = window_transform(window, src.transform) * Affine.scale(window.width / size[1], window.height / size[0])
        crs = src.crs
    out = np.full(shape, np.nan, np.float32)
    reproject(data, out, src_transform=data_tf, src_crs=crs, src_nodata=np.nan, dst_transform=tf, dst_crs=UTM,
              dst_nodata=np.nan, resampling=Resampling.bilinear)
    if np.isnan(out).all():
        raise RuntimeError("CoNED returned no data here")
    return out

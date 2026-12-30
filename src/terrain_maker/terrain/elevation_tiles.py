"""
Elevation on any projected grid, from the public AWS Terrain Tiles (no account needed) or from
rasters on the web, such as the 1 m lidar of USGS 3DEP.

The tiles are 256 px Web Mercator PNGs in terrarium encoding. They merge USGS 3DEP, SRTM and
other sources; seafloor depths are only in the tiles up to zoom 10, above which the ocean is
about 0. Near latitude 33, zoom 10 is about 130 m per pixel and each zoom level halves that.

Usage::

    from terrain_maker.terrain.elevation_tiles import tile_dem

    dem, transform, crs = tile_dem((32.5, -117.6, 33.6, -115.9), zoom=11, crs="EPSG:32611",
                                   cell_m=60, cache_dir="data/tiles", path="data/dem_60m.tif")
    dem, transform, crs = raster_dem(["https://.../survey_1m.tif"], transform, dem.shape, crs)
"""

import io
import itertools
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import rasterio
import requests
from PIL import Image
from pyproj import Transformer
from rasterio import Affine
from rasterio.transform import array_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling, reproject, transform_bounds

from terrain_maker.terrain._memory import check_memory
from terrain_maker.terrain.data_loading import DEMData
from terrain_maker.terrain.web_export import decode_terrarium

logger = logging.getLogger(__name__)

TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
TILE_CRS = "EPSG:3857"
TILE_PX = 256
_HALF_WORLD_M = 20037508.342789244

BBox = Tuple[float, float, float, float]  # south, west, north, east in degrees


def lonlat_to_tile(lon: float, lat: float, zoom: int) -> Tuple[int, int]:
    """The (x, y) of the tile holding a point."""
    n = 2**zoom
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return int(math.floor(x)), int(math.floor(y))


def fetch_tile(zoom: int, x: int, y: int, cache_dir, retries: int = 3) -> np.ndarray:
    """One tile's heights in metres, from cache_dir or downloaded into it.

    A dropped connection is retried; any HTTP error is raised.
    """
    path = Path(cache_dir) / str(zoom) / str(x) / f"{y}.png"
    if not path.exists():
        url = TILE_URL.format(z=zoom, x=x, y=y)
        for attempt in range(retries + 1):
            try:
                response = requests.get(url, timeout=60)
                response.raise_for_status()
                break
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout,
                    requests.exceptions.ChunkedEncodingError) as err:
                if attempt == retries:
                    raise
                logger.warning(f"{url} failed ({type(err).__name__}), retry {attempt + 1}/{retries}")
                time.sleep(2 * (attempt + 1))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    return decode_terrarium(np.asarray(Image.open(io.BytesIO(path.read_bytes())).convert("RGB")))


def tile_block(zoom: int, x0: int, y0: int, x1: int, y1: int, cache_dir) -> DEMData:
    """The tiles x0..x1 by y0..y1 (inclusive) as one Web Mercator array."""
    check_memory((x1 - x0 + 1) * (y1 - y0 + 1) * TILE_PX**2, 16, "elevation tile mosaic")
    rows = [np.hstack([fetch_tile(zoom, x, y, cache_dir).astype(np.float32)
                       for x in range(x0, x1 + 1)]) for y in range(y0, y1 + 1)]
    tile_m = 2 * _HALF_WORLD_M / 2**zoom
    cell = tile_m / TILE_PX
    transform = Affine(cell, 0, -_HALF_WORLD_M + x0 * tile_m, 0, -cell, _HALF_WORLD_M - y0 * tile_m)
    return DEMData(np.vstack(rows), transform, TILE_CRS)


def bbox_tiles(bbox: BBox, zoom: int) -> Tuple[int, int, int, int]:
    """The tile range (x0, y0, x1, y1) covering a bbox."""
    south, west, north, east = bbox
    return (*lonlat_to_tile(west, north, zoom), *lonlat_to_tile(east, south, zoom))


def bbox_grid(bbox: BBox, crs: str, cell_m: float) -> Tuple[Affine, Tuple[int, int]]:
    """Transform and shape of a north-up projected grid covering a bbox's four corners."""
    south, west, north, east = bbox
    to_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xs, ys = to_crs.transform([west, east, west, east], [south, south, north, north])
    left, right, bottom, top = min(xs), max(xs), min(ys), max(ys)
    shape = (math.ceil((top - bottom) / cell_m), math.ceil((right - left) / cell_m))
    return Affine(cell_m, 0, left, 0, -cell_m, top), shape


def tile_dem(bbox: BBox, zoom: int, crs: str, cell_m: float, cache_dir, *,
             resampling: Resampling = Resampling.bilinear, path=None) -> DEMData:
    """Elevation on a north-up projected grid covering bbox.

    Args:
        bbox: (south, west, north, east) in degrees.
        zoom: Tile zoom. Pick one whose pixels are no larger than cell_m; if they are much
            smaller, use Resampling.average.
        crs: Projected CRS of the result, e.g. "EPSG:32611".
        cell_m: Cell size in the CRS's units.
        cache_dir: Where downloaded tiles are kept.
        path: Optional GeoTIFF. Read if it exists and matches the grid, else written.

    Raises:
        ValueError: If the file at path is on a different grid than the one asked for.
    """
    transform, shape = bbox_grid(bbox, crs, cell_m)
    if path is not None and Path(path).exists():
        return _read_kept(path, transform, shape)
    # The grid's straight edges reach a little past the bbox, whose edges curve in this CRS
    left, bottom, right, top = array_bounds(*shape, transform)
    west, south, east, north = transform_bounds(crs, "EPSG:4326", left, bottom, right, top)
    block = tile_block(zoom, *bbox_tiles((south, west, north, east), zoom), cache_dir)
    dem = np.full(shape, np.nan, np.float32)
    reproject(block.data, dem, src_transform=block.transform, src_crs=block.crs,
              dst_transform=transform, dst_crs=crs, dst_nodata=np.nan, resampling=resampling)
    if np.isnan(dem).any():
        raise RuntimeError(f"The zoom {zoom} tiles for {bbox} leave gaps in the grid")
    if path is not None:
        _keep(path, dem, transform, crs)
    return DEMData(dem, transform, crs)


def raster_dem(sources: Sequence[str], transform: Affine, shape: Tuple[int, int], crs: str, *,
               resampling: Resampling = Resampling.average, path=None, side: int = 500) -> DEMData:
    """Elevation on a projected grid from rasters, of which only the part under the grid is read.

    Args:
        sources: Files or http(s) addresses of rasters, best tiled GeoTIFFs. Where they overlap, the
            first one that has a height gives it.
        transform, shape, crs: The grid.
        resampling: The default suits cells larger than those of the sources.
        path: As in tile_dem.
        side: The grid is read in squares of this many cells, many at a time.

    Raises:
        ValueError: If the file at path is on a different grid than the one asked for.
        RuntimeError: If the sources leave gaps in the grid.
    """
    if path is not None and Path(path).exists():
        return _read_kept(path, transform, shape)
    dem = np.full(shape, np.nan, np.float32)

    def read(corner):
        row, col = corner
        part = dem[row:row + side, col:col + side]
        for source in sources:
            missing = np.isnan(part)
            if not missing.any():
                break
            name = f"/vsicurl/{source}" if str(source).startswith("http") else source
            with rasterio.open(name) as src, WarpedVRT(
                    src, crs=crs, transform=transform * Affine.translation(col, row), width=part.shape[1],
                    height=part.shape[0], resampling=resampling, nodata=np.nan, dtype="float32") as warped:
                part[missing] = warped.read(1)[missing]

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(read, itertools.product(range(0, shape[0], side), range(0, shape[1], side))))
    if np.isnan(dem).any():
        raise RuntimeError(f"The rasters leave gaps in {np.isnan(dem).mean():.1%} of the grid")
    if path is not None:
        _keep(path, dem, transform, crs)
    return DEMData(dem, transform, crs)


def _read_kept(path, transform, shape) -> DEMData:
    """The grid kept at path, which must be the one asked for."""
    with rasterio.open(path) as src:
        if src.shape != shape or not src.transform.almost_equals(transform, 1e-3):
            raise ValueError(f"{path} holds a different grid ({src.shape}, {src.transform}) than "
                             f"the one asked for ({shape}, {transform}); delete it to rebuild")
        return DEMData(src.read(1), src.transform, str(src.crs))


def _keep(path, dem, transform, crs):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=dem.shape[0], width=dem.shape[1], count=1,
                       dtype="float32", crs=crs, transform=transform, compress="deflate") as dst:
        dst.write(dem, 1)

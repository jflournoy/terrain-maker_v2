"""San Diego: the settings and the map grid that every poster shares."""

from pathlib import Path
from typing import NamedTuple, Tuple

import numpy as np
from pyproj import Transformer
from rasterio import Affine
from rasterio.features import rasterize
from scipy import ndimage

from terrain_maker.terrain.elevation_tiles import tile_dem
from terrain_maker.terrain.overture import download_overture
from terrain_maker.terrain.road_styling import road_coverage

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
TILE_CACHE = DATA / "cache" / "terrarium"
UTM = "EPSG:32611"
OVERTURE_RELEASE = "2026-12-16.0"
MAIN_ROADS = ("motorway", "trunk", "primary", "secondary", "tertiary")
HEIGHT_UNIT = 1e-4     # terrain_from_grid's elevation_scale: a ViewImage wants heights in metres times this
SAN_DIEGO = (32.716, -117.161)      # latitude and longitude of the city
BORDER = ((-117.1235, 32.5343), (-114.7196, 32.7187))   # the US-Mexico line, lon/lat

_to_utm = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)


def utm(lat, lon):
    """Easting and northing in metres."""
    return _to_utm.transform(lon, lat)


def lonlat(x, y):
    """Longitude and latitude of a UTM point."""
    return _to_utm.transform(x, y, direction="INVERSE")


def north_of_border(x, y):
    """Whether UTM points are on the US side."""
    (x0, y0), (x1, y1) = (_to_utm.transform(*point) for point in BORDER)
    return y > y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def overture(bbox, theme, kind, columns, path, **options):
    """Overture's features in a (south, west, north, east) box; path is the download's name, without its release."""
    return download_overture(bbox, theme, kind, columns, OVERTURE_RELEASE, f"{path}_{OVERTURE_RELEASE}.parquet",
                             **options)


def on_structure(flags, along):
    """Which places along a road, as fractions of its length, are on a bridge or in a tunnel."""
    raised = np.zeros(len(along), bool)
    for flag in flags or []:
        if {"is_bridge", "is_tunnel"} & set(flag["values"]):
            start, end = flag["between"] or (0, 1)
            raised |= (along >= start) & (along <= end)
    return raised


class Grid(NamedTuple):
    """A north-up UTM grid: where its cells are, and how to draw shapes on them."""

    tf: Affine
    shape: Tuple[int, int]

    @property
    def cell(self):
        """Side of a cell in metres."""
        return self.tf.a

    def at(self, lat, lon):
        """The (row, column) of a place, with fractions."""
        col, row = ~self.tf * utm(lat, lon)
        return row, col

    def locate(self, x, y):
        """Rows and columns of UTM points, and which points are on the grid."""
        col, row = (np.floor(v).astype(int) for v in ~self.tf * (x, y))
        return row, col, (row >= 0) & (col >= 0) & (row < self.shape[0]) & (col < self.shape[1])

    def centers(self):
        """UTM coordinates of every cell's center."""
        row, col = np.mgrid[:self.shape[0], :self.shape[1]]
        return self.tf * (col + 0.5, row + 0.5)

    def window(self, rows, cols):
        """The part of the grid in two slices."""
        return Grid(self.tf * Affine.translation(cols.start, rows.start), (rows.stop - rows.start, cols.stop - cols.start))

    def burn(self, shapes, **options):
        """Mask of the cells whose centers UTM shapes cover."""
        return rasterize(list(shapes), out_shape=self.shape, transform=self.tf, **options).astype(bool)

    def lines(self, lines, width_m, **options):
        """How much of each cell lines cover, 0-1.

        width_m is one width, or a list with one for each line, or with one for each of its points.
        """
        widths = [width_m] * len(lines) if np.isscalar(width_m) else width_m
        return road_coverage(lines, widths, self.tf, self.shape, **options).astype(np.float32)

    def distance(self, mask):
        """Metres from each cell to the nearest one in a mask."""
        return ndimage.distance_transform_edt(~mask) * self.cell


def elevation(bbox, cell, path, **options):
    """Heights in metres, and their Grid, over a (south, west, north, east) box; kept in a GeoTIFF."""
    zoom = options.pop("zoom", 14 if cell < 14 else 13)
    dem, tf, _ = tile_dem(bbox, zoom, UTM, cell, TILE_CACHE, path=path, **options)
    return dem, Grid(tf, dem.shape)


def flat(heights, lakes):
    """The heights with every lake at the level of its shore; the survey is older than some of the dams."""
    numbers, count = ndimage.label(lakes)
    shore = np.where(ndimage.binary_erosion(lakes), 0, numbers)
    level = ndimage.median(heights, shore, np.arange(1, count + 1))
    return np.where(lakes, np.append(np.nan, level)[numbers], heights)

"""raster_dem: heights on a grid of one's own from rasters, the first of which wins where they overlap."""

import numpy as np
import pytest
import rasterio
from rasterio import Affine

from terrain_maker.terrain.elevation_tiles import raster_dem

UTM = "EPSG:32611"
GRID = Affine(4, 0, 1000, 0, -4, 2000), (50, 60)        # 240 m wide, 200 m tall


def survey(path, height, left=900, right=1400):
    """A 1 m survey of a slope that rises 1 m in 10 to the east, height metres up."""
    wide = right - left
    heights = np.tile(height + (left + np.arange(wide) + .5) / 10, (400, 1)).astype("float32")
    with rasterio.open(path, "w", driver="GTiff", height=400, width=wide, count=1, dtype="float32", crs=UTM,
                       transform=Affine(1, 0, left, 0, -1, 2100), nodata=-9999) as dst:
        dst.write(heights, 1)
    return str(path)


def slope(height):
    return np.tile(height + (1000 + 4 * np.arange(60) + 2) / 10, (50, 1))


def test_heights_are_those_of_the_survey(tmp_path):
    dem = raster_dem([survey(tmp_path / "a.tif", 100)], *GRID, UTM, side=17)
    np.testing.assert_allclose(dem.data, slope(100), atol=.02)
    assert dem.transform == GRID[0]


def test_the_first_survey_wins_and_the_next_fills_its_gaps(tmp_path):
    west = survey(tmp_path / "west.tif", 100, right=1120)
    whole = survey(tmp_path / "whole.tif", 500)
    dem = raster_dem([west, whole], *GRID, UTM).data
    np.testing.assert_allclose(dem[:, :28], slope(100)[:, :28], atol=.02)
    np.testing.assert_allclose(dem[:, 32:], slope(500)[:, 32:], atol=.02)


def test_gaps_are_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="leave gaps"):
        raster_dem([survey(tmp_path / "west.tif", 100, right=1120)], *GRID, UTM)


def test_kept_grid_is_read_again_and_must_match(tmp_path):
    source, kept = survey(tmp_path / "a.tif", 100), tmp_path / "kept" / "dem.tif"
    first = raster_dem([source], *GRID, UTM, path=kept).data
    np.testing.assert_array_equal(raster_dem([], *GRID, UTM, path=kept).data, first)
    with pytest.raises(ValueError, match="different grid"):
        raster_dem([source], GRID[0], (50, 61), UTM, path=kept)

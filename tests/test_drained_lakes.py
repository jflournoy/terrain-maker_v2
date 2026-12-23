"""Tests for taking reservoirs off a DEM."""

import numpy as np
import pytest
from scipy import ndimage

from terrain_maker.terrain.hydrology.drained_lakes import drain_lake

CELL = 20.0


def flooded_valley(floor_m=0.0):
    """A valley falling to the south, 100 m of water behind a dam: (ground, dem, lake)."""
    row, col = np.mgrid[:200, :120]
    side = np.clip(np.abs(col - 60) * CELL - floor_m, 0, None)
    ground = 100 + (200 - row) * 1.0 + 0.5 * side
    level = ground[150, 60] + 60
    lake = (ground < level) & (row < 150)
    lake = ndimage.label(lake)[0] == ndimage.label(lake)[0][149, 60]
    dem = np.where(lake, level, ground)
    dem[150:153, 40:81] = np.maximum(dem[150:153, 40:81], level + 3)
    return ground, dem, lake


def test_the_valley_comes_back():
    ground, dem, lake = flooded_valley()
    valley = drain_lake(dem, lake, CELL)
    assert valley.level - valley.foot > 50
    error = valley.dem - ground
    assert np.abs(error[lake]).mean() < 0.15 * (valley.level - valley.foot)
    bed = valley.beds[0]
    assert np.abs(bed[:, 1] - 60).max() <= 3
    assert np.all(np.diff(valley.dem[tuple(bed.T)]) <= 1e-3)


def test_ground_away_from_the_lake_and_dam_is_untouched():
    _, dem, lake = flooded_valley()
    valley = drain_lake(dem, lake, CELL)
    far = ndimage.distance_transform_edt(~lake) * CELL > 500
    np.testing.assert_allclose(valley.dem[far], dem[far], rtol=1e-5)


def test_slopes_go_where_the_old_map_has_contours():
    ground, dem, lake = flooded_valley(floor_m=100.0)
    col = np.mgrid[:200, :120][1]
    contours = (np.abs(col - 60) * CELL > 100).astype(float)
    mapped, even = drain_lake(dem, lake, CELL, contours), drain_lake(dem, lake, CELL)
    assert np.abs(mapped.dem - ground)[lake].mean() < 0.7 * np.abs(even.dem - ground)[lake].mean()
    assert np.ptp(mapped.dem[120, 57:64]) < np.ptp(even.dem[120, 57:64])


def test_what_cannot_be_drained_is_refused():
    _, dem, lake = flooded_valley()
    with pytest.raises(ValueError, match="one connected"):
        drain_lake(dem, np.zeros_like(lake), CELL)
    with pytest.raises(ValueError, match="edge"):
        drain_lake(dem[:, 55:], lake[:, 55:] | True, CELL)
    with pytest.raises(ValueError, match="below its level"):
        drain_lake(np.full(dem.shape, 5.0), lake, CELL)

"""Tests for unrolling a path into a straight strip of land."""

import numpy as np
import pytest
from rasterio import Affine
from scipy import ndimage

from terrain_maker.terrain.unroll import _folded, unroll_path

CELL = 10.0
SIZE = 400
TRANSFORM = Affine(CELL, 0, 0, 0, -CELL, SIZE * CELL)


def grid(height):
    """Heights that are a function of x and y."""
    cols, rows = np.meshgrid(np.arange(SIZE) + 0.5, np.arange(SIZE) + 0.5)
    return height(*(TRANSFORM * (cols, rows)))


def winding(amplitude=150.0):
    x = np.linspace(600, 3400, 800)
    return np.column_stack([x, 2000 + amplitude * np.sin(x / 120)])


def test_straight_path_gives_the_land_as_it_is():
    strip = unroll_path(grid(lambda x, y: x + 2 * y), TRANSFORM, [(500, 2000), (3000, 2000)], 300)
    assert strip.dem.shape == (60, 250)
    cols, rows = np.meshgrid(np.arange(250) + 0.5, np.arange(60) + 0.5)
    along, across = strip.transform * (cols, rows)
    np.testing.assert_allclose(strip.dem, (500 + along) + 2 * (2000 + across), atol=0.01)


def test_left_of_the_walker_is_at_the_top():
    west_is_high = grid(lambda x, y: -x)
    strip = unroll_path(west_is_high, TRANSFORM, [(2000, 1000), (2000, 3000)], 200)     # going north
    assert (strip.dem[0] > strip.dem[-1]).all()


def test_heights_along_the_middle_are_those_of_the_path():
    dem, path = grid(lambda x, y: x + 3 * y), winding()
    strip = unroll_path(dem, TRANSFORM, path, 400)
    way = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    at = CELL * (np.arange(strip.dem.shape[1]) + 0.5)
    true = np.interp(at, way, path[:, 0] + 3 * path[:, 1])
    middle = strip.dem[[39, 40]].mean(axis=0)
    assert np.abs(middle - true)[2:-2].max() < 12      # about a cell


def test_length_is_the_way_walked():
    path = winding()
    strip = unroll_path(grid(lambda x, y: x), TRANSFORM, path, 100)
    assert strip.dem.shape[1] * CELL == pytest.approx(np.hypot(*np.diff(path, axis=0).T).sum(), abs=2 * CELL)


def test_easing_keeps_the_strip_from_folding():
    dem, path = grid(lambda x, y: x), winding()
    eased, stiff = (unroll_path(dem, TRANSFORM, path, 500, ease=ease) for ease in (1, 0.01))
    assert _folded(eased.x, eased.y) < 0.01 < 0.1 < _folded(stiff.x, stiff.y)


def test_smoothing_undoes_the_wander_of_a_gps():
    walked = np.array([(600.0, 2000.0), (3400.0, 2000.0)])
    at = np.linspace(0, 1, 280)
    recorded = walked[0] + at[:, None] * (walked[1] - walked[0]) + np.random.default_rng(0).normal(0, 6, (280, 2))
    strip = unroll_path(grid(lambda x, y: x), TRANSFORM, recorded, 100, smooth=60)
    middle = strip.y[[9, 10]].mean(axis=0)
    assert np.abs(middle - 2000)[10:-10].max() < 6 < np.abs(recorded[:, 1] - 2000).max()


def test_upright_strip_climbs_the_page_with_left_on_the_left():
    dem = grid(lambda x, y: x + 2 * y)
    strip = unroll_path(dem, TRANSFORM, [(1000, 2000), (3000, 2000)], 300, layers={"same": dem}).upright()
    assert strip.dem.shape == (200, 60)
    cols, rows = np.meshgrid(np.arange(60) + 0.5, np.arange(200) + 0.5)
    right, up = strip.transform * (cols, rows)
    np.testing.assert_allclose(strip.dem, (1000 + up) + 2 * (2000 - right), atol=0.01)      # going east, left is north
    np.testing.assert_allclose(strip.layers["same"], strip.dem)


def hilly():
    return grid(lambda x, y: 40 * np.sin(x / 300) + y / 20)


def test_keep_takes_out_the_long_turn_and_leaves_the_small_bends():
    turn = np.linspace(np.pi, 0, 1500)
    out = 1200 + 40 * np.sin(14 * turn)                       # wanders 40 m to each side of a half circle
    arch = np.column_stack([2000 + out * np.cos(turn), 1200 + out * np.sin(turn)])
    strip = unroll_path(hilly(), TRANSFORM, arch, 200, smooth=20, keep=600)
    ahead, aside = strip.path.T
    assert abs(aside[-1] - aside[0]) < 1
    assert ahead[-1] == pytest.approx(1200 * np.pi, rel=0.05)
    middle = aside[len(aside) // 4:-len(aside) // 4]
    assert 60 < np.ptp(middle) < 160                          # the circle alone would be hundreds
    col, row = ~strip.transform * strip.path[5:-5].T
    at = [ndimage.map_coordinates(np.nan_to_num(part), [row - 0.5, col - 0.5], order=1) for part in (strip.x, strip.y)]
    off = np.abs(np.hypot(at[0] - 2000, at[1] - 1200) - 1200)
    assert off.max() < 45                                     # the path on the strip is the path on the ground


def test_keeping_every_bend_gives_the_land_as_it_lies():
    strip = unroll_path(hilly(), TRANSFORM, winding(), 300, smooth=30, keep=np.inf)
    inside = np.isfinite(strip.dem)
    row, col = np.nonzero(inside)
    laid = np.column_stack(strip.transform * (col + 0.5, row + 0.5))
    ground = np.column_stack([strip.x[inside], strip.y[inside]])
    some, others = np.random.default_rng(0).choice(len(row), (2, 500))
    apart = [np.hypot(*(points[some] - points[others]).T) for points in (laid, ground)]
    np.testing.assert_allclose(*apart, atol=15)


def test_land_beyond_the_ends_goes_straight_on():
    dem, path = grid(lambda x, y: x + 2 * y), [(500, 2000), (3000, 2000)]
    strip = unroll_path(dem, TRANSFORM, path, 300, beyond=200)
    assert strip.dem.shape == (60, 250 + 2 * 20)
    cols, rows = np.meshgrid(np.arange(290) + 0.5, np.arange(60) + 0.5)
    along, across = strip.transform * (cols, rows)
    np.testing.assert_allclose(strip.dem, (500 + along) + 2 * (2000 + across), atol=0.01)
    np.testing.assert_allclose(strip.path[[0, -1]], [(5, 0), (2495, 0)], atol=0.01)


def test_path_keeps_its_place_on_the_land_with_more_beyond_its_ends():
    dem, path = hilly(), winding()
    strip = unroll_path(dem, TRANSFORM, path, 400, keep=1500, beyond=300)
    col, row = np.floor(~strip.transform * strip.path.T).astype(int)
    away = np.hypot(strip.x[row, col] - np.interp(np.arange(len(col)) + .5, *_steps(path, 0)),
                    strip.y[row, col] - np.interp(np.arange(len(col)) + .5, *_steps(path, 1)))
    assert away.max() < 3 * CELL
    assert np.isfinite(strip.dem[row, col]).all()


def _steps(path, axis):
    """The cells walked at each point of a path, and its x or y."""
    return np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))] / CELL, path[:, axis]


def test_layers_come_along():
    dem = grid(lambda x, y: x)
    strip = unroll_path(dem, TRANSFORM, winding(), 200, layers={"twice": 2 * dem})
    np.testing.assert_allclose(strip.layers["twice"], 2 * strip.dem, rtol=1e-5)


def test_land_beyond_the_elevation_is_missing_but_the_path_must_be_on_it():
    dem = grid(lambda x, y: x)
    strip = unroll_path(dem, TRANSFORM, [(500, 100), (3000, 100)], 300)
    assert np.isnan(strip.dem[-1]).all() and np.isfinite(strip.dem[0]).all()
    with pytest.raises(ValueError, match="no elevation"):
        unroll_path(dem, TRANSFORM, [(500, 2000), (9000, 2000)], 300)


@pytest.mark.parametrize("path, half_width, words", [
    ([(500, 500), (500, 500)], 300, "less than two cells"), ([1, 2, 3], 300, "shape"),
    ([(500, 500), (900, 900)], 1, "half_width")])
def test_unusable_input_is_refused(path, half_width, words):
    with pytest.raises(ValueError, match=words):
        unroll_path(grid(lambda x, y: x), TRANSFORM, path, half_width)

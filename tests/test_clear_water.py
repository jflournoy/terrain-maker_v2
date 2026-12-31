"""A river dug into made-up ground, and what one sees through it."""

import numpy as np
import pytest
from PIL import Image
from rasterio import Affine

from terrain_maker.terrain.clear_water import SUNK_M, fill_river
from terrain_maker.terrain.map_render import render_overhead, terrain_from_grid

TF = Affine(2.0, 0, 500_000, 0, -2.0, 4_000_000)


def valley(steep=0.0):
    """A plain that falls to the south, with a river 20 cells wide down its middle."""
    rows, cols = np.mgrid[:80, :90]
    return 100 - steep * 2.0 * rows + 0.01 * np.abs(cols - 45), np.abs(cols - 45) < 10


def test_the_bed_slopes_down_from_the_banks_to_the_deepest():
    ground, wet = valley()
    bed, water = fill_river(ground, wet, TF, deepest=3.0)
    assert np.array_equal(bed[~wet], ground[~wet])
    dug = (ground - bed)[40]
    assert dug.max() == pytest.approx(3.0, abs=.01) and dug[45] == pytest.approx(3.0, abs=.02)
    assert 0 < dug[36] < dug[38] < 3.0
    assert np.nanmax(np.abs(water.surface - (ground - SUNK_M))[wet]) < 0.1
    assert np.isnan(water.surface[:, :30]).all()


def test_steep_water_is_white_and_shallow():
    pool, wet = valley()
    fall, _ = valley(steep=1.0)
    still, white = (fill_river(ground, wet, TF, deepest=3.0) for ground in (pool, fall))
    foam = white[1].foam[20:60, 36:55]
    assert still[1].foam.max() == 0 and foam.mean() > 0.8
    along, across = (np.abs(np.diff(foam, axis=axis)).mean() for axis in (0, 1))
    assert along < 0.5 * across                        # streaks run down the river
    assert (fall - white[0])[40, 45] < (pool - still[0])[40, 45]


def test_rocks_stand_out_of_the_water():
    ground, wet = valley()
    ground[40, 45] += 4
    bed, water = fill_river(ground, wet, TF)
    assert bed[40, 45] == ground[40, 45] > water.surface[40, 45] + 2


def test_no_water_raises():
    ground, wet = valley()
    with pytest.raises(ValueError, match="wet"):
        fill_river(ground, wet & False, TF)


def test_the_bed_shows_through_and_deep_water_takes_red_out(tmp_path):
    ground, wet = valley()
    seen = {}
    for deepest in (0.3, 6.0):
        bed, water = fill_river(ground, wet, TF, deepest=deepest)
        terrain = terrain_from_grid(bed, TF, "EPSG:32611",
                                    lambda z: np.full((*z.shape, 3), 230, np.uint8), target_vertices=8000)
        path = tmp_path / f"{deepest}.png"
        render_overhead(terrain, path, 160, exaggeration=1.0, samples=8, water=water)
        rgb = np.asarray(Image.open(path).convert("RGB")).astype(float)
        seen[deepest] = rgb[rgb.shape[0] // 2, 74:86].mean(axis=0)
    shallow, deep = seen[0.3], seen[6.0]
    assert deep[0] < 0.5 * shallow[0]
    assert deep[2] > 1.5 * deep[0]

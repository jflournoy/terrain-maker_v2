"""A river dug into made-up ground, and what one sees through it."""

import numpy as np
import pytest
from PIL import Image
from rasterio import Affine

from terrain_maker.terrain.clear_water import fill_river
from terrain_maker.terrain.map_render import render_overhead, terrain_from_grid

TF = Affine(2.0, 0, 500_000, 0, -2.0, 4_000_000)


def valley(steep=0.0):
    """A plain that falls to the south, with a river 20 cells wide down its middle."""
    rows, cols = np.mgrid[:80, :90]
    return 100 - steep * 2.0 * rows + 0.01 * np.abs(cols - 45), np.abs(cols - 45) < 10


def test_the_river_is_smooth_and_as_wide_as_the_mask():
    ground, wet = valley(steep=0.2)
    rough = ground + np.where(wet, np.random.default_rng(1).normal(0, 0.3, ground.shape), 0)
    bed, water = fill_river(rough, wet, TF, depth=2.0)
    assert np.array_equal(bed[~wet], rough[~wet])
    assert (bed[wet] <= water.surface[wet] - 2.0 + 1e-9).all()
    middle = water.surface[20:60, 36:55]
    assert np.abs(middle - ground[20:60, 36:55]).max() < 0.4
    assert np.abs(np.diff(middle, axis=1)).max() < 0.1                # flat from bank to bank
    assert np.isfinite(water.surface).any(axis=0).sum() == wet.any(axis=0).sum() + 2      # its edges lie in the banks


def test_rocks_do_not_stand_out_of_the_water():
    ground, wet = valley()
    ground[40, 45] += 4
    bed, water = fill_river(ground, wet, TF, depth=2.0)
    assert bed[40, 45] == pytest.approx(water.surface[40, 45] - 2)


def test_no_water_raises():
    ground, wet = valley()
    with pytest.raises(ValueError, match="wet"):
        fill_river(ground, wet & False, TF)


def test_the_bed_shows_through_and_deep_water_takes_red_out(tmp_path):
    ground, wet = valley()
    seen = {}
    for depth in (0.3, 6.0):
        bed, water = fill_river(ground, wet, TF, depth=depth)
        terrain = terrain_from_grid(bed, TF, "EPSG:32611",
                                    lambda z: np.full((*z.shape, 3), 230, np.uint8), target_vertices=8000)
        path = tmp_path / f"{depth}.png"
        render_overhead(terrain, path, 160, exaggeration=1.0, samples=8, water=water)
        rgb = np.asarray(Image.open(path).convert("RGB")).astype(float)
        seen[depth] = rgb[rgb.shape[0] // 2, 74:86].mean(axis=0)
    shallow, deep = seen[0.3], seen[6.0]
    assert deep[0] < 0.5 * shallow[0]
    assert deep[2] > 1.5 * deep[0]

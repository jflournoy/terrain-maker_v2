"""Least-cost drainage trees."""

import numpy as np
import pytest

from terrain_maker.terrain.hydrology.accumulation import accumulate
from terrain_maker.terrain.hydrology.drainage_tree import (
    downstream_path, drain_to_water, drainage_tree, trace_channels)


def edge(shape):
    m = np.zeros(shape, bool)
    m[0], m[-1], m[:, 0], m[:, -1] = True, True, True, True
    return m


def test_every_cell_drains_and_area_is_conserved():
    z = np.random.default_rng(1).random((60, 80))
    tree = drainage_tree(z, edge(z.shape))
    area = accumulate(tree.flow_direction())
    assert len(tree.order) == z.size
    assert area.ravel()[tree.parent == -1].sum() == z.size


def test_a_tilted_valley_gathers_on_its_floor():
    y, x = np.mgrid[0:41, 0:100]
    z = np.abs(y - 20) + 0.1 * x
    out = np.zeros(z.shape, bool)
    out[20, 0] = True
    tree = drainage_tree(z, out)
    area = accumulate(tree.flow_direction())
    assert area[20, 0] == z.size
    # Not the last column: it is the divide, where no cell has anything upstream
    assert (area[:, :-1].argmax(axis=0) == 20).all()
    _, dist = downstream_path(tree, 10.0)
    assert dist[20, 50] == pytest.approx(500)


def test_a_pit_is_left_by_its_lowest_way_out():
    z = np.full((9, 15), 10.0)
    z[4, 1:12] = [3, 4, 5, 6, 7, 6, 4, 2, 1, 2, 4]
    out = np.zeros(z.shape, bool)
    out[4, 0] = True
    tree = drainage_tree(z, out)
    i, path = 4 * 15 + 9, []
    while i >= 0:
        path.append(i % 15)
        assert i // 15 == 4
        i = tree.parent[i]
    assert path == list(range(9, -1, -1))


def test_ridges_run_along_the_crest_through_saddles():
    y, x = np.mgrid[0:61, 0:200]
    crest = 100 + 30 * np.cos(2 * np.pi * x / 60) + 0.05 * x
    z = crest - 2.0 * np.abs(y - 30)
    summit = np.zeros(z.shape, bool)
    summit[np.unravel_index(z.argmax(), z.shape)] = True
    tree = drainage_tree(-z, summit)
    area = accumulate(tree.flow_direction())
    assert (area[:, 5:170].argmax(axis=0) == 30).all()


def test_two_seas_and_inactive_cells():
    x = np.tile(np.arange(21.0), (5, 1))
    z = 10 - np.abs(x - 10)
    out = np.zeros(z.shape, bool)
    out[:, 0] = out[:, -1] = True
    active = np.ones(z.shape, bool)
    active[2, 5] = False
    root, dist = downstream_path(drainage_tree(z, out, active), 1.0)
    assert (root[:, 3] % 21 == 0).all() and (root[:, 17] % 21 == 20).all()
    assert root[2, 5] == -1 and np.isnan(dist[2, 5])


def test_channels_cover_the_network_without_repeats_and_connect():
    z = np.random.default_rng(2).random((80, 80)) + np.linspace(0, 3, 80)
    out = np.zeros(z.shape, bool)
    out[:, 0] = True
    tree = drainage_tree(z, out)
    area = accumulate(tree.flow_direction())
    lines = trace_channels(tree, area, 20)
    assert set(np.concatenate(lines)) >= set(np.flatnonzero((area >= 20).ravel() & (tree.parent != -1)))
    for l in lines:
        assert (tree.parent[l[1:]] == l[:-1]).all()
    own = np.concatenate([l[1:] for l in lines])
    assert len(own) == len(set(own))


@pytest.mark.parametrize("kwargs, match", [
    (dict(outlets=np.zeros((4, 4), bool)), "No active outlet"),
    (dict(outlets=np.ones((3, 4), bool)), "same 2D shape"),
])
def test_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        drainage_tree(np.zeros((4, 4)), **kwargs)


def test_nan_is_an_error():
    z = np.zeros((4, 4))
    z[1, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        drainage_tree(z, np.ones((4, 4), bool))


def test_accumulate_sums_weights_down_the_tree():
    z = np.random.default_rng(3).random((30, 40))
    tree = drainage_tree(z, edge(z.shape))
    weights = np.random.default_rng(4).random(z.shape)
    total = accumulate(tree.flow_direction(), weights)
    assert total.ravel()[tree.parent == -1].sum() == pytest.approx(weights.sum())
    slow = weights.ravel().copy()
    for i in tree.order[::-1]:
        if tree.parent[i] >= 0:
            slow[tree.parent[i]] += slow[i]
    assert np.allclose(total.ravel(), slow)
    with pytest.raises(ValueError, match="must match"):
        accumulate(tree.flow_direction(), weights[1:])


def test_accumulate_reports_a_cycle():
    with pytest.raises(RuntimeError, match="Cycle"):
        accumulate(np.array([[1, 16]], np.uint8))


def test_conditioning_runs_with_its_defaults():
    from terrain_maker.terrain.hydrology.conditioning import condition_dem_spec

    y, x = np.mgrid[0:20, 0:20]
    z = (x + 0.1 * y + 5).astype(np.float32)
    z[10, 10] = 1
    filled, _, _ = condition_dem_spec(z)
    assert np.isfinite(filled).all()


class TestBasinDivides:
    """Two valleys running south, parted by a crest along the middle column."""

    @pytest.fixture
    def valleys(self):
        from terrain_maker.terrain.hydrology.accumulation import accumulate
        row, col = np.mgrid[:40, :41]
        z = np.abs(np.abs(col - 20) - 10) + 0.01 * (40 - row)
        out = np.zeros(z.shape, bool)
        out[-1, [10, 30]] = True
        tree = drainage_tree(z, out)
        return tree, accumulate(tree.flow_direction(), np.ones(z.shape))

    def test_the_crest_between_basins_is_the_only_large_divide(self, valleys):
        from terrain_maker.terrain.hydrology.drainage_tree import basin_divides
        tree, area = valleys
        segments, size = basin_divides(tree, area, min_area=300, smooth=0)
        assert len(segments) >= 40
        assert ((segments[..., 0] >= 20) & (segments[..., 0] <= 21)).all()
        assert set(segments[..., 1].ravel()) == set(range(41))
        assert (size >= 300).all()

    def test_a_basin_larger_than_the_map_has_no_divide(self, valleys):
        from terrain_maker.terrain.hydrology.drainage_tree import basin_divides
        tree, area = valleys
        assert len(basin_divides(tree, area, min_area=2000)[0]) == 0


def test_land_drains_to_the_sea_or_off_the_map():
    y, x = np.mgrid[0:9, 0:12]
    z = x + 3.0 * np.abs(y - 4)     # a valley that falls to the sea
    sea = x < 3
    tree = drain_to_water(z, sea)
    root, _ = downstream_path(tree, 1.0)
    # Only the column of sea beside the land takes part, and the middle row runs to it
    assert (tree.parent.reshape(z.shape)[:, :2] == -2).all()
    assert (root[4, 3:11] % 12 == 2).all()
    # The high edge is an outlet of its own
    assert root[4, 11] == 4 * 12 + 11

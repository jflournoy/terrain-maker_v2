"""Terrain-aware road generalization."""

import numpy as np
import pytest
from rasterio.transform import from_origin

from terrain_maker.terrain.road_styling import (
    climb_winding, find_passes, grade_roads, resample_line, road_coverage, route_centerlines,
    stylize_network, stylize_road, terrain_control)

CELL = 50.0
T = from_origin(0, 20_000, CELL, CELL)
YY, XX = np.mgrid[0:400, 0:800]
X = (XX + 0.5) * CELL
Y = 20_000 - (YY + 0.5) * CELL


def wiggly(wavelength, amplitude=150.0):
    x = np.arange(3000, 37_000, 50.0)
    return resample_line(np.column_stack([x, 10_000 + amplitude * np.sin(2 * np.pi * x / wavelength)]), 50.0)


def amplitude(xy):
    mid = xy[len(xy) // 4: 3 * len(xy) // 4]
    return np.ptp(mid[:, 1]) / 2


def test_resample_is_even_and_keeps_ends():
    p = resample_line([[0, 0], [100, 0], [100, 0], [100, 230]], 10)
    assert np.allclose(p[[0, -1]], [[0, 0], [100, 230]])
    assert np.allclose(np.hypot(*np.diff(p, axis=0).T), 10, atol=0.5)


def test_control_is_zero_on_a_plain_and_one_in_a_canyon():
    road = resample_line([[3000, 10_000], [37_000, 10_000]], 50)
    assert terrain_control(road, np.full(X.shape, 300.0), T).max() == 0
    canyon = np.minimum(np.abs(Y - 10_000), 800) * 0.5
    assert terrain_control(road, canyon, T).min() > 0.99


@pytest.mark.parametrize("dem", [0.4 * Y, -0.5 * np.abs(Y - 10_000)], ids=["bench", "ridge"])
def test_control_sees_benches_and_ridges(dem):
    road = resample_line([[3000, 10_000], [37_000, 10_000]], 50)
    assert terrain_control(road, dem, T).min() > 0.99


def test_bends_vanish_on_open_ground_and_survive_where_dictated():
    road = wiggly(3000)
    open_road = stylize_road(road, np.zeros(len(road)))
    held = stylize_road(road, np.ones(len(road)), exaggerate=0)
    assert amplitude(open_road) < 0.05 * 150
    assert amplitude(held) > 0.95 * 150


def test_smoothing_wavelength_is_the_half_amplitude_point():
    road = wiggly(4000, amplitude=40)
    out = stylize_road(road, np.zeros(len(road)), open_m=4000)
    assert amplitude(out) == pytest.approx(20, rel=0.05)


def test_winding_needs_both_turning_and_climbing():
    bends = wiggly(800, amplitude=200)
    straight = resample_line([[3000, 10_000], [37_000, 10_000]], 50)
    slope = 0.08 * X
    middle = slice(60, -60)
    assert climb_winding(bends, slope, T)[middle].min() > 0.9
    assert climb_winding(bends, np.zeros(X.shape), T).max() == 0
    assert climb_winding(straight, slope, T).max() < 0.01


def test_winding_climbs_keep_the_surveyed_line():
    road = resample_line(wiggly(800, amplitude=120), 25)
    kept = stylize_road(road, np.ones(len(road)), np.ones(len(road)), exaggerate=0)
    lost = stylize_road(road, np.ones(len(road)), exaggerate=0)
    assert amplitude(kept) > 0.9 * 120
    assert amplitude(lost) < 0.5 * 120


def test_coverage_measures_road_area():
    # Oblique, so sub-cell edges average out instead of all rounding the same way
    road = np.array([[1000.0, 10_000.0], [9000.0, 12_345.0]])
    c = road_coverage([road], [120.0], T, X.shape)
    assert 0 <= c.min() and c.max() <= 1
    length = np.hypot(8000, 2345)
    assert c.sum() * CELL ** 2 == pytest.approx(length * 120 + np.pi * 60 ** 2, rel=0.03)
    flat = road_coverage([road], [120.0], T, X.shape, cap="flat")
    assert flat.sum() * CELL ** 2 == pytest.approx(length * 120, rel=0.01)
    line = resample_line(road, 50)
    taper = road_coverage([line], [np.linspace(40, 200, len(line))], T, X.shape)
    assert taper[:, 150:].sum() > 2 * taper[:, 20:50].sum()


def test_grading_levels_the_road_and_leaves_the_rest():
    road = resample_line([[3000, 10_000], [37_000, 10_000]], 50)
    hillside = 0.3 * Y
    out = grade_roads(hillside, T, [road], width_m=200, shoulder_m=150, max_cut_m=100)
    bench = np.abs(Y - 10_000) < 100
    inside = (X > 4000) & (X < 36_000)
    assert np.ptp(out[bench & inside]) < 1
    assert np.array_equal(out[np.abs(Y - 10_000) > 260], hillside[np.abs(Y - 10_000) > 260])
    assert np.abs(grade_roads(hillside, T, [road], max_cut_m=5) - hillside).max() <= 5 + 1e-6


def test_grading_a_road_in_pieces_leaves_no_ridges_beside_it():
    fine = from_origin(0, 1500, 4, 4)
    y, x = 1500 - 4 * (np.mgrid[0:375, 0:750] + 0.5) * [[[1]], [[-1]]]
    x = x - 1500
    ground = 0.15 * x + 0.5 * y + 8 * np.sin(x / 40)
    road = resample_line([[200, 750], [2800, 750]], 40)
    pieces = [road[i:i + 2] for i in range(len(road) - 1)]
    out = grade_roads(ground, fine, pieces, width_m=60, shoulder_m=60, max_cut_m=100)
    assert np.allclose(out, grade_roads(ground, fine, [road], width_m=60, shoulder_m=60, max_cut_m=100))
    # On the bench, the road climbs steadily: no steps from one cell to the next
    bench = out[np.abs(y[:, 0] - 750) < 25][:, 125:625]
    assert np.abs(np.diff(bench, 2, axis=1)).max() < 0.05


def test_exaggeration_grows_dictated_bends():
    road = wiggly(3000)
    out = stylize_road(road, np.ones(len(road)), exaggerate=0.4)
    assert amplitude(out) == pytest.approx(1.4 * 150, rel=0.05)


def test_shift_limit_and_fixed_ends():
    road = wiggly(5000, amplitude=600)
    out = stylize_road(road, np.zeros(len(road)), max_shift_m=200)
    assert np.hypot(*(out - road).T).max() <= 200
    assert np.allclose(out[[0, -1]], road[[0, -1]], atol=0.01)


def test_finds_the_pass_but_not_a_hilltop():
    road = resample_line([[3000, 10_000], [37_000, 10_000]], 50)
    crest = 400 * np.exp(-((X - 20_000) / 3000) ** 2)
    notch = 1 - 0.5 * np.exp(-((Y - 10_000) / 500) ** 2)
    found = find_passes(road, crest * notch, T)
    assert len(found) == 1
    assert found[0]["x"] == pytest.approx(20_000, abs=100)
    assert find_passes(road, crest * np.exp(-((Y - 10_000) / 3000) ** 2), T) == []


def test_carriageways_merge_and_far_ones_stay_apart():
    x = np.arange(0, 20_000, 100.0)
    apart = 1000 * np.exp(-((x - 10_000) / 2500) ** 4)
    a = np.column_stack([x, 15 + apart])
    b = np.column_stack([x, -15 - apart])
    merged = route_centerlines([np.column_stack([x, 0 * x + 15]), np.column_stack([x, 0 * x - 15])])
    assert len(merged) == 1
    assert np.abs(merged[0][:, 1]).max() <= 20
    split = route_centerlines([a, b])
    assert len(split) == 2


def test_network_junctions_meet_and_shared_stretches_coincide():
    main = wiggly(5000, amplitude=250)
    joins = main[300]
    side = resample_line([[joins[0], 15_000], [joins[0], joins[1] + 700]], 50)
    shares = np.vstack([resample_line([[5000, 4000], main[200]], 50), main[201:400] + [0, 30]])
    shares = resample_line(shares, 50)
    a, b, c = stylize_network([main, side, shares], np.zeros(X.shape), T)
    assert np.hypot(*(a["styled"] - main).T).max() > 100
    gap = lambda p: np.hypot(*(a["styled"] - p).T).min()
    assert gap(b["styled"][-1]) < 1
    assert max(gap(p) for p in c["styled"][-150:]) < 30


def test_errors():
    road = wiggly(3000)
    with pytest.raises(ValueError, match="leaves the DEM"):
        terrain_control(road + [30_000, 0], np.zeros(X.shape), T)
    with pytest.raises(ValueError, match="control values"):
        stylize_road(road, np.zeros(3))
    with pytest.raises(ValueError, match="No lines"):
        route_centerlines([])

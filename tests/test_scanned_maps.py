"""Scanned maps: joining sheets on a grid, and finding how far a survey sits from the ground."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from scipy import ndimage

from terrain_maker.terrain.scanned_maps import (
    Sheet, Shifts, contour_ink, fit_shift, load_sheets, measure_shifts, paper_color)

CELL = 8.0
GRID = from_origin(480000, 3630000, CELL, CELL)
SHAPE = (900, 900)


@pytest.fixture(scope="module")
def ground():
    rng = np.random.default_rng(4)
    rough = ndimage.gaussian_filter(rng.normal(size=SHAPE), 18)
    return (rough / rough.std() * 45 + 200).astype(np.float32)


def survey(dem, east, north, interval=8.0):
    """A paper map of dem with brown contours, drawn (east, north) metres away from the truth."""
    level = np.floor(dem / interval)
    line = (np.diff(level, axis=0, prepend=level[:1]) != 0) | (np.diff(level, axis=1, prepend=level[:, :1]) != 0)
    line = ndimage.shift(line.astype(np.float32), (-north / CELL, east / CELL), order=0, mode="nearest")
    paper, ink = np.array([.96, .92, .78], np.float32), np.array([.70, .42, .22], np.float32)
    return paper + (ink - paper) * line[..., None]


def test_a_displaced_survey_is_moved_back(ground):
    rgb = survey(ground, east=-160, north=-96)
    shifts = measure_shifts(contour_ink(rgb, paper_color(rgb)), ground, GRID)
    (east, north), rms = fit_shift(shifts, GRID, SHAPE)
    assert np.abs(east - 160).max() < 24 and np.abs(north - 96).max() < 24
    assert rms < 16


def test_one_wild_window_does_not_change_the_fit():
    x, y = (a.ravel() for a in np.meshgrid(np.arange(5) * 1000.0 + 480500, 3629500 - np.arange(5) * 1000.0))
    east, north = np.full(25, 150.0), np.full(25, 180.0)
    east[7], north[7] = -400, 300
    (e, n), rms = fit_shift(Shifts(x, y, east, north, np.full(25, 0.6)), GRID, (50, 50))
    np.testing.assert_allclose(e, 150, atol=1e-2)
    np.testing.assert_allclose(n, 180, atol=1e-2)
    assert rms < 1e-6


def test_disagreeing_windows_are_refused():
    n = np.arange(6.0)
    with pytest.raises(ValueError, match="too few"):
        fit_shift(Shifts(n, n, n * 300, -n * 300, np.full(6, 0.6)), GRID, (5, 5))


def test_flat_ground_has_nothing_to_match():
    with pytest.raises(ValueError, match="relief"):
        measure_shifts(np.ones((400, 400)), np.zeros((400, 400)), GRID)


@pytest.fixture
def sheets(tmp_path):
    """Two sheets that meet at 32.75 N, red to the north and blue to the south, with margins."""
    out = []
    for name, south, color in (("north", 32.75, (200, 0, 0)), ("south", 32.50, (0, 0, 200))):
        path = tmp_path / f"{name}.tif"
        with rasterio.open(path, "w", driver="GTiff", width=300, height=300, count=3, dtype="uint8",
                           crs="EPSG:4267", transform=from_origin(-117.30, south + 0.30, 0.0012, 0.0012)) as dst:
            for band, value in enumerate(color):
                dst.write(np.full((300, 300), value, np.uint8), band + 1)
        out.append(Sheet(str(path), (south, -117.25, south + 0.25, -117.0)))
    return out


def test_sheets_are_cut_at_their_frames_and_joined(sheets):
    grid, shape = from_origin(-117.27, 32.80, 0.001, 0.001), (100, 60)
    rgb = load_sheets(sheets, grid, shape, "EPSG:4267")
    assert np.isnan(rgb[:, :19]).all()                    # west of the frame
    assert (rgb[:49, 21:, 0] > .7).all() and (rgb[51:, 21:, 2] > .7).all()


def test_moving_a_map_north_moves_its_join(sheets):
    grid, shape = from_origin(-117.20, 32.80, 0.001, 0.001), (100, 20)
    move = np.zeros(shape), np.full(shape, 0.02)
    rgb = load_sheets(sheets, grid, shape, "EPSG:4267", move)
    assert (rgb[:29, :, 0] > .7).all() and (rgb[31:, :, 2] > .7).all()


def test_a_sheet_off_the_grid_is_an_error(sheets):
    with pytest.raises(ValueError, match="does not reach"):
        load_sheets(sheets, from_origin(-110, 40, 0.001, 0.001), (10, 10), "EPSG:4267")


class TestMappedWater:
    """A square bay outlined in blue, with a small break in the outline and a marsh beside it."""

    @pytest.fixture
    def ink(self):
        ink = np.zeros((200, 200))
        ink[50:150, 50:53] = ink[50:150, 147:150] = ink[50:53, 50:150] = ink[147:150, 50:150] = 0.8
        ink[50:53, 98:102] = 0
        ink[60:110, 160:195] = 0.5
        return ink

    def test_water_stops_at_the_coast_despite_a_break(self, ink):
        from terrain_maker.terrain.scanned_maps import mapped_water
        water, _ = mapped_water(ink, [(100, 100)], 8.0)
        assert water[60:140, 60:140].all()
        assert not water[:44].any() and not water[:, :44].any()

    def test_marsh_is_patches_and_not_lines(self, ink):
        from terrain_maker.terrain.scanned_maps import mapped_water
        _, marsh = mapped_water(ink, [(100, 100)], 8.0)
        assert marsh[85, 178] and not marsh[:, :140].any()

    def test_seed_on_the_coast_is_an_error(self, ink):
        from terrain_maker.terrain.scanned_maps import mapped_water
        with pytest.raises(ValueError, match="Seeds on ink"):
            mapped_water(ink, [(100, 51)], 8.0)

    def test_blue_ink_counts_and_black_does_not(self):
        from terrain_maker.terrain.scanned_maps import water_ink
        paper = np.full((1, 2, 3), 0.9)
        ink = water_ink(np.array([[[0.3, 0.5, 0.8], [0.1, 0.1, 0.1]]]), paper)
        assert ink[0, 0] > 0.5 and ink[0, 1] == 0


def test_follow_line_keeps_to_the_ink():
    from terrain_maker.terrain.scanned_maps import follow_line
    ink = np.zeros((60, 60), np.float32)
    ink[10, 5:50] = 1
    ink[10:50, 49] = 1      # the line turns a corner that the straight way would cut
    line = follow_line(ink, [(12, 6), (48, 47)])
    assert (ink[tuple(line.T)] == 1).all()
    assert (np.abs(np.diff(line, axis=0)).max(axis=1) == 1).all()


def test_follow_line_needs_ink_near_each_point():
    from terrain_maker.terrain.scanned_maps import follow_line
    ink = np.zeros((40, 40), np.float32)
    ink[5] = 1
    with pytest.raises(ValueError, match="no ink"):
        follow_line(ink, [(5, 5), (30, 30)])


def test_split_tint_parts_lines_from_flat_colors():
    from terrain_maker.terrain.scanned_maps import split_tint

    rose, paper = np.array([.95, .7, .65]), np.array([1, .98, .9])
    flat = np.where((np.arange(240) < 120)[None, :, None], rose, paper) * np.ones((240, 240, 1))
    ink = np.ones((240, 240, 1))
    ink[::20] = 0.2
    rgb = (flat * ink).astype(np.float32)
    rgb[:40] = np.nan
    lines, tint = split_tint(rgb, 4)
    assert np.isnan(lines[:10]).all() and np.isfinite(lines[10:]).all()
    np.testing.assert_allclose(tint[12:, :28], np.broadcast_to(rose, tint[12:, :28].shape), atol=0.01)
    np.testing.assert_allclose(tint[12:, 32:], np.broadcast_to(paper, tint[12:, 32:].shape), atol=0.01)
    np.testing.assert_allclose(lines[15], 0.8, atol=0.01)      # one row in four of a block has ink of 0.2
    np.testing.assert_allclose(lines[16], 1, atol=0.01)

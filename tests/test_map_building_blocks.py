"""Elevation tiles, sea masks, flood levels, flow lines, peak flow, shoreline colors, map images."""

import numpy as np
import pytest
from PIL import Image
from rasterio import Affine

from terrain_maker.terrain import elevation_tiles
from terrain_maker.terrain.color_mapping import shoreline_colormap
from terrain_maker.terrain.hydrology.conditioning import detect_ocean_mask
from terrain_maker.terrain.hydrology.drainage_tree import (
    DrainageTree, drainage_tree, flood_level)
from terrain_maker.terrain.hydrology.accumulation import accumulate
from terrain_maker.terrain.hydrology.peak_flow import (
    CALIFORNIA_DESERT, CALIFORNIA_SOUTH_COAST, KM2_PER_MI2, M3_PER_FT3, MM_PER_INCH, peak_flow,
    within_range)
from terrain_maker.terrain.map_render import MapImage
from terrain_maker.terrain.visualization.flow_lines import (
    FlowLines, draw_segments, flow_lines, nearest_line)
from terrain_maker.terrain.web_export import (
    encode_terrarium, write_flood_barriers, write_flow_directions)

BBOX = (32.6, -117.3, 32.9, -116.9)
UTM = "EPSG:32611"


@pytest.fixture
def tiles(tmp_path, monkeypatch):
    """Tiles whose height is their Web Mercator easting in kilometres, served without a network."""
    calls = []

    def get(url, timeout):
        z, x, _ = (int(v) for v in url.removesuffix(".png").split("/")[-3:])
        calls.append(url)
        cell = 2 * elevation_tiles._HALF_WORLD_M / 2**z / 256
        east = -elevation_tiles._HALF_WORLD_M + (x * 256 + np.arange(256) + 0.5) * cell
        path = tmp_path / "tile.png"
        Image.fromarray(encode_terrarium(np.tile(east / 1000, (256, 1)))).save(path)

        class Response:
            content = path.read_bytes()

            def raise_for_status(self):
                pass

        return Response()

    monkeypatch.setattr(elevation_tiles.requests, "get", get)
    return calls


def test_tile_numbers_match_the_published_scheme():
    assert elevation_tiles.lonlat_to_tile(-117.16, 32.72, 10) == (178, 413)


def test_tile_dem_puts_heights_where_they_belong_and_caches(tiles, tmp_path):
    from pyproj import Transformer

    path = tmp_path / "dem.tif"
    dem, tf, crs = elevation_tiles.tile_dem(BBOX, 10, UTM, 200, tmp_path / "c", path=path)
    r, c = 40, 100
    east, _ = Transformer.from_crs(UTM, "EPSG:3857", always_xy=True).transform(*(tf * (c + 0.5, r + 0.5)))
    assert dem[r, c] == pytest.approx(east / 1000, abs=0.02)
    n = len(tiles)
    again = elevation_tiles.tile_dem(BBOX, 10, UTM, 200, tmp_path / "c", path=path)
    assert len(tiles) == n and np.array_equal(again.data, dem)
    with pytest.raises(ValueError, match="different grid"):
        elevation_tiles.tile_dem(BBOX, 10, UTM, 300, tmp_path / "c", path=path)


def test_tile_dem_fetches_the_tiles_under_the_corners_of_its_grid(tiles, tmp_path):
    # Near the edge of its zone a grid leans well past the bbox
    dem, _, _ = elevation_tiles.tile_dem((45.40, -78.98, 45.74, -78.36), 12, "EPSG:32617", 200, tmp_path / "c")
    assert np.isfinite(dem).all()


def test_a_download_that_breaks_partway_is_tried_again(tiles, tmp_path, monkeypatch):
    working, broken = elevation_tiles.requests.get, []

    def get(url, timeout):
        if not broken:
            broken.append(url)
            raise elevation_tiles.requests.exceptions.ChunkedEncodingError("cut off")
        return working(url, timeout)

    monkeypatch.setattr(elevation_tiles.requests, "get", get)
    monkeypatch.setattr(elevation_tiles.time, "sleep", lambda s: None)
    assert elevation_tiles.fetch_tile(10, 178, 413, tmp_path / "c").shape == (256, 256)
    assert len(broken) == len(tiles) == 1


def test_ocean_can_be_limited_to_named_borders_and_cleared_of_specks():
    z = np.full((9, 12), 10.0)
    z[:, :4] = -1
    z[4, 2] = 5
    z[:, -2:] = -30
    sea = detect_ocean_mask(z, borders=("left",), min_island_cells=2)
    assert sea[:, :4].all() and not sea[:, 4:].any()
    assert detect_ocean_mask(z)[:, -1].all() and not detect_ocean_mask(z)[4, 2]
    with pytest.raises(ValueError, match="borders"):
        detect_ocean_mask(z, borders=("west",))


def levee():
    z = np.full((5, 7), 9.0)
    z[2] = [-5, 1, 4, 0.5, 2, 3, 9]
    return z


def test_flood_level_is_the_barrier_in_the_way(tmp_path):
    z = levee()
    level = flood_level(z, drainage_tree(z, z <= -5))
    assert level[2].tolist() == [-5, 1, 4, 4, 4, 4, 9]
    out = np.asarray(Image.open(write_flood_barriers(z, level, tmp_path / "b.png"))).astype(int)
    assert (out[2, :, 0] * 256 + out[2, :, 1]).tolist() == [0, 0, 0, 350, 200, 100, 0]


def test_flow_directions_follow_the_tree(tmp_path):
    z = levee()
    tree = drainage_tree(z, z <= -5)
    code = np.asarray(Image.open(write_flow_directions(tree, tmp_path / "f.png")))
    assert code[2].tolist() == [8, 4, 4, 4, 4, 4, 4]
    bad = DrainageTree(np.array([-1, 0, 1, 0, 3]), tree.order, (1, 5))
    with pytest.raises(ValueError, match="neighbouring"):
        write_flow_directions(bad, tmp_path / "f.png")


def test_flow_lines_run_down_the_valley_and_skip_flats():
    y, x = np.mgrid[0:41, 0:100]
    z = 5.0 * np.abs(y - 20) + x
    out = np.zeros(z.shape, bool)
    out[20, 0] = True
    tree = drainage_tree(z, out)
    area = accumulate(tree.flow_direction())
    lines = flow_lines(tree, area, 200, z)
    assert np.allclose(lines.segments[..., 1], 20.5)
    assert (lines.segments[:, 1, 0] > lines.segments[:, 0, 0]).all()
    with pytest.raises(ValueError, match="No channel"):
        flow_lines(tree, area, z.size + 1)
    flat = flow_lines(tree, area, 200, z * 0.01, flat_relief_m=((10.0, 10.0),))
    assert len(flat.cell) < len(lines.cell)


def test_a_wide_river_keeps_its_width_beside_a_stream():
    distance, index = nearest_line([[[0, 20], [99, 20]], [[0, 30], [99, 30]]], [9, 0.5], (100, 60))
    assert distance[20, 50] == 0
    assert index[27, 50] == 0 and distance[27, 50] == 7
    assert index[30, 50] == 1 and distance[30, 50] == 0


def test_segments_draw_at_the_asked_width_and_place():
    img = Image.new("RGB", (200, 100), (128, 128, 128))
    out = np.asarray(draw_segments(img, [[[20, 50], [180, 50]]], [10], [[1, 0, 0]])).astype(int)
    column = out[:, 100, 0] - out[:, 100, 1]
    assert 9 <= (column > 128).sum() <= 11
    assert abs(np.average(np.arange(100), weights=np.maximum(column, 0)) - 49.5) < 0.6


def test_peak_flow_matches_the_published_equations():
    """USGS SIR 2012-5113 table 5, evaluated by hand for 10 mi2 and 20 in."""
    area, rain = 10 * KM2_PER_MI2, 20 * MM_PER_INCH
    q100 = peak_flow(area, 100, CALIFORNIA_SOUTH_COAST, rain) / M3_PER_FT3
    assert q100 == pytest.approx(3.28 * 10**0.891 * 20**1.59)
    assert peak_flow(area, 100, CALIFORNIA_DESERT) / M3_PER_FT3 == pytest.approx(1350 * 10**0.506)
    for region in (CALIFORNIA_SOUTH_COAST, CALIFORNIA_DESERT):
        q = [peak_flow(area, y, region, rain) for y in sorted(region.equations)]
        assert np.all(np.diff(q) > 0)


def test_peak_flow_refuses_missing_inputs_and_flags_extrapolation():
    with pytest.raises(ValueError, match="precip_mm"):
        peak_flow(10, 100, CALIFORNIA_SOUTH_COAST)
    with pytest.raises(ValueError, match="30-year"):
        peak_flow(10, 30, CALIFORNIA_DESERT)
    ok = within_range(np.array([1, 5000, 100]), CALIFORNIA_SOUTH_COAST, np.array([400, 400, 100]))
    assert ok.tolist() == [True, False, False]


def test_shoreline_colors_part_at_the_water_only():
    import matplotlib

    z = np.array([[-500.0, -1.0, 1.0, 1000.0, -20.0]])
    water = np.array([[1, 1, 0, 0, 0]])
    rgb = shoreline_colormap(z, water, land_cmap="magma", land_part=(0.7, 1), water_cmap="mako",
                             water_part=(0.1, 0.4)).astype(int)[0]
    want = [matplotlib.colormaps[c](t)[:3] for c, t in
            (("mako", 0.1), ("mako", 0.4), ("magma", 0.7), ("magma", 1.0), ("magma", 0.7))]
    assert np.abs(rgb - np.array(want) * 255).max() <= 2


def test_map_image_round_trip_and_grid(tmp_path):
    tf = Affine(30, 0, 480000, 0, -30, 3650000)
    ground = MapImage.from_grid(tf, (50, 100), UTM, 400)
    assert ground.size == (400, 200) and ground.px_per_unit == pytest.approx(4 / 30)
    assert np.allclose(ground.cells([0, 100], [0, 50], tf), [[0, 0], [400, 200]])
    ground.save(tmp_path / "m.json")
    assert np.allclose(MapImage.load(tmp_path / "m.json").matrix, ground.matrix)


def test_map_image_refuses_a_perspective_view():
    xy = np.array([[0, 0], [100, 0], [0, 100], [100, 100]], float) + 5e5
    with pytest.raises(RuntimeError, match="affine"):
        MapImage.from_points(xy, [[0, 100], [100, 100], [20, 0], [80, 0]], UTM, (100, 100))


def _landmark_terrain(tf):
    """A plain with one red block, on cells 50-55 across and 10-15 down."""
    from terrain_maker.terrain.core import Terrain, flip_raster

    dem = np.zeros((60, 80), np.float32)
    dem[10:16, 50:56] = 1.0
    terrain = Terrain(dem, tf, dem_crs=UTM)
    terrain.add_transform(flip_raster(axis="horizontal"))
    terrain.apply_transforms()
    terrain.set_color_mapping(
        lambda z: np.stack([255 * (z > 0.5), 0 * z, 0 * z], -1).astype(np.uint8), source_layers=["dem"])
    return terrain


def _redness(path):
    red = np.asarray(Image.open(path).convert("RGB")).astype(float)
    red = red[..., 0] - red[..., 2]
    return np.where(red > red.max() / 2, red, 0)


def _red_center(path):
    red = _redness(path)
    y, x = np.indices(red.shape) + 0.5
    return np.array([(x * red).sum(), (y * red).sum()]) / red.sum()


def test_render_map_places_a_landmark_where_it_is_drawn(tmp_path):
    from terrain_maker.terrain.map_render import render_map

    tf = Affine(100, 0, 480000, 0, -100, 3650000)
    terrain = _landmark_terrain(tf)
    path = tmp_path / "map.png"
    ground = render_map(terrain, path, 320, 240, samples=4, height_scale=0.1)
    assert np.allclose(ground.cells(53, 13, tf), _red_center(path), atol=2.5)
    assert (tmp_path / "map.map.json").exists()


def test_render_perspective_places_a_landmark_where_it_is_drawn(tmp_path):
    from terrain_maker.terrain.map_render import ViewImage, render_perspective

    tf = Affine(100, 0, 480000, 0, -100, 3650000)
    path = tmp_path / "view.png"
    view = render_perspective(_landmark_terrain(tf), path, 320, 240, samples=4, height_scale=0.1,
                       look_at=tf * (40, 30), heading=60, pitch=40, distance=9000, focal_length=40)
    corners = [tf * (c, r) for c in (50.5, 55.5) for r in (10.5, 15.5)]
    top, foot = (np.array([view.xyz(x, y, h) for x, y in corners]) for h in (1.0, 0.0))
    rows, cols = np.nonzero(_redness(path))
    assert np.allclose([cols.min(), cols.max() + 1], [top[:, 0].min(), top[:, 0].max()], atol=4)
    assert np.allclose([rows.min(), rows.max() + 1], [top[:, 1].min(), foot[:, 1].max()], atol=4)
    assert np.allclose(view.xyz(*(tf * (40, 30)), 0), (160, 120), atol=0.5)
    x, y = tf * (40, 30)
    assert np.isnan(view.xyz(x - 20000, y - 12000, 0)).all()
    again = ViewImage.load(tmp_path / "view.view.json")
    assert np.allclose(again.matrix, view.matrix)


def test_render_overhead_fits_the_frame_and_follows_the_ground(tmp_path):
    from terrain_maker.terrain.map_render import OverheadImage, render_overhead, terrain_from_grid

    tf, dem = Affine(100, 0, 480000, 0, -100, 3650000), np.zeros((60, 80), np.float32)
    dem[10:16, 50:56] = 1000.0
    terrain = terrain_from_grid(dem, tf, UTM, lambda z: np.stack([255 * (z > 500), 0 * z, 0 * z], -1).astype(np.uint8),
                                target_vertices=dem.size)
    path = tmp_path / "above.png"
    view = render_overhead(terrain, path, 320, exaggeration=1.0, samples=4)
    corners = [tf * (c, r) for c in (50.5, 55.5) for r in (10.5, 15.5)]
    top_height = 1000 * terrain.elevation_scale
    drawn = np.array([view.xyz(x, y, h) for x, y in corners for h in (0, top_height)])     # its walls show too
    rows, cols = np.nonzero(_redness(path))
    assert np.allclose([cols.min(), cols.max() + 1], [drawn[:, 0].min(), drawn[:, 0].max()], atol=4)
    assert np.allclose([rows.min(), rows.max() + 1], [drawn[:, 1].min(), drawn[:, 1].max()], atol=4)
    x, y = tf * (53, 13)
    assert view.xy(x, y + 1000)[1] < view.xy(x, y)[1] < view.xy(x, y - 1000)[1]      # north is up
    assert view.xy(x - 1000, y)[0] < view.xy(x, y)[0] < view.xy(x + 1000, y)[0]
    assert np.allclose(view.xy(x, y), view.xyz(x, y, top_height), atol=0.1)
    middle, foot, top = view.xyz(*(tf * (40, 30)), 0), view.xyz(x, y, 0), view.xy(x, y)
    assert np.hypot(*(top - middle)) > np.hypot(*(foot - middle))      # high ground leans away from the middle
    again = OverheadImage.load(tmp_path / "above.overhead.npz")
    assert np.allclose(again.xy(x, y), view.xy(x, y))


@pytest.mark.parametrize("tilt", [30.0, -30.0])
def test_a_tilted_overhead_view_shows_the_wall_on_its_side_with_north_up(tmp_path, tilt):
    from terrain_maker.terrain.map_render import render_overhead, solid_block, terrain_from_grid

    dem, tf, layers = solid_block(np.full((60, 40), 900.0), Affine(100, 0, 5e5, 0, -100, 3.6e6), {}, depth=2000.0)

    def painted(z, wall):
        return np.where(np.nan_to_num(wall)[..., None] > .5, [255, 0, 0], [0, 0, 255]).astype(np.uint8)

    terrain = terrain_from_grid(dem, tf, "EPSG:32611", painted, layers, target_vertices=2 * dem.size)
    path = tmp_path / "tilted.png"
    view = render_overhead(terrain, path, 200, exaggeration=1.0, samples=4, tilt=tilt)

    x, y = tf * (dem.shape[1] / 2, dem.shape[0] / 2)
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(int)
    center, north, east = view.xy(x, y), view.xy(x, y + 1000), view.xy(x + 1000, y)
    assert north[1] < center[1] - 5 and abs(north[0] - center[0]) < 1
    assert east[0] > center[0] + 5 and abs(east[1] - center[1]) < 1
    red = rgb[..., 0] > rgb[..., 2] + 30
    wall = np.nonzero(red[round(center[1])])[0]
    near_side = (wall - center[0]) * tilt > 0
    assert near_side.sum() > 30
    assert (~near_side).sum() <= 5      # only the rounded rim


def test_a_solid_block_stands_on_a_level_base_and_leaves_the_ground_alone():
    from terrain_maker.terrain.map_render import solid_block

    ground = np.add.outer(np.arange(40.0), np.arange(30.0)) + 100
    ground[:10, :10] = np.nan
    tf = Affine(10, 0, 0, 0, -10, 0)
    dem, moved, layers = solid_block(ground, tf, {"river": ground}, depth=50.0)

    col, row = (round(v) for v in ~moved * (tf * (20, 25)))
    inner = np.s_[row - 8:row + 8, col - 5:col + 5]
    np.testing.assert_allclose(dem[inner], ground[17:33, 15:25])
    np.testing.assert_allclose(layers["river"][inner], ground[17:33, 15:25])
    assert layers["wall"][inner].max() == 0
    assert np.nanmin(dem) == pytest.approx(np.nanmin(ground) - 50)
    foot = np.isfinite(dem) & (np.pad(np.isnan(dem), 1, constant_values=True)[2:, 1:-1])
    np.testing.assert_allclose(dem[foot], np.nanmin(dem))


def test_clear_parts_of_a_terrain_glow_in_the_dark(tmp_path):
    from PIL import Image

    from terrain_maker.terrain.map_render import render_overhead, terrain_from_grid

    tf, dem = Affine(100, 0, 480000, 0, -100, 3650000), np.zeros((40, 40), np.float32)
    line = np.zeros_like(dem)
    dem[:3], line[:, 18:22] = 10, 1

    def colors(z, line):
        return np.stack([255 + 0 * z, 255 + 0 * z, 255 + 0 * z, 255 * (1 - line)], -1).astype(np.uint8)

    def shades(glow):
        terrain = terrain_from_grid(dem, tf, UTM, colors, {"line": line}, target_vertices=dem.size)
        render_overhead(terrain, tmp_path / "dark.png", 160, exaggeration=1.0, samples=4, sun_intensity=0.0,
                        sky_strength=0.01, glow=glow)
        gray = np.asarray(Image.open(tmp_path / "dark.png").convert("L")).astype(float)
        return gray[60:100, 78:82].mean(), gray[60:100, 20:50].mean()

    on_line, beside = shades(0.0)
    assert abs(on_line - beside) < 3
    on_line, beside = shades(0.5)
    assert on_line > beside + 80


def test_the_camera_can_look_up_at_a_height(tmp_path):
    from terrain_maker.terrain.map_render import render_perspective, terrain_from_grid

    tf, dem = Affine(10, 0, 480000, 0, -10, 3650000), np.zeros((80, 80), np.float32)
    dem[20:24] = 200
    terrain = terrain_from_grid(dem, tf, UTM, lambda z: np.full((*z.shape, 3), 200, np.uint8), target_vertices=dem.size)
    view = render_perspective(terrain, tmp_path / "up.png", 320, 240, look_at=(480400, 3649780, 400), heading=0,
                              pitch=-10, distance=900, exaggeration=2.0, samples=1)
    np.testing.assert_allclose(view.xyz(480400, 3649780, 200 * terrain.elevation_scale), (160, 120), atol=.5)


def test_only_the_ridge_before_a_hidden_line_is_see_through(tmp_path):
    from terrain_maker.terrain.map_render import in_front_of, render_perspective, terrain_from_grid

    tf, dem = Affine(10, 0, 480000, 0, -10, 3650000), np.zeros((80, 80), np.float32)
    dem += np.clip(140 - 12 * np.abs(np.arange(80) - 48), 0, None)[:, None]      # a ridge before the line
    x = np.arange(480300, 480500, 5.0)
    line = np.column_stack([x, np.full(len(x), 3649800.0), np.zeros(len(x))])
    eye = (480400, 3648600, 300)
    clear = in_front_of(line, eye, dem, tf, width=.03, margin=5)
    assert clear[36:60, 30:50].max() > .8
    assert clear[:35].max() == 0 and clear[:, :10].max() == 0
    assert in_front_of(line, eye, 0 * dem, tf, width=.03, margin=5).max() == 0

    def red_behind(see_through):
        def colors(z, there, clear):
            rgb = np.where(there[..., None] > .5, (255, 0, 0), (90, 90, 90))
            return np.dstack([rgb, 255 * (1 - np.clip(3 * clear, 0, 1))]).astype(np.uint8)

        there = np.zeros_like(dem)
        there[16:24, 30:50] = 1
        terrain = terrain_from_grid(dem, tf, UTM, colors, {"there": there, "clear": clear.astype("f4")},
                                    target_vertices=dem.size)
        away = np.hypot(1200, 300)
        render_perspective(terrain, tmp_path / "ridge.png", 160, 120, look_at=(480400, 3649800), heading=0,
                           pitch=np.degrees(np.arctan2(300, 1200)), distance=away, exaggeration=1.0, samples=4,
                           see_through=see_through)
        pixels = np.asarray(Image.open(tmp_path / "ridge.png").convert("RGB")).astype(int)
        return ((pixels[..., 0] - pixels[..., 1]) > 60).sum()

    assert red_behind(False) == 0
    assert red_behind(True) > 50


def test_cut_out_can_keep_islands():
    from terrain_maker.terrain.map_render import cut_out

    pixels = np.zeros((60, 80, 3), np.uint8)
    pixels[10:50, 5:45] = pixels[20:35, 60:75] = 200
    alone, _ = cut_out(Image.fromarray(pixels))
    both, _ = cut_out(Image.fromarray(pixels), islands=True)
    assert alone.width < 45 < both.width


def test_cut_out_can_see_through_holes():
    from terrain_maker.terrain.map_render import cut_out

    pixels = np.zeros((60, 80, 3), np.uint8)
    pixels[5:55, 5:75] = 200
    pixels[25:35, 35:45] = 0
    middle = [np.asarray(cut_out(Image.fromarray(pixels), holes=holes)[0])[25, 35, 3] for holes in (False, True)]
    assert middle == [255, 0]


@pytest.mark.parametrize("dim", [20, 40, 64])
def test_cut_out_leaves_no_nicks_where_the_edge_is_about_as_bright_as_a_cutoff(dim):
    from terrain_maker.terrain.map_render import cut_out

    pixels = np.zeros((60, 400, 3), np.uint8)
    pixels[10:50, 10:390] = 72
    pixels[50, 10:390] = dim + np.random.default_rng(0).integers(-1, 2, (380, 1))      # the render's soft edge
    alpha = np.asarray(cut_out(Image.fromarray(pixels))[0])[..., 3] / 255
    assert np.ptp(alpha[-15:, 30:-30].sum(axis=0)) < 0.35


class TestViewVisibility:
    """A camera south of a wall, looking north over flat ground."""

    @pytest.fixture
    def view(self):
        from terrain_maker.terrain.map_render import ViewImage
        eye, ahead, up = np.array([50.0, -100.0, 40.0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
        rows = np.stack([[1.0, 0, 0], -up, ahead])
        return ViewImage(np.column_stack([rows, -rows @ eye]), "EPSG:32611", (100, 100))

    def test_a_wall_hides_what_is_behind_it(self, view):
        from rasterio.transform import from_origin
        ground = np.zeros((100, 100))
        ground[50:52] = 30.0                      # y from 48 to 50
        seen = view.visible([50, 50, 50], [20, 60, 60], [0, 0, 35], ground, from_origin(0, 100, 1, 1))
        assert seen.tolist() == [True, False, True]


class TestCutOut:
    @staticmethod
    def picture():
        """A bright block on black, with black ground inside it and a stray speck outside."""
        rgb = np.zeros((60, 80, 3), np.uint8)
        rgb[10:50, 20:70] = (180, 120, 60)
        rgb[25:35, 40:50] = 0
        rgb[3:5, 3:5] = 200
        return rgb

    def test_keeps_dark_ground_and_drops_the_background(self):
        from PIL import Image

        from terrain_maker.terrain.map_render import cut_out

        image, (left, top) = cut_out(Image.fromarray(self.picture()))
        rgba = np.asarray(image)
        assert (left, top) == pytest.approx((20, 10), abs=1)
        assert rgba.shape[:2] == pytest.approx((40, 50), abs=2)
        assert (rgba[30 - top, 45 - left] == (0, 0, 0, 255)).all()

    def test_on_white_paper_no_dark_edge_is_left(self):
        from PIL import Image

        from terrain_maker.terrain.map_render import cut_out

        rgb = self.picture()
        rgb[9, 20:70] = rgb[50, 20:70] = (40, 27, 13)    # the render's soft edge
        image, at = cut_out(Image.fromarray(rgb))
        paper = Image.new("RGB", (80, 60), "white")
        paper.paste(image, at, image)
        column = np.asarray(paper)[:, 30, 0]
        assert column.min() >= 178 and column[0] == 255

    def test_black_ink_stays_solid_up_to_the_edge(self):
        from terrain_maker.terrain.map_render import cut_out

        rgb = self.picture()
        rows, cols = np.nonzero(rgb.max(axis=2) > 60)
        row, right = (rows.min() + rows.max()) // 2, cols.max()
        rgb[row - 1:row + 2, right - 20:right + 1] = 6      # nearly black, but not the background's 0
        image, (left, top) = cut_out(Image.fromarray(rgb))
        alpha = np.asarray(image)[..., 3]
        assert (alpha[row - top, right - left - 20:right - left - 8] == 255).all()

    def test_empty_picture_raises(self):
        from PIL import Image

        from terrain_maker.terrain.map_render import cut_out

        with pytest.raises(ValueError, match="background"):
            cut_out(Image.new("RGB", (20, 20)))


class TestTerrainFromGrid:
    CRS, CELL = "EPSG:32611", 40.0

    def terrain(self):
        from rasterio import Affine

        from terrain_maker.terrain.map_render import terrain_from_grid

        dem = np.linspace(0, 900, 30 * 40, dtype=np.float32).reshape(30, 40)
        seen = {}

        def colors(z, cover):
            seen["z"], seen["cover"] = z, cover
            return np.zeros((*z.shape, 3), np.uint8)

        tf = Affine(self.CELL, 0, 500_000, 0, -self.CELL, 3_600_000)
        terrain = terrain_from_grid(dem, tf, self.CRS, colors, {"cover": dem / 900}, target_vertices=2 * dem.size)
        return terrain, dem, seen

    def test_colors_get_heights_in_metres_beside_their_layers(self):
        terrain, dem, seen = self.terrain()
        terrain.compute_colors()
        assert np.allclose(np.sort(seen["z"].ravel()), dem.ravel(), atol=0.01)
        assert np.allclose(seen["cover"], seen["z"] / 900, atol=1e-3)

    def test_exaggeration_does_not_depend_on_the_cell(self):
        from terrain_maker.terrain.map_render import _height_scale

        terrain, dem, _ = self.terrain()
        scale_factor = 100.0
        height = 900 * terrain.elevation_scale * _height_scale(terrain, 3.0, scale_factor)
        assert height == pytest.approx(3 * 900 / (self.CELL * scale_factor))
        del terrain.elevation_scale
        with pytest.raises(ValueError, match="terrain_from_grid"):
            _height_scale(terrain, 3.0, scale_factor)


def test_paint_lays_thin_color_over_what_is_there():
    from terrain_maker.terrain.color_mapping import paint

    ground = np.full((1, 4, 3), 0.5)
    out = paint(ground, np.array([[0.0, 1.0, 0.5, 7.0]]), (1.0, 0.0, 0.5), opacity=0.8)
    assert np.allclose(out[0, 0], 0.5)
    assert np.allclose(out[0, 1], (0.9, 0.1, 0.5))
    assert np.allclose(out[0, 2], (0.7, 0.3, 0.5))
    assert np.allclose(out[0, 3], out[0, 1])
    assert np.allclose(ground, 0.5)

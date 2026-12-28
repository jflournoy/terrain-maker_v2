"""The posters in examples/posters share modules, so a change to one can break another unseen."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).parents[1] / "examples" / "posters"
SCRIPTS = sorted(path.stem for path in FOLDER.glob("*.py"))


@pytest.fixture(autouse=True)
def beside_the_posters(monkeypatch):
    monkeypatch.syspath_prepend(str(FOLDER))


@pytest.mark.parametrize("name", SCRIPTS)
def test_help_or_import_works(name):
    for needed in ("bpy", "pyarrow", "networkx", "seaborn", "pyogrio"):
        pytest.importorskip(needed)
    result = subprocess.run([sys.executable, str(FOLDER / f"{name}.py"), "--help"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_picture_pixels_keep_their_place_on_the_page():
    from PIL import Image
    from poster_style import Page

    render = Image.new("RGB", (400, 300), (0, 90, 0))
    render.putpixel((250, 200), (255, 0, 0))
    page = Page((20, 16), render.crop((100, 50, 400, 300)), "Title", (32.7, -117.2), 1904, corner=(100, 50))
    x, y = page.origin + (250, 200)
    assert page.image.getpixel((int(x), int(y))) == (255, 0, 0)


def test_rock_stands_where_its_age_is_on_the_line_of_time():
    from poster_style import BACK, ROCK_RGB, TODAY, Sheet, since
    from terrain_maker.terrain.rock_ages import Rock

    def height(sheet, millions, kind="volcanic"):
        """How tall the rock of a kind is at an age, in pixels."""
        x = sheet.margin + (1 - since(TODAY - 1e6 * millions)) * (sheet.image.width - 2 * sheet.margin - 1)
        column = np.asarray(sheet.image)[:sheet.line, int(x)]
        return (column == ROCK_RGB[kind]).all(axis=1).sum()

    assert BACK == 500e6
    of_two_ages = Sheet((20, 16), 60, "Title", (0, 0), None, rocks=[Rock(38, 42, 1, "volcanic"),
                                                                                 Rock(1000, 1600, 1, "plutonic")])
    assert height(of_two_ages, 40) > 20 and height(of_two_ages, 499, "plutonic") > 20
    assert height(of_two_ages, 499) == height(of_two_ages, 40, "plutonic") == 0
    assert of_two_ages.kinds == ["plutonic", "volcanic"]
    assert height(of_two_ages, 5) == height(of_two_ages, 200) == 0
    assert height(Sheet((20, 16), 60, "Title", (0, 0), None), 40) == 0


def test_a_point_of_light_glows_and_the_ground_around_it_does_not():
    import city_1904
    from region import Grid, utm
    from rasterio import Affine

    x, y = utm(32.7, -117.1)
    grid = Grid(Affine(10, 0, x - 1005, 0, -10, y + 1005), (201, 201))
    light = city_1904.shine(grid, [(32.7, -117.1, 1)])
    assert light[100, 100] == 1 and 0.1 < light[100, 110] < 0.5 and light[0, 0] < 0.001
    flat = np.zeros_like(light)
    rgba = city_1904.colors(flat, *[flat + .5] * 3, flat, flat, flat, flat, light)
    assert rgba[100, 100, 3] == 0 and rgba[0, 0, 3] >= 254
    assert rgba[100, 100, :3].min() > 230 and rgba[0, 0, :3].max() < 130


def test_bright_water_shines_on_what_is_beside_it():
    import river_whiplash

    rgb = np.full((81, 81, 3), .2, np.float32)
    rgb[:, 40] = .05, .5, .95
    lit, shine = river_whiplash.shining(rgb, 15.0)
    assert lit[40, 43, 2] > lit[40, 43, 0] + .02 and shine[40, 40] > shine[40, 46] > shine[40, 80]
    gray = np.full((9, 9, 3), .6, np.float32)
    assert (river_whiplash.shining(gray, 15.0)[1] == 0).all()


def test_long_sea_level_joins_its_records_in_order(monkeypatch):
    import climate

    tables = {"sea_430_ka.txt": np.array([[10, 9], [30, -105], [60, -80], [100, 9]]),
              "sea_5300_ka.txt": np.array([[-3300, 10], [-69, -69], [-20, 9]])}
    monkeypatch.setattr(climate, "_table", lambda name, columns: tables[name].astype(float))
    ka, level = climate.long_sea_level()
    assert (np.diff(ka) > 0).all()
    assert list(level[ka > 21]) == [-105, -80, -69, 10]
    assert level[ka == 0] == 0 and level.min() == climate.ICE_AGE_SEA_M


def test_legs_of_a_trip_become_points_east_and_north():
    from trips import leg_lines

    line, = leg_lines([{"line": [[46.0, -87.0], [46.001, -87.0]]}], "EPSG:32616")
    assert line[0] == pytest.approx([500_000, 5_094_000], abs=1500)
    assert line[1] - line[0] == pytest.approx([0, 111.1], abs=0.5)


def test_every_look_colors_land_marsh_and_water_apart():
    from lake_country import LOOKS, colors

    z, none, all_of_it = np.array([[0.0, 50.0, 100.0]]), np.zeros((1, 3)), np.ones((1, 3))
    for look in LOOKS.values():
        dry, marsh = colors(look, z, none, none, none), colors(look, z, none, none, none, 0.5 * all_of_it)
        lake = colors(look, z, all_of_it, none, none)
        assert (lake == lake[0, 0]).all()
        assert np.abs(dry.astype(int) - marsh).max() > 20 and np.abs(dry.astype(int) - lake).max() > 40


@pytest.fixture
def pond():
    """A round lake a kilometre wide, whose old survey put it 100 m too far east."""
    from michigan_lakes import Survey
    from shapely import Point

    old = Point(5100, 5000)
    survey = Survey("Pond", [old.buffer(1000).boundary], [(10, old.buffer(500).boundary)], [(25, old)])
    return Point(5000, 5000).buffer(1000), survey


def test_a_lake_bed_keeps_to_what_was_measured(pond):
    from michigan_lakes import FOOT, bend, lake_bed
    from rasterio import Affine
    from region import Grid

    lake, survey = pond
    grid = Grid(Affine(20, 0, 3500, 0, -20, 6500), (150, 150))
    depth = lake_bed(lake, bend(survey, lake), grid) / FOOT
    assert depth[75, 75] == pytest.approx(25, abs=2) == depth.max()
    assert depth[75, 50] == pytest.approx(10, abs=1.5) and depth[75, 100] == pytest.approx(10, abs=1.5)
    assert not depth[75, :24].any() and (np.diff(depth[75, 28:72]) > 0).all()
    assert not lake_bed(lake, survey, Grid(Affine(20, 0, 90_000, 0, -20, 6500), (50, 50))).any()


def test_an_old_survey_is_bent_to_todays_shore(pond):
    from michigan_lakes import bend

    lake, survey = pond
    moved = bend(survey, lake)
    assert moved.deepest[0][1].x == pytest.approx(5000, abs=40)
    assert moved.contours[0][1].centroid.x == pytest.approx(5000, abs=40)


def test_only_a_surveyed_lake_is_colored_by_depth():
    from lake_country import LOOKS, colors

    z, none = np.linspace(0, 100, 21).reshape(1, -1), np.zeros((1, 21))
    lakes, depth = none.copy(), none.copy()
    lakes[0, 2:6] = lakes[0, 10:14] = 1
    depth[0, 3], depth[0, 4] = 2, 14
    flat, beds = (colors(LOOKS["dusk"], z - d, lakes, none, none, depth=d).astype(int) for d in (none, depth))
    assert (flat[0, 6:] == beds[0, 6:]).all() and (flat[0, :2] == beds[0, :2]).all()
    assert beds[0, 4].sum() < beds[0, 3].sum() < beds[0, 2].sum()


def test_the_line_of_time_is_at_one_height_on_every_size_of_print():
    from poster_style import Sheet

    small, large = (Sheet(inches, ppi, "Title", (0, 0), None) for inches, ppi in (((20, 16), 60), ((24, 36), 90)))
    heights = [(sheet.image.height - sheet.line) / sheet.ppi for sheet in (small, large)]
    np.testing.assert_allclose(heights, Sheet.LINE, atol=0.02)


def test_years_and_places_in_words():
    from poster_style import BACK, ICE_AGE, TODAY, degrees, since

    assert since(TODAY) == since(TODAY + 1) == 0 and since(TODAY - BACK) == 1
    assert 0 < since(1904) < since(1769) < since(TODAY - ICE_AGE) < 1
    # From logarithm to even, the start of the ice ages goes from .69 to .005 of the way back
    assert since(TODAY - 2_600_000) == pytest.approx(.327, abs=.001)
    assert degrees(32.716, -117.161) == "32\N{DEGREE SIGN}43\N{PRIME} N   117\N{DEGREE SIGN}10\N{PRIME} W"
    assert degrees(-0.5, 59.9999).startswith("0\N{DEGREE SIGN}30\N{PRIME} S   60\N{DEGREE SIGN}00")


def test_grid_finds_the_place_it_was_asked_for():
    pytest.importorskip("pyarrow")
    from rasterio import Affine
    from region import Grid, lonlat

    grid = Grid(Affine(30, 0, 480000, 0, -30, 3630000), (100, 200))
    x, y = grid.tf * (42.5, 17.5)
    lon, lat = lonlat(x, y)
    np.testing.assert_allclose(grid.at(lat, lon), (17.5, 42.5), atol=1e-3)
    row, col, inside = grid.locate(np.array([x, x - 9e5]), np.array([y, y]))
    assert (row[0], col[0]) == (17, 42)
    assert inside.tolist() == [True, False]


@pytest.fixture
def road_lines():
    pytest.importorskip("networkx")
    pytest.importorskip("pyarrow")
    import road_lines

    return road_lines


def test_gaps_are_closed_onward_and_not_across_to_the_twin(road_lines):
    halves = [np.array([[x, y], [x + 50.0, y], [x + 100.0, y]]) for x in (0.0, 120.0) for y in (0.0, 5.0)]
    links = road_lines.close_gaps(halves, 40)[4:]
    assert links and all(abs(b[0] - a[0]) == 20 for a, b in links)


def test_an_old_road_lies_on_todays_only_where_they_share_the_ground(road_lines):
    today = [np.array([[0.0, 0.0], [2000.0, 0.0]])]
    old = np.array([[0.0, 8.0], [1000.0, 8.0], [2000.0, 600.0]])
    settled = road_lines.settle(old, today, 10.0)
    np.testing.assert_allclose(settled[settled[:, 0] < 900, 1], 0, atol=0.1)
    (branch,) = road_lines.branches([settled], today, 10.0)
    assert 900 < branch[:, 0].min() < 1050 and abs(branch[:, 1].min()) < 1.5
    assert road_lines.branches([np.array([[0.0, 8.0], [2000.0, 8.0]])], today, 10.0) == []
    far = settled[settled[:, 0] > 1200]
    import shapely
    moved = shapely.distance(shapely.points(settled), shapely.LineString(old)).max()
    assert moved < road_lines.SAME_WIDTHS * 10
    np.testing.assert_allclose(far[:, 1], 8 + (far[:, 0] - 1000) * 0.592, atol=1.0)


def test_an_old_road_stops_where_it_meets_todays(road_lines):
    import shapely

    frame, today = shapely.box(-1000, -1000, 1000, 1000), [np.array([[-1000.0, 0.0], [1000.0, 0.0]])]
    line = road_lines.stop_at(np.array([[0.0, 500.0], [0.0, 100.0], [0.0, -20.0]]), today, 10.0, frame)
    np.testing.assert_allclose(line[[0, -1]], [[0, 500], [0, 4.5]])


def test_the_old_sea_reaches_over_its_seabed():
    from warm_coast import TILT, sea_then

    surface = np.full((60, 60), 200.0)
    surface[:, 30:] = 150.0
    seabed = np.zeros(surface.shape, bool)
    seabed[30, 40] = True
    level = sea_then(surface, seabed, 100.0, 100.0)
    assert level[30, 40] == pytest.approx(150, abs=8) and level.max() <= 150
    assert level[30, 0] == 100 and level[30, 50] == pytest.approx(level[30, 40] - 1000 * TILT, abs=8)
    with pytest.raises(RuntimeError, match="no seabed"):
        sea_then(surface, seabed & False, 100.0, 100.0)


def test_shades_lie_evenly_along_their_scale():
    for needed in ("bpy", "geopandas"):
        pytest.importorskip(needed)
    from matplotlib import colormaps

    from ecoregions import shades

    colors = shades({"coast": [7, 3, 5], "lake": [1]}, {"coast": ("magma", .2, .4), "lake": ("cividis", .5, .5)})
    assert set(colors) == {7, 3, 5, 1}
    assert colors[3] == pytest.approx(colormaps["magma"](.3)[:3])


def test_every_kept_kind_of_place_has_a_family_and_a_shade():
    for needed in ("bpy", "geopandas"):
        pytest.importorskip(needed)
    from ecoregions import facts, kept_groups

    groups, _ = kept_groups()
    known = facts("california")
    for families in (known["families"], known["shades"]):
        assert sorted(sum(families.values(), [])) == sorted(set(groups[groups >= 0]))
    assert len(known["profiles"]) == groups.max() + 1


def test_the_best_columns_are_the_ones_that_make_the_groups():
    pytest.importorskip("geopandas")
    from kinds_of_place import tell_apart

    chance = np.random.default_rng(0)
    groups = np.repeat([0, 1, 2], 200)
    table = chance.normal(size=(600, 5))
    table[:, 1] += 9 * (groups == 1)
    table[:, 3] += 4 * (groups == 2)
    picked, share = tell_apart(table, groups, 2)
    assert picked[int(share.argmax())] == 1
    assert set(picked) == {1, 3}
    assert share.sum() == pytest.approx(1)


def test_lakes_lie_flat_at_their_shore():
    from region import flat

    lakes = np.zeros((9, 9), bool)
    lakes[2:7, 2:7] = True
    heights = np.where(lakes, 50.0, 100.0)
    heights[3:6, 3:6] = 10.0
    level = flat(heights, lakes)
    assert set(level[lakes]) == {50.0}
    assert set(level[~lakes]) == {100.0}


def test_little_snow_sinks_the_sledding_score_and_the_worst_land_is_darkest():
    pytest.importorskip("bpy")
    pytest.importorskip("geopandas")
    from snow_days import GREAT, scale, snow_score

    scores = snow_score(np.array([0, 10, 30, 60, 120]))
    assert scores[0] == scores[1] == 0
    assert (np.diff(scores[1:]) > 0).all()
    brightness = scale(GREAT * np.linspace(0, 1, 20)).sum(axis=1)
    assert (np.diff(brightness) > 0).all()


def test_land_carries_its_layer_over_the_water():
    pytest.importorskip("bpy")
    pytest.importorskip("geopandas")
    from snow_days import everywhere

    layer = np.array([[1.0, 5.0, np.nan, 2.0]])
    dry = np.array([[True, False, False, True]])
    assert everywhere(layer, dry).tolist() == [[1.0, 1.0, 2.0, 2.0]]


def test_the_sheets_of_clusters_match_the_groups():
    pytest.importorskip("geopandas")
    from ecoregions import kept_groups, likeness

    count = (kept_groups()[0] >= 0).sum()
    state, everything = likeness("california")
    county, squares = likeness("san_diego")
    assert len(state) == len(everything) == count
    assert len(county) == len(squares) == len(np.unique(squares))
    assert squares.max() < count


def test_ski_dots_glow_and_land_does_not():
    import snow_days

    gold = np.array([snow_days.GOLD] * 2, dtype=float)
    land, dot = snow_days.colors(np.zeros(2), *gold.T, np.array([0.0, 1.0])).astype(float) / 255
    assert land[3] == 1 and dot[3] == 0
    lit = np.array(snow_days.LIGHT)
    np.testing.assert_allclose(land[:3] ** 2.2 * lit, gold[0] ** 2.2, atol=0.02)
    np.testing.assert_allclose(dot[:3] ** 2.2 * (lit + snow_days.GLOW), gold[0] ** 2.2, atol=0.02)


def test_ski_dots_stand_level_and_none_is_cut_by_the_edge_of_the_map():
    import snow_days
    from pyproj import Transformer
    from rasterio import Affine
    from region import Grid

    x, y = Transformer.from_crs(4326, snow_days.CRS, always_xy=True).transform(*snow_days.DETROIT[::-1])
    rough = np.random.default_rng(1).random((500, 700)).astype(np.float32)
    for from_edge in (100, 3):                                                   # cells between Detroit and the edge
        grid = Grid(Affine(250, 0, x - 250 * (700 - from_edge), 0, -250, y + 100_000), rough.shape)
        level = snow_days.level_dots(rough, grid)
        row, col = (int(v) for v in (~grid.tf * (x, y))[::-1])
        pad = np.s_[row - 2:row + 3, col - 2:col + 3]
        if from_edge == 3:
            assert (level[pad] == rough[pad]).all()
        else:
            assert np.ptp(level[pad]) == 0
        assert (level >= rough).all() and 0 < (level != rough).mean() < 0.1


def test_close_up_roads_are_part_of_the_ground_and_an_old_one_grows_out_from_under_todays():
    from types import SimpleNamespace

    import close_ups
    from rasterio import Affine
    from region import Grid

    grid = Grid(Affine(10, 0, 0, 0, -10, 2000), (200, 400))
    block = SimpleNamespace(grid=grid, shape=grid.shape, cell=10, road_m=100)
    today, old = np.array([[100.0, 1000], [3900, 1000]]), np.array([[1000.0, 1000], [2500, 300]])
    cover = close_ups.road_cover(block, [today], [old])
    wide = (cover["old"] > 0.5).sum(axis=0)
    assert 0 < wide[110] < wide[200]
    flat = np.zeros(grid.shape, np.float32)
    rgba = close_ups.colors(flat + 100, flat, flat, flat, **cover).astype(int)
    on_new, on_old, ground = rgba[100, 50], rgba[135, 175], rgba[20, 20]
    assert on_new[:3].min() > 200 and on_new[3] == 0
    assert on_old[:3].max() < ground[:3].max() and on_old[3] == ground[3] == 255
    without = close_ups.road_cover(block, [today], [])
    assert not without["old"].any() and not without["edge"].any()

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
    page = Page((20, 16), render.crop((100, 50, 400, 300)), "Title", corner=(100, 50))
    x, y = page.origin + (250, 200)
    assert page.image.getpixel((int(x), int(y))) == (255, 0, 0)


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

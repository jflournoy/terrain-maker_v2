"""Counting days with snow in the National Water Model's archive, without a network."""

import json

import numpy as np
import pytest
from pyproj import CRS, Transformer

from terrain_maker.snow import water_model

numcodecs = pytest.importorskip("numcodecs")
WKT = CRS("+proj=lcc +lat_0=40 +lon_0=-97 +lat_1=30 +lat_2=60 +R=6370000 +units=m").to_wkt()
STEPS, SIDE, CELL, GONE = 224, 350, 1000.0, -99990000


@pytest.fixture
def archive(monkeypatch):
    """Nine chunks: snow lies 10 cm deep in the northern half, but only from December 1, 1979."""
    codec = numcodecs.get_codec({"id": "zstd", "level": 1})
    first = 10                                     # the chunk that holds the end of November 1979
    parts = 9
    layout = {"compressor": codec.get_config(), "chunks": [STEPS, SIDE, SIDE], "dtype": "<i4", "fill_value": GONE,
              "shape": [(first + parts) * STEPS, 3 * SIDE, 3 * SIDE]}
    axis = -525500.0 + CELL * np.arange(3 * SIDE)
    line = {"compressor": codec.get_config(), "chunks": [3 * SIDE], "dtype": "<f8", "fill_value": 0,
            "shape": [3 * SIDE]}
    about = {"metadata": {"SNOWH/.zarray": layout, "SNOWH/.zattrs": {"scale_factor": 1e-4}, "x/.zarray": line,
                          "y/.zarray": line, "crs/.zattrs": {"esri_pe_string": WKT}}}

    def get(name):
        if name == ".zmetadata":
            return json.dumps(about).encode()
        if name in ("x/0", "y/0"):
            return codec.encode(axis.tobytes())
        number, row, _ = (int(v) for v in name.split("/")[1].split("."))
        hours = 3 * (number * STEPS + np.arange(STEPS))
        december = 303 * 24 - 3                    # hours from the archive's start to midnight on December 1
        depth = np.where((hours >= december)[:, None, None], 1000, 0) * np.ones((1, SIDE, SIDE), int)
        rows = row * SIDE + np.arange(SIDE)
        depth[:, axis[rows] < 0] = 0               # rows run from south to north
        depth[:, :, 0] = GONE
        return codec.encode(depth.astype("<i4").tobytes())

    monkeypatch.setattr(water_model, "_get", get)


def test_days_are_counted_by_winter_and_place(archive, tmp_path):
    box = (39, -98, 41, -96)
    snow = water_model.snow_days(box, range(1980, 1981), .05, tmp_path / "snow.npz")
    to_model = Transformer.from_crs(4326, snow.crs, always_xy=True)
    cells = [~snow.transform * to_model.transform(-97, lat) for lat in (39.5, 40.5)]
    south, north = (snow.days[0, :, int(row), int(col)] for col, row in cells)
    assert not south.any()
    assert north.tolist() == [0, 31, 31, 29, 31, 30]      # November to April in a leap year
    assert snow.share.shape == (1, 182)
    assert not snow.share[0, :30].any()
    assert snow.share[0, 30:] == pytest.approx(.5, abs=.05)
    assert not water_model.snow_days(box, range(1980, 1981), .2, tmp_path / "deep.npz").days.any()


def test_winters_outside_the_record_raise(tmp_path):
    with pytest.raises(ValueError, match="1980 to 2022"):
        water_model.snow_days((39, -98, 41, -96), range(1980, 2024), .05, tmp_path / "x.npz")

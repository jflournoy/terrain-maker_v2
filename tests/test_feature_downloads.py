"""Paged ArcGIS queries, Overture downloads and rainfall across the border, without a network."""

import numpy as np
import pytest
from rasterio import Affine

from terrain_maker.terrain import precipitation_downloader as rainfall
from terrain_maker.terrain import water_bodies

BBOX = (32.5, -117.3, 33.0, -116.8)


class Reply:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def serve(monkeypatch, ids, lose=0, fail_first=0):
    calls = []

    def post(url, data, timeout):
        calls.append((url, data))
        if len(calls) <= fail_first:
            return Reply({"error": {"code": 500}})
        if data.get("returnIdsOnly"):
            return Reply({"objectIds": ids})
        some = [int(v) for v in data["objectIds"].split(",")]
        return Reply({"features": [{"id": v} for v in some[: len(some) - lose]]})

    monkeypatch.setattr("requests.post", post)
    monkeypatch.setattr("time.sleep", lambda s: None)
    return calls


def test_every_page_is_fetched_in_order(monkeypatch):
    calls = serve(monkeypatch, list(range(4500, 0, -1)), fail_first=2)
    got = water_bodies.query_arcgis_layer("https://x/6", BBOX)
    assert [f["id"] for f in got["features"]] == list(range(1, 4501))
    assert calls[0][1]["geometry"] == "-117.3,32.5,-116.8,33.0"


def test_missing_features_and_dead_servers_raise(monkeypatch):
    serve(monkeypatch, [1, 2, 3], lose=1)
    with pytest.raises(RuntimeError, match="listed 3 features but returned 2"):
        water_bodies.query_arcgis_layer("https://x/6", BBOX)
    serve(monkeypatch, [1], fail_first=99)
    with pytest.raises(RuntimeError, match="failed 5 times"):
        water_bodies.query_arcgis_layer("https://x/6", BBOX)


def test_nhd_and_flood_zones_ask_the_right_layers(monkeypatch):
    calls = serve(monkeypatch, [1])
    lakes, streams = water_bodies.download_nhd_water_bodies(BBOX, "unused")
    assert len(lakes["features"]) == len(streams["features"]) == 1
    water_bodies.download_flood_zones(BBOX)
    layers = {url.split("/MapServer/")[1].split("/")[0] for url, _ in calls}
    assert layers == {"6", "12", "28"}
    assert calls[-2][1]["where"] == "SFHA_TF='T'"


def test_overture_reads_its_cache(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from terrain_maker.terrain.overture import download_overture

    path = tmp_path / "roads.parquet"
    pq.write_table(pa.table({"class": ["motorway"]}), path)
    table = download_overture(BBOX, "transportation", "segment", ["class"], "2026-12-16.0", path)
    assert table["class"].to_pylist() == ["motorway"]


def test_rain_uses_prism_then_worldclim_then_the_nearest_value(tmp_path, monkeypatch):
    src = Affine(0.1, 0, -118, 0, -0.1, 34)
    prism, world = np.full((20, 20), np.nan, np.float32), np.full((20, 20), 200, np.float32)
    prism[:8] = 400
    world[:, :9] = np.nan
    asked = []
    for name, data in (("download_real_prism_annual", prism), ("download_real_worldclim_annual", world)):
        monkeypatch.setattr(rainfall, name, lambda bbox, out, data=data: (asked.append(1), (data, src))[1])
    grid = Affine(0.05, 0, -117.6, 0, -0.05, 33.6)
    rain = rainfall.annual_precip_on_grid(grid, (20, 20), "EPSG:4326", str(tmp_path))
    assert rain[0, 0] == 400 and rain[-1, -1] == 200
    assert np.isfinite(rain).all()
    again = rainfall.annual_precip_on_grid(grid, (20, 20), "EPSG:4326", str(tmp_path))
    assert len(asked) == 2 and np.array_equal(rain, again)


def test_shapes_move_to_another_crs_from_wkb_or_geometry():
    import shapely
    from pyproj import Transformer

    from terrain_maker.terrain.overture import project_shapes

    line = shapely.LineString([(-117.2, 32.7), (-117.1, 32.8)])
    expected = [Transformer.from_crs("EPSG:4326", "EPSG:32611", always_xy=True).transform(*p) for p in line.coords]
    for shape in (line, line.wkb):
        assert np.allclose(shapely.get_coordinates(project_shapes(shape, "EPSG:32611")), expected)
    many = project_shapes([line.wkb, line.wkb], "EPSG:32611")
    assert len(many) == 2 and many[1].geom_type == "LineString"
    back = project_shapes(many[0], "EPSG:4326", from_crs="EPSG:32611")
    assert np.allclose(shapely.get_coordinates(back), line.coords)
    assert len(project_shapes([], "EPSG:32611")) == 0


def test_a_file_is_downloaded_once_and_never_left_half_written(tmp_path, monkeypatch):
    import requests

    from terrain_maker.terrain.data_loading import download_file

    calls = []

    class Response:
        content = b"map"

        def __init__(self, ok):
            self.ok = ok

        def raise_for_status(self):
            if not self.ok:
                raise requests.HTTPError("404")

    monkeypatch.setattr(requests, "get", lambda url, **_: calls.append(url) or Response("good" in url))
    path = tmp_path / "scans" / "sheet.tif"
    with pytest.raises(requests.HTTPError):
        download_file("https://example.com/bad", path)
    assert not path.exists()
    assert download_file("https://example.com/good", path).read_bytes() == b"map"
    download_file("https://example.com/good", path)
    assert len(calls) == 2
    assert [p.name for p in path.parent.iterdir()] == ["sheet.tif"]


def test_overture_leaves_out_small_features(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from pyarrow import fs

    from terrain_maker.terrain.overture import download_overture

    boxes = [{"xmin": -117.0, "xmax": -117.0 + wide, "ymin": 32.7, "ymax": 32.7 + tall}
             for wide, tall in ((.001, .001), (.05, .001), (.001, .05))]
    folder = tmp_path / "overturemaps-us-west-2/release/r/theme=base/type=water"
    folder.mkdir(parents=True)
    pq.write_table(pa.table({"name": ["pond", "wide", "tall"], "bbox": boxes}), folder / "part.parquet")
    monkeypatch.setattr(fs, "S3FileSystem", lambda **_: fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem()))
    everything = download_overture(BBOX, "base", "water", ["name"], "r", tmp_path / "all.parquet")
    large = download_overture(BBOX, "base", "water", ["name"], "r", tmp_path / "large.parquet", smallest=.01)
    assert everything["name"].to_pylist() == ["pond", "wide", "tall"]
    assert large["name"].to_pylist() == ["wide", "tall"]

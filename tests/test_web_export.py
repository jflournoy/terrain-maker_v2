"""Binary glTF export of terrain meshes, for WebGL viewers such as three.js."""

import json
import struct

import numpy as np
import pytest
from rasterio import Affine

from terrain_maker.terrain.color_mapping import elevation_colormap
from terrain_maker.terrain.core import Terrain
from terrain_maker.terrain.mesh_operations import MeshData
from terrain_maker.terrain.web_export import mesh_to_glb

COMPONENT_DTYPE = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
TYPE_WIDTH = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}


def _read_glb(path):
    """Parse a .glb into (json document, {accessor index: numpy array})."""
    raw = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF" and version == 2 and length == len(raw)
    json_len, json_type = struct.unpack_from("<I4s", raw, 12)
    assert json_type == b"JSON"
    doc = json.loads(raw[20:20 + json_len])
    bin_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<I4s", raw, bin_off)
    assert bin_type == b"BIN\x00"
    blob = raw[bin_off + 8:bin_off + 8 + bin_len]

    arrays = {}
    for i, acc in enumerate(doc["accessors"]):
        view = doc["bufferViews"][acc["bufferView"]]
        dtype = COMPONENT_DTYPE[acc["componentType"]]
        width = TYPE_WIDTH[acc["type"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        flat = np.frombuffer(blob, dtype=dtype, count=acc["count"] * width, offset=start)
        arrays[i] = flat.reshape(acc["count"], width) if width > 1 else flat
    return doc, arrays


def _attributes(doc, arrays):
    prim = doc["meshes"][0]["primitives"][0]
    attrs = {name: arrays[idx] for name, idx in prim["attributes"].items()}
    return attrs, arrays[prim["indices"]]


def _square_mesh(colors=None):
    # Two quads side by side in Blender coords (x east, y north, z up)
    vertices = np.array([
        [0, 0, 0], [1, 0, 0], [2, 0, 0],
        [0, 1, 1], [1, 1, 1], [2, 1, 2],
    ], dtype=np.float64)
    faces = [(0, 1, 4, 3), (1, 2, 5, 4)]
    return MeshData(vertices=vertices, faces=faces, y_valid=np.array([0, 0, 0, 1, 1, 1]),
                    x_valid=np.array([0, 1, 2, 0, 1, 2]), colors=colors)


def test_writes_valid_glb_container(tmp_path):
    path = mesh_to_glb(_square_mesh(), tmp_path / "m.glb")
    doc, _ = _read_glb(path)
    assert doc["asset"]["version"] == "2.0"
    assert doc["scenes"][doc["scene"]]["nodes"] == [0]


def test_quads_become_two_triangles_each(tmp_path):
    doc, arrays = _read_glb(mesh_to_glb(_square_mesh(), tmp_path / "m.glb"))
    _, indices = _attributes(doc, arrays)
    assert len(indices) == 4 * 3
    assert set(indices.tolist()) == set(range(6))


def test_polygons_are_fan_triangulated(tmp_path):
    vertices = np.array([[0, 0, 0], [2, 0, 0], [3, 1, 0], [1, 2, 0], [-1, 1, 0]], float)
    mesh = MeshData(vertices=vertices, faces=[(0, 1, 2, 3, 4)],
                    y_valid=np.arange(5), x_valid=np.zeros(5, int))
    doc, arrays = _read_glb(mesh_to_glb(mesh, tmp_path / "p.glb"))
    _, indices = _attributes(doc, arrays)
    np.testing.assert_array_equal(indices.reshape(-1, 3), [[0, 1, 2], [0, 2, 3], [0, 3, 4]])


def test_positions_are_converted_to_y_up_with_bounds(tmp_path):
    doc, arrays = _read_glb(mesh_to_glb(_square_mesh(), tmp_path / "m.glb"))
    attrs, _ = _attributes(doc, arrays)
    # Blender (x, y, z) -> glTF (x, z, -y)
    np.testing.assert_allclose(attrs["POSITION"][5], [2, 2, -1])
    acc = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    np.testing.assert_allclose(acc["min"], attrs["POSITION"].min(axis=0))
    np.testing.assert_allclose(acc["max"], attrs["POSITION"].max(axis=0))


def test_normals_are_unit_length_and_point_up_on_flat_ground(tmp_path):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    mesh = MeshData(vertices=vertices, faces=[(0, 1, 2, 3)],
                    y_valid=np.zeros(4, int), x_valid=np.arange(4))
    doc, arrays = _read_glb(mesh_to_glb(mesh, tmp_path / "f.glb"))
    attrs, _ = _attributes(doc, arrays)
    np.testing.assert_allclose(attrs["NORMAL"], np.tile([0, 1, 0], (4, 1)), atol=1e-6)


def test_colors_are_stored_linear(tmp_path):
    grid = np.full((2, 3, 3), 128, dtype=np.uint8)  # sRGB 128/255
    doc, arrays = _read_glb(mesh_to_glb(_square_mesh(grid), tmp_path / "c.glb"))
    attrs, _ = _attributes(doc, arrays)
    acc = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]]
    assert acc["normalized"] is True
    linear = attrs["COLOR_0"][:, :3] / np.iinfo(attrs["COLOR_0"].dtype).max
    np.testing.assert_allclose(linear, 0.2158605, atol=2e-4)


def test_face_index_out_of_range_raises(tmp_path):
    mesh = _square_mesh()
    mesh.faces = [(0, 1, 99)]
    with pytest.raises(ValueError, match="out of range"):
        mesh_to_glb(mesh, tmp_path / "bad.glb")


def test_terrain_export_glb_matches_build_mesh(tmp_path):
    yy, xx = np.mgrid[0:20, 0:25]
    dem = (100 + 5 * np.sin(xx / 4) + 2 * np.cos(yy / 3)).astype(np.float32)
    terrain = Terrain(dem, Affine(30, 0, 320000, 0, -30, 4700000), dem_crs="EPSG:32617")
    terrain.transforms.append(lambda data, trans: (data, trans, None))
    terrain.apply_transforms()
    terrain.set_color_mapping(elevation_colormap, ["dem"])

    path = terrain.export_glb(tmp_path / "t.glb", verbose=False)

    doc, arrays = _read_glb(path)
    attrs, _ = _attributes(doc, arrays)
    assert len(attrs["POSITION"]) == len(terrain.vertices)
    assert not hasattr(terrain, "terrain_obj")


# --- Heightmap export: elevation and colors as images, for GPU-built meshes ---

from PIL import Image  # noqa: E402

from terrain_maker.terrain.web_export import (  # noqa: E402
    decode_terrarium,
    encode_terrarium,
    write_heightmap,
)


def test_terrarium_round_trip_is_exact_to_a_256th_of_a_metre():
    heights = np.array([[-134.0, 0.0, 0.5], [1279.51, -1344.2, 8848.86]])
    rgb = encode_terrarium(heights)
    assert rgb.dtype == np.uint8 and rgb.shape == (2, 3, 3)
    assert np.max(np.abs(decode_terrarium(rgb) - heights)) <= 1 / 256


def test_terrarium_matches_the_published_encoding():
    """elev = R*256 + G + B/256 - 32768 (AWS Terrain Tiles terrarium)."""
    rgb = encode_terrarium(np.array([[0.0]]))
    assert tuple(rgb[0, 0]) == (128, 0, 0)


def test_terrarium_refuses_nan_and_out_of_range():
    with pytest.raises(ValueError, match="NaN"):
        encode_terrarium(np.array([[np.nan, 1.0]]))
    with pytest.raises(ValueError, match="range"):
        encode_terrarium(np.array([[40000.0]]))


def _grid(rows, cols, south_up):
    heights = np.arange(rows * cols, dtype=np.float64).reshape(rows, cols)
    colors = np.zeros((rows, cols, 4), dtype=np.uint8)
    colors[..., 0] = np.arange(rows)[:, None]
    colors[..., 3] = 255
    if south_up:
        tf = Affine(30, 0, 500000, 0, 30, 3600000)
    else:
        tf = Affine(30, 0, 500000, 0, -30, 3600000 + 30 * rows)
    return heights, colors, tf


@pytest.mark.parametrize("south_up", [False, True])
def test_heightmap_images_put_north_at_the_top(tmp_path, south_up):
    heights, colors, tf = _grid(4, 5, south_up)
    meta = write_heightmap(heights, colors, tf, "EPSG:32611", tmp_path)

    h = decode_terrarium(np.asarray(Image.open(tmp_path / meta["height_image"]).convert("RGB")))
    c = np.asarray(Image.open(tmp_path / meta["color_image"]).convert("RGB"))
    north_row = 0 if not south_up else 3
    assert np.allclose(h[0], heights[north_row], atol=1 / 256)
    assert np.all(c[0, :, 0] == colors[north_row, 0, 0])
    assert meta["transform"][4] < 0  # image rows run north to south


@pytest.mark.parametrize("south_up", [False, True])
def test_heightmap_metadata_keeps_the_footprint(tmp_path, south_up):
    heights, colors, tf = _grid(4, 5, south_up)
    meta = write_heightmap(heights, colors, tf, "EPSG:32611", tmp_path)

    assert (meta["width"], meta["height"]) == (5, 4)
    assert meta["crs"] == "EPSG:32611"
    assert meta["bounds"] == pytest.approx([500000, 3600000, 500150, 3600120])
    assert meta["min_m"] == pytest.approx(0) and meta["max_m"] == pytest.approx(19)
    on_disk = json.loads((tmp_path / "heightmap.json").read_text())
    assert on_disk == json.loads(json.dumps(meta))


def test_heightmap_accepts_float_colors_and_rejects_mismatched_shapes(tmp_path):
    heights, colors, tf = _grid(4, 5, False)
    meta = write_heightmap(heights, colors.astype(np.float64) / 255, tf, "EPSG:32611", tmp_path)
    c = np.asarray(Image.open(tmp_path / meta["color_image"]).convert("RGB"))
    assert np.all(c[:, 0, 0] == np.arange(4))
    with pytest.raises(ValueError, match="shape"):
        write_heightmap(heights, colors[:3], tf, "EPSG:32611", tmp_path)


def test_terrain_export_heightmap_writes_metres_from_a_scaled_layer(tmp_path):
    dem = np.linspace(-100, 900, 20 * 25, dtype=np.float32).reshape(20, 25)
    terrain = Terrain(dem, Affine(30, 0, 320000, 0, -30, 4700000), dem_crs="EPSG:32617")
    terrain.transforms.append(lambda data, trans: (data * 0.001, trans, None))
    terrain.apply_transforms()
    terrain.set_color_mapping(elevation_colormap, ["dem"])

    meta = terrain.export_heightmap(tmp_path, height_layer="dem", metres_per_unit=1000.0)

    h = decode_terrarium(np.asarray(Image.open(tmp_path / meta["height_image"]).convert("RGB")))
    assert np.allclose(h, dem, atol=1 / 256 + 1e-3)
    assert meta["min_m"] == pytest.approx(-100, abs=0.01)


def test_terrain_export_heightmap_requires_the_unit_conversion(tmp_path):
    terrain = Terrain(np.ones((4, 4), np.float32), Affine(30, 0, 0, 0, -30, 0), dem_crs="EPSG:32617")
    terrain.transforms.append(lambda data, trans: (data, trans, None))
    terrain.apply_transforms()
    terrain.set_color_mapping(elevation_colormap, ["dem"])
    with pytest.raises(TypeError):
        terrain.export_heightmap(tmp_path, height_layer="dem")

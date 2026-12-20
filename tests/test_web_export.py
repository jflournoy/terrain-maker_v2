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

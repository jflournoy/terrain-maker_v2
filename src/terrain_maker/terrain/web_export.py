"""Export terrain meshes as binary glTF (.glb) for WebGL viewers such as three.js.

Works on :class:`~terrain_maker.terrain.mesh_operations.MeshData`, the Blender-free mesh
that :meth:`Terrain.build_mesh` returns, so no Blender is needed. ``Terrain.export_glb``
builds the mesh and writes it in one call.

What is written:

- ``POSITION``: float32, converted from Blender's z-up (x east, y north, z up) to glTF's
  y-up (x east, y up, z south): ``(x, y, z) -> (x, z, -y)``.
- ``NORMAL``: smooth per-vertex normals (area-weighted face normals), so lit materials
  shade correctly without the viewer recomputing them.
- ``COLOR_0``: the mesh's vertex colors, converted from sRGB to linear (glTF vertex
  colors are linear) and stored as normalized uint16, which avoids banding in dark tones.
- Indices: uint32 triangles. Quads split into two triangles; larger polygons are
  fan-triangulated, which suits the convex faces terrain meshes are made of.

Resolution: every mesh vertex is written. A browser handles a few hundred thousand
vertices comfortably; build the web mesh with ``configure_for_target_vertices`` at that
budget rather than exporting a print-resolution mesh. Each vertex costs 32 bytes and each
triangle 12, so 250,000 vertices make a file of about 14 MB.
"""

from __future__ import annotations

import json
import logging
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_FLOAT, _USHORT, _UINT = 5126, 5123, 5125
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963


def _triangulate(faces, n_vertices: int) -> np.ndarray:
    """(T, 3) uint32 triangles from a list of faces of 3 or more vertex indices."""
    by_size = defaultdict(list)
    for face in faces:
        by_size[len(face)].append(face)
    if any(size < 3 for size in by_size):
        raise ValueError("Faces need at least 3 vertices")

    parts = []
    for size, group in sorted(by_size.items()):
        polys = np.asarray(group, dtype=np.int64)
        # Fan from each face's first vertex: (0, k, k+1) for k = 1 .. size-2, face by face
        fans = np.stack([polys[:, [0, k, k + 1]] for k in range(1, size - 1)], axis=1)
        parts.append(fans.reshape(-1, 3))
    tris = np.concatenate(parts) if parts else np.empty((0, 3), dtype=np.int64)

    if tris.size and (tris.min() < 0 or tris.max() >= n_vertices):
        raise ValueError(
            f"Face vertex index out of range: indices span [{tris.min()}, {tris.max()}] "
            f"but the mesh has {n_vertices} vertices"
        )
    return tris.astype(np.uint32)


def _vertex_normals(positions: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted smooth normals; vertices on no triangle get straight up (0, 1, 0)."""
    p0, p1, p2 = (positions[tris[:, i]] for i in range(3))
    face_n = np.cross(p1 - p0, p2 - p0)
    normals = np.zeros_like(positions)
    for i in range(3):
        np.add.at(normals, tris[:, i], face_n)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    unused = length[:, 0] == 0
    normals[unused] = (0.0, 1.0, 0.0)
    length[unused] = 1.0
    return (normals / length).astype(np.float32)


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _pad4(data: bytes, fill: bytes = b"\x00") -> bytes:
    return data + fill * (-len(data) % 4)


def mesh_to_glb(mesh, path, *, name: str = "terrain", roughness: float = 0.9) -> Path:
    """Write a MeshData as a binary glTF 2.0 file and return its path.

    Args:
        mesh: MeshData from ``Terrain.build_mesh()`` (vertices in Blender z-up coordinates).
        path: Output ``.glb`` path; parent directories are created.
        name: Name for the glTF mesh and node.
        roughness: PBR roughness of the single vertex-colored material (metallic is 0).

    Raises:
        ValueError: If a face references a vertex that does not exist.
    """
    path = Path(path)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must be (V, 3), got {vertices.shape}")

    tris = _triangulate(mesh.faces, len(vertices))
    positions = np.column_stack([vertices[:, 0], vertices[:, 2], -vertices[:, 1]])
    normals = _vertex_normals(positions, tris)
    positions = positions.astype(np.float32)

    rgba = np.asarray(mesh.vertex_colors(), dtype=np.float64)
    rgba[:, :3] = _srgb_to_linear(np.clip(rgba[:, :3], 0.0, 1.0))
    colors = np.round(np.clip(rgba, 0.0, 1.0) * 65535).astype(np.uint16)

    blobs = [positions.tobytes(), normals.tobytes(), colors.tobytes(), tris.tobytes()]
    views, offset = [], 0
    targets = [_ARRAY_BUFFER, _ARRAY_BUFFER, _ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER]
    for blob, target in zip(blobs, targets):
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(blob),
                      "target": target})
        offset += len(_pad4(blob))
    binary = b"".join(_pad4(b) for b in blobs)

    n = len(positions)
    doc = {
        "asset": {"version": "2.0", "generator": "terrain-maker web_export"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2},
            "indices": 3, "material": 0, "mode": 4,
        }]}],
        "materials": [{"name": f"{name}_vertex_color", "pbrMetallicRoughness": {
            "baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0,
            "roughnessFactor": float(roughness)}}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": _FLOAT, "count": n, "type": "VEC3",
             "min": positions.min(axis=0).tolist(), "max": positions.max(axis=0).tolist()},
            {"bufferView": 1, "componentType": _FLOAT, "count": n, "type": "VEC3"},
            {"bufferView": 2, "componentType": _USHORT, "count": n, "type": "VEC4",
             "normalized": True},
            {"bufferView": 3, "componentType": _UINT, "count": int(tris.size), "type": "SCALAR"},
        ],
    }

    json_chunk = _pad4(json.dumps(doc, separators=(",", ":")).encode(), b" ")
    total = 12 + 8 + len(json_chunk) + 8 + len(binary)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(json_chunk), b"JSON") + json_chunk)
        f.write(struct.pack("<I4s", len(binary), b"BIN\x00") + binary)
    logger.info(f"Wrote {path}: {n:,} vertices, {len(tris):,} triangles, {total / 1e6:.1f} MB")
    return path

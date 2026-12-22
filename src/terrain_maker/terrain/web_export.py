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


# =============================================================================
# Heightmap export: elevation and colors as images, for meshes built on the GPU
# =============================================================================
#
# A glTF mesh fixes its detail at export time. For zoomable WebGL views, export the
# grid itself instead: a "terrarium"-encoded height image (the encoding AWS Terrain
# Tiles and many web map libraries use, exact to 1/256 m), a color image of the same
# size, and a JSON file with the grid's georeferencing. A viewer then builds a mesh
# on the GPU, dense near the camera and coarse far away, and shades every pixel from
# the full-resolution images.

TERRARIUM_OFFSET = 32768.0


def encode_terrarium(heights_m: np.ndarray) -> np.ndarray:
    """Encode heights in metres as terrarium RGB: elev = R*256 + G + B/256 - 32768.

    Raises:
        ValueError: On NaN (fill or crop nodata first) or heights outside the
            encodable range [-32768, 32768).
    """
    h = np.asarray(heights_m, dtype=np.float64)
    if np.isnan(h).any():
        raise ValueError("Heights contain NaN: fill or crop nodata before encoding")
    v = h + TERRARIUM_OFFSET
    if v.min() < 0 or v.max() >= 65536:
        raise ValueError(
            f"Heights {h.min():.1f} to {h.max():.1f} m are outside the terrarium range "
            "[-32768, 32768)"
        )
    v = np.round(v * 256) / 256
    whole = np.floor(v)
    rgb = np.stack([whole // 256, whole % 256, np.round((v - whole) * 256)], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def decode_terrarium(rgb: np.ndarray) -> np.ndarray:
    """Heights in metres from terrarium RGB (any trailing alpha is ignored)."""
    c = np.asarray(rgb, dtype=np.float64)
    return c[..., 0] * 256 + c[..., 1] + c[..., 2] / 256 - TERRARIUM_OFFSET


def _colors_to_uint8_rgb(colors: np.ndarray) -> np.ndarray:
    c = np.asarray(colors)
    if c.ndim != 3 or c.shape[2] not in (3, 4):
        raise ValueError(f"colors must be (H, W, 3) or (H, W, 4), got shape {c.shape}")
    if c.dtype == np.uint8:
        return c[..., :3]
    return np.round(np.clip(c[..., :3].astype(np.float64), 0, 1) * 255).astype(np.uint8)


def write_heightmap(heights_m, colors, transform, crs: str, out_dir, *,
                    name: str = "heightmap") -> dict:
    """Write a height image, a color image and their georeferencing for a WebGL viewer.

    Images are written north-up (row 0 is the northern edge): a south-up grid, as after
    ``flip_raster``, is flipped back and its transform adjusted. Writes ``{name}.png``
    (terrarium heights), ``{name}_color.png`` and ``{name}.json``, and returns the JSON's
    content: image names, width, height, crs, the north-up affine transform as six
    numbers (a, b, c, d, e, f), bounds (left, bottom, right, top), and min_m / max_m.

    Args:
        heights_m: (H, W) heights in metres, no NaN.
        colors: (H, W, 3 or 4) colors, uint8 or floats in 0-1, aligned with heights_m.
        transform: rasterio Affine of the grid (north-up or south-up, no rotation).
        crs: CRS of the transform, e.g. "EPSG:32611".
        out_dir: Output directory; created if missing.
    """
    from PIL import Image
    from rasterio import Affine

    heights = np.asarray(heights_m, dtype=np.float64)
    if heights.ndim != 2:
        raise ValueError(f"heights_m must be 2D, got shape {heights.shape}")
    rgb = _colors_to_uint8_rgb(colors)
    if rgb.shape[:2] != heights.shape:
        raise ValueError(f"colors shape {rgb.shape[:2]} does not match heights shape {heights.shape}")
    if transform.b != 0 or transform.d != 0:
        raise ValueError("Rotated transforms are not supported")

    rows, cols = heights.shape
    if transform.e > 0:  # south-up: row 0 is the southern edge
        heights, rgb = heights[::-1], rgb[::-1]
        transform = Affine(transform.a, 0, transform.c, 0, -transform.e,
                           transform.f + transform.e * rows)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    height_image, color_image = f"{name}.png", f"{name}_color.png"
    Image.fromarray(encode_terrarium(heights), "RGB").save(out_dir / height_image, optimize=True)
    Image.fromarray(np.ascontiguousarray(rgb), "RGB").save(out_dir / color_image, optimize=True)

    left, top = transform.c, transform.f
    right, bottom = left + transform.a * cols, top + transform.e * rows
    meta = {
        "height_image": height_image,
        "color_image": color_image,
        "encoding": "terrarium",
        "width": int(cols),
        "height": int(rows),
        "crs": crs,
        "transform": [float(v) for v in tuple(transform)[:6]],
        "bounds": [float(min(left, right)), float(min(top, bottom)),
                   float(max(left, right)), float(max(top, bottom))],
        "min_m": float(heights.min()),
        "max_m": float(heights.max()),
    }
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1))
    logger.info(f"Heightmap {cols}x{rows} -> {out_dir / height_image}, {out_dir / color_image}")
    return meta


def write_flow_directions(tree, path) -> Path:
    """Write a drainage tree as an 8-bit image, so a viewer can trace water downhill.

    Codes 0-7 name the neighbour a cell drains to, clockwise from east (E, SE, S, SW, W, NW,
    N, NE) with row 0 at the north; 8 is an outlet and 9 has no route.

    Args:
        tree: DrainageTree over a north-up grid, usually the one given to write_heightmap.
        path: PNG file to write.
    """
    from PIL import Image

    w = tree.shape[1]
    code = np.where(tree.parent == -1, 8, 9).astype(np.uint8)
    step = tree.parent - np.arange(tree.parent.size)
    for k, d in enumerate((1, w + 1, w, w - 1, -1, -w - 1, -w, -w + 1)):
        code[(tree.parent >= 0) & (step == d)] = k
    if (code[tree.parent >= 0] > 7).any():
        raise ValueError("A flow step does not lead to a neighbouring cell")
    Image.fromarray(code.reshape(tree.shape)).save(path, optimize=True)
    return Path(path)


def write_flood_barriers(heights_m, flood_level_m, path) -> Path:
    """Write how far above each cell open water must stand to reach it, in centimetres.

    Stored as R * 256 + G and capped at 655.35 m. Zero wherever nothing is in the way. Values
    round up, so a cell level with the lip of its barrier stays dry.

    Args:
        heights_m: Heights exactly as the viewer will decode them (see decode_terrarium).
        flood_level_m: Result of hydrology.drainage_tree.flood_level on those heights.
        path: PNG file to write.
    """
    from PIL import Image

    extra = np.asarray(flood_level_m, dtype=np.float64) - np.asarray(heights_m, dtype=np.float64)
    if (extra < 0).any():
        raise ValueError("flood_level_m is below heights_m; were they made from the same grid?")
    cm = np.ceil(np.clip(extra, 0, 655.35) * 100 - 1e-6).clip(0, 65535).astype(np.uint16)
    rgb = np.stack([cm >> 8, cm & 255, np.zeros_like(cm)], axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(path, optimize=True)
    return Path(path)


def write_streams(distance_px, strength, path) -> Path:
    """Write where streams run, so a viewer can fill them at any width.

    R is the distance to the nearest stream's center in eighths of a pixel (capped at 31.9
    pixels), and G is strength: 0-1, for example the scaled logarithm of peak flow.

    Args:
        distance_px, strength: Arrays on the grid given to write_heightmap, north up.
        path: PNG file to write.
    """
    from PIL import Image

    d, s = np.asarray(distance_px, dtype=float), np.asarray(strength, dtype=float)
    if s.min() < 0 or s.max() > 1:
        raise ValueError(f"strength must be within 0-1, got {s.min()} to {s.max()}")
    rgb = np.stack([np.clip(np.round(d * 8), 0, 255), np.where(d < 31.9, np.round(s * 255), 0), 0 * d], axis=-1)
    Image.fromarray(rgb.astype(np.uint8)).save(path, optimize=True)
    return Path(path)

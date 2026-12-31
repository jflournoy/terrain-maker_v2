"""Water one can see into: a sheet over the bed of a river, clear in the shallows and white where it falls."""

from typing import NamedTuple

import bpy
import numpy as np
from rasterio import Affine
from scipy import ndimage

from terrain_maker.terrain.materials import apply_clear_water

SMOOTH_M = 5.0                 # the sheet follows the ground, less the bumps smaller than this
SUNK_M = 0.2                   # it lies this far under the banks, so that they end it, not its own edge
BANK_SLOPE = 0.35              # of the bed, down from the banks
SHALLOW = 0.6                  # share of the depth that is missing under foam: rapids are shallow, pools deep
FOAM_SLOPES = 0.12, 0.6        # of the water where foam starts, and where it hides the bed


class ClearWater(NamedTuple):
    surface: np.ndarray        # heights in metres, NaN where there is no water
    foam: np.ndarray           # 0 for clear water to 1 for white
    transform: Affine
    sight: float               # metres of water that take most of the red out of the light


def fill_river(ground, wet, transform, *, deepest: float = 3.0, sight: float = 5.0):
    """Dig a bed for a river and lay clear water in it.

    Surveys from the air see the top of the water, so the bed is not measured: it slopes down from the banks to
    deepest. Rocks that stand out of the water keep standing out of it.

    Args:
        ground: Heights in metres on a north-up grid, NaN where there are none.
        wet: True where there is water.

    Returns:
        (bed, ClearWater): the ground with the river's bed in it, and the water.
    """
    cell, known = transform.a, np.isfinite(ground)
    wet = wet & known
    if not wet.any():
        raise ValueError("No cell of the ground is wet")
    sigma = SMOOTH_M / cell / 2
    level = (ndimage.gaussian_filter(np.where(wet, ground, 0.0), sigma)
             / np.maximum(ndimage.gaussian_filter(wet.astype(float), sigma), 1e-3))
    sheet = ndimage.binary_dilation(wet, iterations=2) & known
    slope = np.hypot(*np.gradient(np.where(sheet, level, ground), cell))
    slope = ndimage.gaussian_filter(np.where(wet & np.isfinite(slope), slope, 0.0), sigma)
    start, full = FOAM_SLOPES
    foam = np.clip((slope - start) / (full - start), 0, 1)
    depth = np.minimum(BANK_SLOPE * cell * ndimage.distance_transform_edt(wet), deepest) * (1 - SHALLOW * foam)
    return ground - depth, ClearWater(np.where(sheet, level - SUNK_M, np.nan), foam, transform, sight)


def lay_water(water: ClearWater, world: np.ndarray, elevation_scale: float):
    """Add water to the Blender scene.

    Args:
        world: 4x4 matrix from (x, y, height, 1) to the scene, for heights in metres times elevation_scale.
    """
    there = np.isfinite(water.surface)
    number = np.full(there.shape, -1)
    number[there] = np.arange(there.sum())
    rows, cols = np.nonzero(there)
    x, y = water.transform * (cols + 0.5, rows + 0.5)
    points = np.column_stack([x, y, water.surface[there] * elevation_scale, np.ones(len(x))]) @ world.T
    faces = np.stack([number[:-1, :-1], number[1:, :-1], number[1:, 1:], number[:-1, 1:]], axis=-1).reshape(-1, 4)
    faces = faces[(faces >= 0).all(axis=1)]
    a, b, d = points[faces[0, [0, 1, 3]], :3]
    if np.cross(b - a, d - a)[2] < 0:                  # light must enter it from above
        faces = faces[:, ::-1]
    mesh = bpy.data.meshes.new("Water")
    mesh.from_pydata(points[:, :3], [], faces)
    mesh.shade_smooth()
    mesh.attributes.new("foam", "FLOAT", "POINT").data.foreach_set("value", water.foam[there].astype(np.float32))
    metre = np.linalg.norm(world[:3, 2]) * elevation_scale
    mesh.materials.append(bpy.data.materials.new("Water"))
    apply_clear_water(mesh.materials[0], sight=water.sight * metre)
    sheet = bpy.data.objects.new("Water", mesh)
    bpy.context.collection.objects.link(sheet)
    return sheet

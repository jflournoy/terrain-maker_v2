"""Water one can see into: a smooth translucent sheet that lies in the channel of a river."""

from typing import NamedTuple

import bpy
import numpy as np
from rasterio import Affine
from scipy import ndimage

from terrain_maker.terrain.materials import apply_clear_water

SMOOTH_M = 12.0                # the sheet follows the river downhill, less the bumps smaller than this


class ClearWater(NamedTuple):
    surface: np.ndarray        # heights in metres, NaN where there is no water
    transform: Affine
    sight: float               # metres of water that tint what lies under them by its color
    shine: float = 1.0         # how much it mirrors what is around it, 0-1


def fill_river(ground, wet, transform, *, depth: float = 1.0, sight: float = 1.8, shine: float = 1.0):
    """Lay clear, smooth water in the channel of a river.

    Surveys from the air see the top of the water, so the ground is lowered by the depth to be the bed. What stands
    higher than the water, such as rocks, is cut off to lie as deep.

    Args:
        ground: Heights in metres on a north-up grid, NaN where there are none.
        wet: True where there is water.
        shine: How much it mirrors. Seen from low down, 0 keeps bright slopes beyond it from lying on the water.

    Returns:
        (bed, ClearWater): the ground with the river's bed in it, and the water.
    """
    wet = wet & np.isfinite(ground)
    if not wet.any():
        raise ValueError("No cell of the ground is wet")
    sigma = SMOOTH_M / transform.a / 2
    weight = ndimage.gaussian_filter(wet.astype(float), sigma)
    level = ndimage.gaussian_filter(np.where(wet, ground, 0.0), sigma) / np.maximum(weight, 1e-6)
    sheet = ndimage.binary_dilation(wet)               # its edge lies in the banks
    bed = np.where(wet, np.minimum(ground, level) - depth, ground)
    return bed, ClearWater(np.where(sheet, level, np.nan), transform, sight, shine)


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
    metre = np.linalg.norm(world[:3, 2]) * elevation_scale
    mesh.materials.append(bpy.data.materials.new("Water"))
    apply_clear_water(mesh.materials[0], sight=water.sight * metre, shine=water.shine)
    sheet = bpy.data.objects.new("Water", mesh)
    bpy.context.collection.objects.link(sheet)
    return sheet

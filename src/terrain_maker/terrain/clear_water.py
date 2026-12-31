"""Water one can see into: a sheet over the bed of a river, clear in the shallows and white where it falls."""

from typing import NamedTuple

import bpy
import numpy as np
from rasterio import Affine
from scipy import ndimage

from terrain_maker.terrain.materials import apply_clear_water

SMOOTH_M = 8.0                 # the sheet follows the ground, less the bumps smaller than this
SUNK_M = 0.2                   # it lies this far under the banks, so that they end it, not its own edge
ROCK_M = 1.2                   # what stands higher than this out of the sheet is a rock
BANK_SLOPE = 0.35              # of the bed, down from the banks
SHALLOW = 0.6                  # share of the depth that is missing under foam: rapids are shallow, pools deep
FOAM_SLOPES = 0.06, 0.5        # of the water where foam starts, and where it hides the bed
STREAK_M, THREAD_M = 28.0, 1.3  # length and width of the streaks that foam is drawn out into
REACH_M = 25.0                 # the length of river over which its steepness and course are taken


class ClearWater(NamedTuple):
    surface: np.ndarray        # heights in metres, NaN where there is no water
    foam: np.ndarray           # 0 for clear water to 1 for white
    transform: Affine
    sight: float               # metres of water that take most of the red out of the light


def fill_river(ground, wet, transform, *, deepest: float = 9.0, sight: float = 5.0):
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
    level = _blur(ground, wet, SMOOTH_M / cell / 2)
    course = _blur(ground, wet, REACH_M / cell / 2)
    down, right = (-np.where(np.isfinite(slope), slope, 0) for slope in np.gradient(course, cell))
    steep = np.hypot(down, right)
    start, full = FOAM_SLOPES
    share = np.clip((steep - start) / (full - start), 0, 1) ** 0.7
    foam = np.clip(share + (_streaks(down, right, wet, cell) - 0.5) * 2.4 * np.sqrt(share * (1.15 - share)), 0, 1)
    depth = np.minimum(BANK_SLOPE * cell * ndimage.distance_transform_edt(wet), deepest) * (1 - SHALLOW * share)
    bed = np.where(wet & (ground < level + ROCK_M), np.minimum(level, ground + ROCK_M) - depth, ground)
    sheet = ndimage.binary_dilation(wet, iterations=2) & known
    return bed, ClearWater(np.where(sheet, level - SUNK_M, np.nan), foam * (share > 0), transform, sight)


def _blur(heights, wet, sigma):
    """Heights of the water smoothed along with nothing but water, and carried a little way over the banks."""
    weight = ndimage.gaussian_filter(wet.astype(float), sigma)
    total = ndimage.gaussian_filter(np.where(wet, heights, 0.0), sigma)
    return np.where(weight > 1e-6, total / np.maximum(weight, 1e-6), np.nan)


def _streaks(down, right, wet, cell):
    """Noise from 0 to 1 drawn out along the current: each cell takes the mean of the noise up and down stream."""
    noise = ndimage.gaussian_filter(np.random.default_rng(3).normal(size=wet.shape), THREAD_M / cell / 2)
    rows, cols = np.nonzero(wet)
    speed = np.maximum(np.hypot(down, right), 1e-9)
    total = np.zeros(len(rows))
    steps = max(int(STREAK_M / cell / 2), 1)
    for way in (-1, 1):
        at = np.array([rows, cols], float)
        for _ in range(steps):
            here = tuple(np.clip(np.rint(at).astype(int), 0, np.array(wet.shape)[:, None] - 1))
            total += noise[here]
            at += way * np.array([down[here], right[here]]) / speed[here]
    out = np.zeros(wet.shape)
    out[rows, cols] = np.argsort(np.argsort(total)) / len(total)
    return out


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

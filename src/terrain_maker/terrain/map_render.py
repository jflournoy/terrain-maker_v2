"""
Map renders, and where any point on the ground lands in the image.

render_overhead looks straight down from a camera, as an aerial photograph does: high ground leans
out from the middle, and past the edges of the map. It returns an OverheadImage. render_map looks
straight down without perspective, so that heights move nothing and the edges are straight, and returns
a MapImage. render_perspective looks across the terrain and returns a ViewImage. All of these place
labels and lines drawn on top of the render.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Quaternion
from PIL import Image
from pyproj import Transformer
from rasterio import Affine
from scipy import ndimage
from scipy.spatial import cKDTree

from terrain_maker.terrain.clear_water import ClearWater, lay_water
from terrain_maker.terrain.core import Terrain, flip_raster, scale_elevation
from terrain_maker.terrain.materials import apply_colormap_material
from terrain_maker.terrain.rendering import render_scene_to_file, setup_render_settings
from terrain_maker.terrain.scene_setup import (
    clear_scene, create_background_plane, frame_camera_to_objects, look_rotation, setup_camera, setup_hdri_lighting)

logger = logging.getLogger(__name__)


class MapImage:
    """Maps projected coordinates to pixels (x right, y down) in a top-down map image.

    Attributes:
        matrix: 3x2 array; pixels = [x, y, 1] @ matrix.
        crs: CRS of the coordinates.
        size: Image (width, height) in pixels.
    """

    def __init__(self, matrix, crs: str, size):
        self.matrix = np.asarray(matrix, dtype=float).reshape(3, 2)
        self.crs = crs
        self.size = tuple(int(v) for v in size)
        self._from_lonlat = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    @property
    def px_per_unit(self) -> float:
        """Pixels per CRS unit (usually a metre)."""
        return float(np.sqrt(abs(np.linalg.det(self.matrix[:2]))))

    def xy(self, x, y) -> np.ndarray:
        """Pixels of projected coordinates; scalars give (2,), arrays (N, 2)."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        return np.stack([x, y, np.ones_like(x)], axis=-1) @ self.matrix

    def lonlat(self, lon, lat) -> np.ndarray:
        """Pixels of WGS84 coordinates."""
        return self.xy(*self._from_lonlat.transform(lon, lat))

    def cells(self, col, row, transform) -> np.ndarray:
        """Pixels of (fractional) column and row positions on a grid; cell centers are at +0.5."""
        x, y = transform * (np.asarray(col, dtype=float), np.asarray(row, dtype=float))
        return self.xy(x, y)

    @classmethod
    def from_points(cls, xy, pixels, crs: str, size, max_residual_px: float = 1.0):
        """Fit from matching points. Raises RuntimeError if no affine map fits them."""
        xy, pixels = np.asarray(xy, dtype=float), np.asarray(pixels, dtype=float)
        # Centered and scaled, since projected coordinates are millions of metres
        mid, span = xy.mean(axis=0), np.abs(xy - xy.mean(axis=0)).max()
        design = np.column_stack([(xy - mid) / span, np.ones(len(xy))])
        fit, *_ = np.linalg.lstsq(design, pixels, rcond=None)
        worst = float(np.abs(design @ fit - pixels).max())
        if worst > max_residual_px:
            raise RuntimeError(f"The image is not an affine view of the map (off by up to "
                               f"{worst:.1f} px); is the camera orthographic and straight down?")
        linear = fit[:2] / span
        return cls(np.vstack([linear, fit[2] - mid @ linear]), crs, size)

    @classmethod
    def from_grid(cls, transform, shape, crs: str, width: int):
        """For an image made straight from a grid of this shape, resized to width."""
        scale = width / shape[1]
        inverse = ~transform
        matrix = np.array([[inverse.a, inverse.d], [inverse.b, inverse.e], [inverse.c, inverse.f]])
        return cls(matrix * scale, crs, (width, round(shape[0] * scale)))

    @classmethod
    def from_render(cls, terrain, mesh, camera, width: int, height: int):
        """For a finished render. Call after rendering: Blender projects with the scene's
        output size, which render_scene_to_file sets."""
        info = terrain.data_layers["dem"]
        rows, cols = np.asarray(terrain.y_valid), np.asarray(terrain.x_valid)
        r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
        grid, pixels = [], []
        for r in np.linspace(r0, r1, 5)[1:-1]:
            for c in np.linspace(c0, c1, 6)[1:-1]:
                k = int(np.argmin((rows - r) ** 2 + (cols - c) ** 2))
                view = world_to_camera_view(bpy.context.scene, camera,
                                            mesh.matrix_world @ mesh.data.vertices[k].co)
                pixels.append((view.x * width, (1 - view.y) * height))
                grid.append(info["transformed_transform"] * (cols[k] + 0.5, rows[k] + 0.5))
        return cls.from_points(grid, pixels, str(info["transformed_crs"]), (width, height))

    def save(self, path):
        Path(path).write_text(json.dumps(
            {"matrix": self.matrix.tolist(), "crs": self.crs, "size": self.size}))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


class ViewImage:
    """Maps points on or above the ground to pixels (x right, y down) in a perspective render.

    Attributes:
        matrix: 3x4 array; (u, v, w) = matrix @ [x, y, height, 1], and pixels = (u / w, v / w).
        crs: CRS of x and y. Heights are in the terrain's own units, after its transforms.
        size: Image (width, height) in pixels.
    """

    def __init__(self, matrix, crs: str, size):
        self.matrix = np.asarray(matrix, dtype=float).reshape(3, 4)
        self.crs = crs
        self.size = tuple(int(v) for v in size)
        self._from_lonlat = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    def xyz(self, x, y, height) -> np.ndarray:
        """Pixels of projected coordinates and heights; NaN behind the camera."""
        x, y, height = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (x, y, height)))
        uvw = np.stack([x, y, height, np.ones_like(x)], axis=-1) @ self.matrix.T
        w = np.where(uvw[..., 2:] > 0, uvw[..., 2:], np.nan)
        return uvw[..., :2] / w

    def lonlat(self, lon, lat, height) -> np.ndarray:
        """Pixels of WGS84 coordinates and heights."""
        return self.xyz(*self._from_lonlat.transform(lon, lat), height)

    def visible(self, x, y, height, surface, transform, clearance: float = 0.0) -> np.ndarray:
        """Whether each point can be seen from the camera, or a surface stands in the way.

        Args:
            x, y, height: Points, as in xyz.
            surface: 2D heights in the same units as height, on a north-up grid.
            transform: Affine transform of that grid.
            clearance: How far the surface may rise above the line of sight and not count.
        """
        surface = np.asarray(surface, dtype=float)
        points = np.stack(np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (x, y, height))), axis=-1)
        camera = -np.linalg.solve(self.matrix[:, :3], self.matrix[:, 3])
        (h, w), inverse = surface.shape, ~transform
        # Beyond the highest point, or the edge of the grid, nothing can be in the way
        reach = np.hypot(w * transform.a, h * transform.e)
        far = np.hypot(*(camera[:2] - points[..., :2]).T).T
        seen = np.ones(points.shape[:-1], dtype=bool)
        for step in np.linspace(0, 1, 2 * max(h, w))[2:]:
            at = points + (camera - points) * np.minimum(step * reach / far, 1)[..., None]
            col, row = inverse * (at[..., 0], at[..., 1])
            col, row = np.floor(col).astype(int), np.floor(row).astype(int)
            on = (col >= 0) & (row >= 0) & (col < w) & (row < h)
            seen[on] &= ~(surface[row[on], col[on]] > at[..., 2][on] + clearance)
        return seen

    def save(self, path):
        Path(path).write_text(json.dumps(
            {"matrix": self.matrix.tolist(), "crs": self.crs, "size": self.size}))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


class OverheadImage(ViewImage):
    """A render_overhead image: maps points to pixels as a MapImage does, but on the ground at its height.

    Attributes:
        heights: 2D heights of the ground, in the terrain's own units.
        transform: Affine transform of that grid.
        The others are a ViewImage's.
    """

    def __init__(self, matrix, crs: str, size, heights, transform):
        super().__init__(matrix, crs, size)
        self.heights, self.transform = np.asarray(heights, np.float32), Affine(*transform[:6])

    @property
    def px_per_unit(self) -> float:
        """Pixels per CRS unit (usually a metre), at height 0 in the middle of the image."""
        rows, cols = self.heights.shape
        x, y = self.transform * (cols / 2, rows / 2)
        step = abs(self.transform.a)
        return float(np.hypot(*(self.xyz(x + step, y, 0) - self.xyz(x, y, 0))) / step)

    def height(self, x, y) -> np.ndarray:
        """Heights of the ground at projected coordinates; beyond the grid, those of its edge."""
        col, row = ~self.transform * (np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        at = np.atleast_1d(row - 0.5), np.atleast_1d(col - 0.5)
        return ndimage.map_coordinates(self.heights, at, order=1, mode="nearest").reshape(np.shape(col))

    def xy(self, x, y) -> np.ndarray:
        """Pixels of projected coordinates on the ground."""
        return self.xyz(x, y, self.height(x, y))

    def lonlat(self, lon, lat) -> np.ndarray:
        """Pixels of WGS84 coordinates on the ground."""
        return self.xy(*self._from_lonlat.transform(lon, lat))

    def cells(self, col, row, transform) -> np.ndarray:
        """Pixels of (fractional) column and row positions on a grid; cell centers are at +0.5."""
        return self.xy(*(transform * (np.asarray(col, dtype=float), np.asarray(row, dtype=float))))

    def save(self, path):
        np.savez_compressed(path, matrix=self.matrix, crs=self.crs, size=self.size, heights=self.heights,
                            transform=self.transform[:6])

    @classmethod
    def load(cls, path):
        with np.load(path) as kept:
            return cls(kept["matrix"], str(kept["crs"]), kept["size"], kept["heights"], kept["transform"])


SENSOR_MM = 36.0  # of the camera, along the longer side of the image
STRAIGHT_DOWN = 89.9  # degrees; nearer to 90, rounding decides which way is up
BLEND_PX = 4      # the farthest that the edge of a render blends into its background


def cut_out(image, threshold: int = 64, trim: float = 1.5, islands: bool = False,
            holes: bool = False):
    """Lift a render_perspective image off its black background, to lay on paper of any color.

    Only pure black that reaches the frame counts as background, with the dim pixels where the
    terrain blends into it, so dark ground and black ink stay solid up to the edge.

    Args:
        image: RGB image of terrain on black.
        threshold: Brightest a pixel of that blend may be in any channel, 0-255.
        trim: Pixels taken off the edge, where the render blends into black.
        islands: Keep every piece of terrain, not only the largest.
        holes: Count pure black that terrain encloses as background too, such as a harbor behind its breakwaters.

    Returns:
        (RGBA image cropped to the terrain with a smooth edge, (left, top) of the crop).
    """
    rgb = np.asarray(image.convert("RGB"))
    light = rgb.max(axis=2)
    black = light == 0 if holes else ~ndimage.binary_fill_holes(light > 0)
    # The mean over several cutoffs, as the noise of an edge about as bright as a single one would nick it
    cutoffs = np.linspace(threshold / 4, threshold, 5)
    alpha = sum(_smooth_inside(light, black, cutoff, trim, islands, holes) for cutoff in cutoffs) / len(cutoffs)
    rows, cols = np.flatnonzero(alpha.any(axis=1)), np.flatnonzero(alpha.any(axis=0))
    if len(rows) == 0:
        raise ValueError(f"Nothing is left after trimming {trim} pixels")
    box = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    rgba = np.dstack([rgb, np.round(255 * alpha).astype(np.uint8)])[box]
    return Image.fromarray(rgba), (int(cols[0]), int(rows[0]))


def _smooth_inside(light, black, cutoff, trim, islands, holes):
    """How much of each pixel is terrain, 0-1, if the blend into black is no brighter than a cutoff."""
    background = ndimage.binary_dilation(black, iterations=BLEND_PX, mask=black | (light <= cutoff))
    ground = ~background if holes else ndimage.binary_fill_holes(~background)
    labels, count = ndimage.label(ground)
    if count == 0:
        raise ValueError("The image is all background")
    if not islands:
        ground = labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])
    # Distance to the background gives an edge one pixel wide, without steps
    inside = ndimage.distance_transform_edt(np.pad(ground, 1))[1:-1, 1:-1]
    smooth = ndimage.gaussian_filter(np.minimum(inside, 6).astype(np.float32), 0.8)
    return np.clip(smooth - trim, 0, 1)


def _world_from_map(terrain, mesh):
    """4x4 matrix from (x, y, height, 1) in the terrain's CRS and units to Blender's world."""
    info = terrain.data_layers["dem"]
    rows, cols = np.asarray(terrain.y_valid), np.asarray(terrain.x_valid)
    pick = np.linspace(0, len(rows) - 1, 400).astype(int)
    x, y = info["transformed_transform"] * (cols[pick] + 0.5, rows[pick] + 0.5)
    here = np.column_stack([x, y, info["transformed_data"][rows[pick], cols[pick]]]).astype(float)
    there = np.array([mesh.matrix_world @ mesh.data.vertices[int(k)].co for k in pick])
    mid, span = here.mean(axis=0), np.abs(here - here.mean(axis=0)).max(axis=0)
    if span.min() == 0:
        raise ValueError("The terrain is flat, so heights cannot be placed")
    design = np.column_stack([(here - mid) / span, np.ones(len(here))])
    fit, *_ = np.linalg.lstsq(design, there, rcond=None)
    worst = np.abs(design @ fit - there).max() / np.ptp(there, axis=0).max()
    if worst > 1e-3:
        raise RuntimeError(f"The mesh is not a scaled copy of the map (off by {worst:.2%})")
    linear = (fit[:3] / span[:, None]).T
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = linear, fit[3] - linear @ mid
    return out


def _light_and_render(path, width, height, samples, use_gpu, sun_elevation, sun_azimuth,
                      sun_intensity, sky_strength):
    setup_hdri_lighting(sun_elevation=sun_elevation, sun_rotation=sun_azimuth,
                        sun_intensity=sun_intensity, sky_strength=sky_strength, air_density=0.3)
    setup_render_settings(use_gpu=use_gpu, samples=samples, use_denoising=True, denoiser="OPENIMAGEDENOISE")
    if render_scene_to_file(output_path=path, width=width, height=height, file_format="PNG",
                            color_mode="RGB", save_blend_file=False) is None:
        raise RuntimeError(f"Rendering {path} failed; see the log")


def terrain_from_grid(dem, transform, crs: str, color_func, layers=None, *, target_vertices: int,
                      elevation_scale: float = 1e-4):
    """Terrain ready to render from a north-up projected grid that needs no reprojection.

    Args:
        dem: Heights in metres.
        color_func: Called with the heights in metres and then each layer, on the mesh's grid;
            returns RGB colors, or RGBA for a glow or see_through.
        layers: {name: array on dem's grid}, passed to color_func in this order.
        elevation_scale: The mesh holds heights times this. It is kept as terrain.elevation_scale,
            so that render_map and render_perspective can take an exaggeration.
    """
    layers = layers or {}
    terrain = Terrain(dem, transform, dem_crs=crs)
    terrain.configure_for_target_vertices(target_vertices, method="average")
    terrain.add_transform(flip_raster(axis="horizontal"))
    terrain.add_transform(scale_elevation(scale_factor=elevation_scale))
    terrain.apply_transforms()
    for name, layer in layers.items():
        terrain.add_data_layer(name, layer, transform, crs=crs, target_layer="dem")
    terrain.set_color_mapping(lambda z, *covers: color_func(z / elevation_scale, *covers),
                              source_layers=["dem", *layers])
    terrain.elevation_scale = elevation_scale
    return terrain


def solid_block(dem, transform, layers=None, *, depth: float, wall_cells: int = 9,
                smooth_cells: float = 2.5):
    """The ground as the top of a solid block: walls go down from its edge to one level base.

    The walls are part of the ground, a few cells wide, so they take its colors and light.

    Args:
        dem: Heights, NaN where there is no ground.
        depth: From the lowest ground to the base, in the heights' units.
        layers: {name: array on dem's grid}, carried along; a wall continues the layer at its top.
        wall_cells: Width of a wall seen from above. The rim is slightly rounded, for a clean edge.
        smooth_cells: How far the outline is smoothed. More takes the ripples of the grid out of a wall that
            runs almost along it, and rounds the corners.

    Returns:
        (dem, transform, layers) with room for the walls. The added layer "wall" is 1 on them and 0 on the ground.
    """
    pad = wall_cells + 4 + round(smooth_cells)
    dem = np.pad(np.asarray(dem, dtype=float), pad, constant_values=np.nan)
    ground = np.isfinite(dem)
    beyond = ndimage.distance_transform_edt(~ground) - ndimage.distance_transform_edt(ground)
    beyond = ndimage.gaussian_filter(beyond, smooth_cells)
    nearest = tuple(ndimage.distance_transform_edt(~ground, return_distances=False, return_indices=True))
    top, base = dem[nearest], np.nanmin(dem) - depth
    down = np.clip(beyond / wall_cells, 0, 1) ** 2
    solid = np.where(beyond <= wall_cells + 1, top + (base - top) * down, np.nan)
    layers = {name: np.pad(layer, pad)[nearest] for name, layer in (layers or {}).items()}
    return solid, transform * Affine.translation(-pad, -pad), layers | {"wall": np.clip(beyond, 0, 1)}


def _height_scale(terrain, exaggeration, scale_factor):
    """The height_scale that draws heights exaggeration times as large as distances."""
    elevation_scale = getattr(terrain, "elevation_scale", None)
    if elevation_scale is None:
        raise ValueError("exaggeration needs a terrain made by terrain_from_grid; pass height_scale instead")
    cell = abs(terrain.data_layers["dem"]["transformed_transform"].a)
    return exaggeration / (cell * scale_factor * elevation_scale)


def render_map(terrain, path, width: int, height: int, *, scale_factor: float = 100.0,
               height_scale: float = 10.0, exaggeration: Optional[float] = None,
               sun_elevation: float = 35.0, sun_azimuth: float = 315.0, sun_intensity: float = 0.14,
               sky_strength: float = 0.25, samples: int = 48, material: str = "eggshell", glow: float = 0.0,
               background: str = "#0B0F17", padding: float = 1.0,
               use_gpu: bool = False, **mesh_options) -> MapImage:
    """Render a terrain from straight above, replacing whatever is in the Blender scene.

    Args:
        terrain: Terrain with its transforms applied and color mapping set.
        path: PNG to write. The MapImage is saved beside it as <name>.map.json.
        width, height: Image size in pixels.
        scale_factor, height_scale: As in Terrain.create_mesh.
        exaggeration: How much taller than true to draw the heights, whatever the mesh's cell
            size. Replaces height_scale; for terrains made by terrain_from_grid.
        sun_azimuth: Degrees clockwise from north that the light comes from.
        samples: Cycles samples per pixel; the result is denoised.
        glow: Light given off where the color function returns alpha 0, as in apply_colormap_material.
        padding: Frame size relative to the terrain; 1 fits it exactly.
        mesh_options: More arguments for Terrain.create_mesh.

    Returns:
        MapImage placing map coordinates in the render.
    """
    path = Path(path)
    if exaggeration is not None:
        height_scale = _height_scale(terrain, exaggeration, scale_factor)
    clear_scene()
    mesh = terrain.create_mesh(scale_factor=scale_factor, height_scale=height_scale, center_model=True,
                               **{"boundary_extension": False, **mesh_options})
    apply_colormap_material(mesh.data.materials[0], terrain_material=material, glow=glow)
    camera = frame_camera_to_objects([mesh], width=width, height=height, padding=padding)
    create_background_plane(camera, [mesh], color=background, flat_color=True)
    _light_and_render(path, width, height, samples, use_gpu, sun_elevation, sun_azimuth,
                      sun_intensity, sky_strength)
    image = MapImage.from_render(terrain, mesh, camera, width, height)
    image.save(path.with_suffix(".map.json"))
    return image


def in_front_of(line, eye, heights, transform, *, width: float, margin: float) -> np.ndarray:
    """Which ground hides a line from an eye, to make it see-through there.

    Args:
        line: (n, 3) points x, y and height, close together, lying on the ground.
        eye: x, y and height of the eye.
        heights: Heights of the ground on a north-up grid, in the units of x and y, as exaggerated as they are drawn.
        width: How far to each side of the line the ground gives way, in radians as the eye sees it.
        margin: How far the ground must rise over a line of sight to hide what lies behind, in the units of x and y.
            It keeps the line from being hidden by the bumps of the ground that it lies on.

    Returns:
        Array on the grid: 1 in front of the hidden parts of the line, falling to 0 at the width from them.
    """
    line, eye = np.asarray(line, dtype=float), np.asarray(eye, dtype=float)
    clear = np.zeros(heights.shape)
    away = line - eye
    far = np.linalg.norm(away, axis=1)
    share = np.linspace(1, 0, 2 * max(heights.shape))[1:-1]           # of the way from the eye, from the line inward
    col, row = ~transform * tuple(eye[axis] + np.outer(away[:, axis], share) for axis in (0, 1))
    col, row = np.floor(col).astype(int), np.floor(row).astype(int)
    on = (row >= 0) & (col >= 0) & (row < heights.shape[0]) & (col < heights.shape[1])
    under = np.zeros(on.shape, dtype=bool)
    under[on] = heights[row[on], col[on]] > (eye[2] + np.outer(away[:, 2], share))[on] + margin
    hidden = under.any(axis=1)
    if not hidden.any():
        return clear
    away, far = away[hidden], far[hidden]
    back = far * share[under[hidden].argmax(axis=1)]                  # to the far side of what hides each point
    row, col = np.nonzero(np.isfinite(heights))
    ground = np.column_stack([*(transform * (col + .5, row + .5)), heights[row, col]]) - eye
    reach = np.linalg.norm(ground, axis=1)
    beside, nearest = cKDTree(away / far[:, None]).query(ground / reach[:, None], distance_upper_bound=width,
                                                         workers=-1)
    near = np.flatnonzero(np.isfinite(beside))
    near = near[reach[near] < back[nearest[near]] + (far * width)[nearest[near]]]
    clear[row[near], col[near]] = 1 - beside[near] / width
    return clear


def render_perspective(terrain, path, width: int, height: int, *, look_at, heading: float = 0.0,
                       pitch: float = 35.0, roll: float = 0.0, distance: float, focal_length: float = 50.0,
                       scale_factor: float = 100.0, height_scale: float = 10.0,
                       exaggeration: Optional[float] = None,
                       sun_elevation: float = 35.0, sun_azimuth: float = 315.0, sun_intensity: float = 0.14,
                       sky_strength: float = 0.25, samples: int = 48, material: str = "eggshell", glow: float = 0.0,
                       use_gpu: bool = False, water: Optional[ClearWater] = None, see_through: bool = False,
                       **mesh_options) -> ViewImage:
    """Render a perspective view across a terrain, replacing whatever is in the Blender scene.

    Nothing is drawn behind the terrain, so the background is black.

    Args:
        terrain: Terrain with its transforms applied and color mapping set.
        path: PNG to write. The ViewImage is saved beside it as <name>.view.json.
        look_at: (x, y) in the terrain's CRS, at height 0, that lands in the image center. Or (x, y, height), with
            the height as drawn: exaggerated, and in CRS units.
        heading: Compass direction the camera faces, in degrees (90 looks east).
        pitch: Degrees the camera looks below the horizon; negative to look up at a height.
        roll: Degrees the camera is turned clockwise about its line of sight.
        distance: From the camera to look_at, in CRS units (usually metres).
        water: Clear water to lay over the ground, from fill_river; for terrains made by terrain_from_grid.
        see_through: The camera sees through the terrain where the color function returns alpha 0; see in_front_of.
        Other arguments are as in render_map.

    Returns:
        ViewImage placing map coordinates and heights in the render.
    """
    path = Path(path)
    if exaggeration is not None:
        height_scale = _height_scale(terrain, exaggeration, scale_factor)
    clear_scene()
    mesh = terrain.create_mesh(scale_factor=scale_factor, height_scale=height_scale, center_model=True,
                               **{"boundary_extension": False, **mesh_options})
    apply_colormap_material(mesh.data.materials[0], terrain_material=material, glow=glow, see_through=see_through)
    world = _world_from_map(terrain, mesh)
    if water is not None:
        lay_water(water, world, terrain.elevation_scale)
    x, y, *drawn_height = look_at
    h, p = np.radians([heading, pitch])
    facing = world[:3, :2] @ [np.sin(h), np.cos(h)]
    scale = np.linalg.norm(facing)
    facing = facing / scale * np.cos(p) - np.array([0, 0, np.sin(p)])
    target = (world @ [x, y, 0, 1])[:3] + [0, 0, sum(drawn_height) * scale]
    eye = target - facing * distance * scale
    turn = Quaternion((0, 0, 1), -np.radians(roll))
    camera = setup_camera((look_rotation(eye, target) @ turn).to_euler(), eye, 1.0, focal_length=focal_length)
    _light_and_render(path, width, height, samples, use_gpu, sun_elevation, sun_azimuth,
                      sun_intensity, sky_strength)
    bpy.context.view_layer.update()
    clip = np.array(camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=width, y=height)
                    @ camera.matrix_world.inverted()) @ world
    to_px = np.array([[width / 2, 0, 0, width / 2], [0, -height / 2, 0, height / 2], [0, 0, 0, 1]])
    image = ViewImage(to_px @ clip, str(terrain.data_layers["dem"]["transformed_crs"]), (width, height))
    image.save(path.with_suffix(".view.json"))
    return image


def render_overhead(terrain, path, width: int, *, exaggeration: float, distance: float = 1.5,
                    tilt: float = 0.0, padding: float = 1.01, **options) -> OverheadImage:
    """Render a terrain from a camera straight above its middle, so that high ground leans outward.

    The image is as tall as the terrain needs, with what leans past its edges. Nothing is drawn behind the
    terrain; cut_out lifts it off its black background.

    Args:
        terrain: Terrain made by terrain_from_grid. Where its heights are NaN there is no ground.
        path: PNG to write. The OverheadImage is saved beside it as <name>.overhead.npz, and a ViewImage as
            render_perspective saves it.
        width: Image width in pixels.
        exaggeration: How much taller than true to draw the heights.
        distance: From the camera to height 0, in lengths of the terrain's longer side. The nearer, the more
            the heights lean.
        tilt: Degrees the camera leans over to the right of the terrain, or to the left if negative, with north
            still up the page. A solid_block then shows the wall on that side.
        padding: Frame size relative to the terrain.
        options: Others of render_perspective, such as samples and the light.
    """
    path = Path(path)
    dem, transform = (terrain.data_layers["dem"][f"transformed_{part}"] for part in ("data", "transform"))
    rows, cols = np.nonzero(np.isfinite(dem))
    x, y = transform * (cols + 0.5, rows + 0.5)
    z = dem[rows, cols] * exaggeration / terrain.elevation_scale
    lean = np.radians(tilt)
    # The point at height 0 behind the middle of the terrain
    look_at = (x.min() + x.max() - np.tan(lean) * (z.min() + z.max())) / 2, (y.min() + y.max()) / 2
    x, y = x - look_at[0], y - look_at[1]
    away = distance * max(np.ptp(x), np.ptp(y))
    ahead = away - x * np.sin(lean) - z * np.cos(lean)
    if ahead.min() <= 0:
        raise ValueError(f"The camera, {away:.0f} up, is not above the highest ground; use more distance")
    across, down = (padding * np.max(np.abs(at) / ahead) for at in (x * np.cos(lean) - z * np.sin(lean), y))
    height = round(width * down / across)
    side = np.sign(tilt)
    view = render_perspective(terrain, path, width, height, look_at=look_at, heading=-90 * side, roll=90 * side,
                              pitch=min(90 - abs(tilt), STRAIGHT_DOWN), distance=away,
                              focal_length=SENSOR_MM / 2 / max(across, down), exaggeration=exaggeration, **options)
    known = ndimage.distance_transform_edt(np.isnan(dem), return_distances=False, return_indices=True)
    image = OverheadImage(view.matrix, view.crs, view.size, dem[tuple(known)], transform)
    image.save(path.with_suffix(".overhead.npz"))
    return image

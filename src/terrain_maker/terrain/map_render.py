"""
Map renders, and where any point on the ground lands in the image.

render_map looks straight down (one terrain, orthographic camera, sky and sun, flat background)
and returns a MapImage. render_perspective looks across the terrain in perspective and returns a
ViewImage. Both place labels and lines drawn on top of the render.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from PIL import Image
from pyproj import Transformer
from scipy import ndimage

from terrain_maker.terrain.core import Terrain, flip_raster, scale_elevation
from terrain_maker.terrain.materials import apply_clear_resin, apply_colormap_material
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


BLEND_PX = 4      # the farthest that the edge of a render blends into its background


def cut_out(image, threshold: int = 64, trim: float = 1.5):
    """Lift a render_perspective image off its black background, to lay on paper of any color.

    Only pure black that reaches the frame counts as background, with the dim pixels where the
    terrain blends into it, so dark ground and black ink stay solid up to the edge.

    Args:
        image: RGB image of terrain on black.
        threshold: Brightest a pixel of that blend may be in any channel, 0-255.
        trim: Pixels taken off the edge, where the render blends into black.

    Returns:
        (RGBA image cropped to the terrain with a smooth edge, (left, top) of the crop).
    """
    rgb = np.asarray(image.convert("RGB"))
    light = rgb.max(axis=2)
    background = ~ndimage.binary_fill_holes(light > 0)
    background = ndimage.binary_dilation(background, iterations=BLEND_PX, mask=background | (light <= threshold))
    ground = ndimage.binary_fill_holes(~background)
    labels, count = ndimage.label(ground)
    if count == 0:
        raise ValueError("The image is all background")
    ground = labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])
    # Distance to the background gives an edge one pixel wide, without steps
    inside = ndimage.distance_transform_edt(np.pad(ground, 1))[1:-1, 1:-1]
    smooth = ndimage.gaussian_filter(np.minimum(inside, 6).astype(np.float32), 0.8)
    alpha = np.clip(smooth - trim, 0, 1)
    rows, cols = np.flatnonzero(alpha.any(axis=1)), np.flatnonzero(alpha.any(axis=0))
    if len(rows) == 0:
        raise ValueError(f"Nothing is left after trimming {trim} pixels")
    box = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    rgba = np.dstack([rgb, np.round(255 * alpha).astype(np.uint8)])[box]
    return Image.fromarray(rgba), (int(cols[0]), int(rows[0]))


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


RESIN_INSET, GLOSS = 0.003, 1.0      # the rim left dry, in widths of the block; and the brightness of the reflection


def _pour_resin(mesh, top, eye):
    """Clear resin over the low ground of a block, up to a height, and a soft box of light that shines in it."""
    corners = np.array([mesh.matrix_world @ Vector(corner) for corner in mesh.bound_box])
    low, high = corners.min(axis=0), corners.max(axis=0)
    if not low[2] < top < high[2]:
        raise ValueError(f"Resin up to {top:.3g} would not lie between the block's foot and top "
                         f"({low[2]:.3g} to {high[2]:.3g})")
    middle, size = (low + high) / 2, high - low
    bpy.ops.mesh.primitive_cube_add(size=1, location=[*middle[:2], (low[2] + top) / 2])
    box = bpy.context.object
    box.name = "Resin"
    box.scale = [*(size[:2] - 2 * RESIN_INSET * size[0]), top - low[2]]
    box.data.materials.append(bpy.data.materials.new("Resin"))
    apply_clear_resin(box.data.materials[0])

    # Where an eye on the deepest part of the resin sees the sky mirrored
    points = np.empty(3 * len(mesh.data.vertices), dtype=np.float32)
    mesh.data.vertices.foreach_get("co", points)
    points = points.reshape(-1, 3) @ np.array(mesh.matrix_world)[:3, :3].T + np.array(mesh.matrix_world)[:3, 3]
    deepest = np.array([*np.average(points[:, :2], axis=0, weights=np.clip(top - points[:, 2], 0, None)), top])
    mirrored = (deepest - eye) / np.linalg.norm(deepest - eye) * [1, 1, -1]
    away = 2.5 * size[0]
    spot = deepest + mirrored * away
    lamp = bpy.data.lights.new("Softbox", "AREA")
    lamp.shape, lamp.size, lamp.size_y = "RECTANGLE", 0.10 * away, 1.6 * away
    lamp.energy = GLOSS * np.pi * lamp.size * lamp.size_y
    softbox = bpy.data.objects.new("Softbox", lamp)
    softbox.matrix_world = look_rotation(spot, deepest).to_matrix().to_4x4()
    softbox.location = spot
    softbox.rotation_euler.rotate_axis("Z", np.radians(24))
    softbox.visible_camera = softbox.visible_diffuse = softbox.visible_transmission = False
    bpy.context.collection.objects.link(softbox)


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
            returns RGB colors.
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
               sky_strength: float = 0.25, samples: int = 48, material: str = "eggshell",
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
    apply_colormap_material(mesh.data.materials[0], terrain_material=material)
    camera = frame_camera_to_objects([mesh], width=width, height=height, padding=padding)
    create_background_plane(camera, [mesh], color=background, flat_color=True)
    _light_and_render(path, width, height, samples, use_gpu, sun_elevation, sun_azimuth,
                      sun_intensity, sky_strength)
    image = MapImage.from_render(terrain, mesh, camera, width, height)
    image.save(path.with_suffix(".map.json"))
    return image


def render_perspective(terrain, path, width: int, height: int, *, look_at, heading: float = 0.0,
                       pitch: float = 35.0, distance: float, focal_length: float = 50.0,
                       scale_factor: float = 100.0, height_scale: float = 10.0,
                       exaggeration: Optional[float] = None,
                       sun_elevation: float = 35.0, sun_azimuth: float = 315.0, sun_intensity: float = 0.14,
                       sky_strength: float = 0.25, samples: int = 48, material: str = "eggshell",
                       use_gpu: bool = False, resin_level: Optional[float] = None, **mesh_options) -> ViewImage:
    """Render a perspective view across a terrain, replacing whatever is in the Blender scene.

    Nothing is drawn behind the terrain, so the background is black.

    Args:
        terrain: Terrain with its transforms applied and color mapping set.
        path: PNG to write. The ViewImage is saved beside it as <name>.view.json.
        look_at: (x, y) in the terrain's CRS, at height 0, that lands in the image center.
        heading: Compass direction the camera faces, in degrees (90 looks east).
        pitch: Degrees the camera looks below the horizon.
        distance: From the camera to look_at, in CRS units (usually metres).
        resin_level: Height, in the terrain's units, to fill the block to with clear resin: 0 for a sea.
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
    apply_colormap_material(mesh.data.materials[0], terrain_material=material)
    world = _world_from_map(terrain, mesh)
    target = (world @ [*look_at, 0, 1])[:3]
    h, p = np.radians([heading, pitch])
    facing = world[:3, :2] @ [np.sin(h), np.cos(h)]
    scale = np.linalg.norm(facing)
    facing = facing / scale * np.cos(p) - np.array([0, 0, np.sin(p)])
    eye = target - facing * distance * scale
    if resin_level is not None:
        _pour_resin(mesh, (world @ [*look_at, resin_level, 1])[2], eye)
    camera = setup_camera(look_rotation(eye, target).to_euler(), eye, 1.0, focal_length=focal_length)
    _light_and_render(path, width, height, samples, use_gpu, sun_elevation, sun_azimuth,
                      sun_intensity, sky_strength)
    bpy.context.view_layer.update()
    clip = np.array(camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=width, y=height)
                    @ camera.matrix_world.inverted()) @ world
    to_px = np.array([[width / 2, 0, 0, width / 2], [0, -height / 2, 0, height / 2], [0, 0, 0, 1]])
    image = ViewImage(to_px @ clip, str(terrain.data_layers["dem"]["transformed_crs"]), (width, height))
    image.save(path.with_suffix(".view.json"))
    return image

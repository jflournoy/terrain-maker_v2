"""
Straight-down map renders, and where any point on the ground lands in the image.

render_map wraps the usual scene (one terrain, orthographic camera overhead, sky and sun, flat
background) and returns a MapImage, which places labels and lines drawn on top of the render.
"""

import json
import logging
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from pyproj import Transformer

from terrain_maker.terrain.materials import apply_colormap_material
from terrain_maker.terrain.rendering import render_scene_to_file, setup_render_settings
from terrain_maker.terrain.scene_setup import (
    clear_scene, create_background_plane, frame_camera_to_objects, setup_hdri_lighting)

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


def render_map(terrain, path, width: int, height: int, *, scale_factor: float = 100.0,
               height_scale: float = 10.0, sun_elevation: float = 35.0, sun_azimuth: float = 315.0,
               sun_intensity: float = 0.14, sky_strength: float = 0.25, samples: int = 48,
               material: str = "eggshell", background: str = "#0B0F17", padding: float = 1.0,
               use_gpu: bool = False, **mesh_options) -> MapImage:
    """Render a terrain from straight above, replacing whatever is in the Blender scene.

    Args:
        terrain: Terrain with its transforms applied and color mapping set.
        path: PNG to write. The MapImage is saved beside it as <name>.map.json.
        width, height: Image size in pixels.
        scale_factor, height_scale: As in Terrain.create_mesh.
        sun_azimuth: Degrees clockwise from north that the light comes from.
        samples: Cycles samples per pixel; the result is denoised.
        padding: Frame size relative to the terrain; 1 fits it exactly.
        mesh_options: More arguments for Terrain.create_mesh.

    Returns:
        MapImage placing map coordinates in the render.
    """
    path = Path(path)
    clear_scene()
    mesh = terrain.create_mesh(scale_factor=scale_factor, height_scale=height_scale, center_model=True,
                               **{"boundary_extension": False, **mesh_options})
    apply_colormap_material(mesh.data.materials[0], terrain_material=material)
    camera = frame_camera_to_objects([mesh], width=width, height=height, padding=padding)
    create_background_plane(camera, [mesh], color=background, flat_color=True)
    setup_hdri_lighting(sun_elevation=sun_elevation, sun_rotation=sun_azimuth,
                        sun_intensity=sun_intensity, sky_strength=sky_strength, air_density=0.3)
    setup_render_settings(use_gpu=use_gpu, samples=samples, use_denoising=True, denoiser="OPENIMAGEDENOISE")
    if render_scene_to_file(output_path=path, width=width, height=height, file_format="PNG",
                            color_mode="RGB", save_blend_file=False) is None:
        raise RuntimeError(f"Rendering {path} failed; see the log")
    image = MapImage.from_render(terrain, mesh, camera, width, height)
    image.save(path.with_suffix(".map.json"))
    return image

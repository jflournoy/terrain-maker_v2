"""
Water body detection and identification from elevation data.

Provides functions to identify water bodies from DEM data using slope analysis.
Water is characterized by flat surfaces (low slope), while terrain typically has
higher slope values.
"""

import numpy as np
from scipy import ndimage
from scipy.ndimage import generic_filter
import logging

from terrain_maker.terrain._memory import EDT_DISTANCES, check_memory

logger = logging.getLogger(__name__)


def identify_water_by_slope(dem_data, slope_threshold=0.1, fill_holes=True):
    """
    Identify water bodies by detecting flat areas (low slope).

    Water bodies typically have very flat surfaces with near-zero slope.
    This function calculates local slope using Horn's method and identifies pixels
    below the threshold as potential water. Optionally applies morphological
    operations to fill small gaps and smooth the water mask.

    Args:
        dem_data (np.ndarray): Digital elevation model as 2D array (height values)
        slope_threshold (float): Maximum slope magnitude to classify as water.
                               Default: 0.1 (very flat surfaces)
                               Typical range: 0.05 to 0.5 depending on DEM resolution
                               Values are gradient magnitude from Horn's method
        fill_holes (bool): Apply morphological operations to fill small gaps
                          in water mask and smooth boundaries. Default: True

    Returns:
        np.ndarray: Boolean mask (dtype=bool) where True = water, False = land.
                   Same shape as dem_data.

    Raises:
        ValueError: If dem_data is not 2D or slope_threshold is negative

    Examples:
        >>> dem = np.array([[100, 100, 110], [100, 100, 110], [110, 110, 120]])
        >>> water_mask = identify_water_by_slope(dem, slope_threshold=0.1)
        >>> water_mask.dtype
        dtype('bool')
        >>> water_mask.shape
        (3, 3)
    """
    if dem_data.ndim != 2:
        raise ValueError(f"DEM data must be 2D, got shape {dem_data.shape}")

    if slope_threshold < 0:
        raise ValueError(f"slope_threshold must be non-negative, got {slope_threshold}")

    logger.info(f"Identifying water by slope (threshold: {slope_threshold})")

    # Create a working copy, handling NaN values
    dem_work = np.array(dem_data, dtype=np.float32)
    has_nan = np.isnan(dem_work)
    nan_count = np.sum(has_nan)

    if nan_count > 0:
        logger.debug(f"Found {nan_count} NaN values in DEM, will handle separately")

    # Calculate slope magnitude using Sobel operators
    # Slope is the gradient magnitude (rise over run in degrees)
    slope_mask = _calculate_slope(dem_work)

    # Identify flat areas as water
    water_mask = slope_mask < slope_threshold

    # Handle NaN values - mark them as not-water to preserve them
    if nan_count > 0:
        water_mask[has_nan] = False

    # Optionally smooth the mask
    if fill_holes:
        water_mask = _smooth_water_mask(water_mask)
        logger.debug("Applied morphological operations to smooth water mask")

    logger.info(f"Water detection complete: {np.sum(water_mask)} water pixels identified")

    return water_mask.astype(np.bool_)


def _calculate_slope(dem_data):
    """
    Calculate slope magnitude using Horn's method (GPU-accelerated).

    Uses Horn's method with proper convolution kernels for more accurate slope
    computation on downsampled DEM data. This is more robust than Sobel for
    terrain slope analysis.

    Uses PyTorch GPU acceleration when available (7x speedup on CUDA).

    Args:
        dem_data (np.ndarray): 2D elevation data

    Returns:
        np.ndarray: Slope magnitude (gradient magnitude), same shape as input
    """
    from terrain_maker.terrain.gpu_ops import gpu_horn_slope

    return gpu_horn_slope(dem_data)


def _smooth_water_mask(water_mask, structure_size=3):
    """
    Smooth water mask using morphological operations.

    Applies closing (dilation then erosion) to fill small holes within water
    bodies and smooth boundaries. Preserves water regions while removing noise.

    Args:
        water_mask (np.ndarray): Boolean water mask
        structure_size (int): Size of morphological structuring element

    Returns:
        np.ndarray: Smoothed boolean water mask
    """
    # Create structuring element for morphological operations
    structure = ndimage.generate_binary_structure(2, 2)

    # Apply closing: dilation followed by erosion
    # This fills small holes within water bodies and smooths boundaries
    # while preserving the overall water extent
    smoothed = ndimage.binary_closing(water_mask, structure=structure, iterations=1)

    return smoothed


def toward_middle(water_mask, full_width):
    """How far each cell is from the shore of its own lake: 0 at the shore, rising smoothly to its middle.

    It shades lakes of unknown depth. The middle of a lake full_width cells across, or wider, is 1; that of
    a narrower one is less, in proportion, so that ponds and inlets stay pale.

    Args:
        water_mask: Boolean (H, W) grid, True = water.
        full_width: Width in cells of the narrowest lake whose middle is 1.

    Returns:
        (H, W) float32 array, 0 on land.
    """
    if full_width <= 0:
        raise ValueError(f"full_width must be positive, not {full_width}")
    water_mask = np.asarray(water_mask, bool)
    check_memory(water_mask.size, EDT_DISTANCES, "Lake shading")
    numbers, count = ndimage.label(water_mask, np.ones((3, 3)))
    if count == 0:
        return np.zeros(water_mask.shape, np.float32)
    # Beyond the grid's edge the lake may go on, so that edge is no shore
    away = ndimage.distance_transform_edt(water_mask).astype(np.float32)
    widest = np.append(1, ndimage.maximum(away, numbers, np.arange(1, count + 1))).astype(np.float32)[numbers]
    part = away / widest
    return np.where(water_mask, part * (2 - part) * np.minimum(1, 2 * widest / full_width), 0).astype(np.float32)


def shoreline_water_colors(water_mask, y_valid, x_valid, shoreline_width=12):
    """Vertex colors for water in a cartographic shoreline-vignette style.

    Water within shoreline_width pixels of the shore ramps from light to deep blue;
    interior water is uniformly deep blue.

    Args:
        water_mask: Boolean (H, W) grid, True = water.
        y_valid, x_valid: Grid (row, col) of each surface vertex.
        shoreline_width: Width in pixels of the gradient band.

    Returns:
        (vertex_indices, rgb): indices of water vertices and their uint8 RGB colors.
    """
    edge_color = np.array([25, 85, 125], dtype=np.float32)  # light blue (shore)
    center_color = np.array([15, 50, 85], dtype=np.float32)  # deep blue (interior)

    check_memory(water_mask.size, EDT_DISTANCES, "Shoreline water gradient")
    water_distances = ndimage.distance_transform_edt(water_mask)
    vertex_indices = np.where(water_mask[y_valid, x_valid])[0]
    distances = water_distances[y_valid[vertex_indices], x_valid[vertex_indices]]

    # t: 0 at the shore (light), 1 in the interior (dark); sqrt softens the ramp
    t = np.ones_like(distances)
    in_band = distances < shoreline_width
    t[in_band] = distances[in_band] / shoreline_width
    t = np.power(t, 0.5)[:, np.newaxis]
    return vertex_indices, (edge_color * (1 - t) + center_color * t).astype(np.uint8)

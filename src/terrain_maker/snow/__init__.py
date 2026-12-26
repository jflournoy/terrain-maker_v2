"""
Snow data processing and analysis.

This module provides utilities for working with snow data:
- SNODAS data loading and processing
- Snow statistics computation
- Slope statistics for snow analysis
- Days with snow back to 1980, from the National Water Model
"""

from .snodas import (
    batch_process_snodas_data,
    calculate_snow_statistics,
    load_snodas_stats,
)
from .water_model import snow_days

__all__ = [
    "batch_process_snodas_data",
    "calculate_snow_statistics",
    "load_snodas_stats",
    "snow_days",
]

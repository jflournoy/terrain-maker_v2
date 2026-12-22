"""
Peak flood flow in ungaged streams, from published regional regressions.

The equations have the form Q = K * A^a * P^b, with Q in cubic feet per second, A the drainage
area in square miles and P the basin's mean annual precipitation in inches. They describe
natural basins: no dams, storm drains or paving. They are rough, more so in deserts; see
PeakFlowRegion.error_factor.

Source for the California regions: Gotvald, A.J., Barth, N.A., Veilleux, A.G., and Parrett, C.,
2012, Methods for determining magnitude and frequency of floods in California, based on data
through water year 2006: USGS SIR 2012-5113, tables 5, 6 and 9, doi:10.3133/sir20125113.
"""

from typing import Mapping, NamedTuple, Optional, Tuple

import numpy as np

KM2_PER_MI2 = 2.589988110336
MM_PER_INCH = 25.4
M3_PER_FT3 = 0.028316846592


class PeakFlowRegion(NamedTuple):
    """Regression equations for one hydrologic region.

    equations: {return period in years: (K, a, b)}.
    sep_log10: {return period: standard error of prediction in log10 units}.
    area_mi2: Range of drainage areas the equations were fitted on.
    precip_in: The same for mean annual precipitation; None if it is not used.
    """

    name: str
    equations: Mapping[int, Tuple[float, float, float]]
    sep_log10: Mapping[int, float]
    area_mi2: Tuple[float, float]
    precip_in: Optional[Tuple[float, float]]

    def error_factor(self, years: int) -> float:
        """Multiply and divide a flow by this for a range that holds the true value about two
        times in three."""
        return 10 ** self.sep_log10[years]


CALIFORNIA_SOUTH_COAST = PeakFlowRegion(
    "California South Coast",
    {2: (3.60, 0.672, 0.753), 5: (7.43, 0.739, 0.872), 10: (6.56, 0.783, 1.07),
     25: (4.71, 0.832, 1.32), 50: (3.84, 0.864, 1.47), 100: (3.28, 0.891, 1.59),
     200: (2.84, 0.915, 1.70), 500: (2.31, 0.943, 1.83)},
    {2: 0.4408, 5: 0.3147, 10: 0.2545, 25: 0.2106, 50: 0.1963, 100: 0.1948, 200: 0.1966, 500: 0.2125},
    (0.04, 850.0), (10.0, 45.0))

CALIFORNIA_DESERT = PeakFlowRegion(
    "California Desert",
    {2: (10.3, 0.506, 0.0), 5: (60.0, 0.506, 0.0), 10: (151.0, 0.506, 0.0), 25: (403.0, 0.506, 0.0),
     50: (760.0, 0.506, 0.0), 100: (1350.0, 0.506, 0.0), 200: (2270.0, 0.506, 0.0),
     500: (4280.0, 0.506, 0.0)},
    {2: 0.5697, 5: 0.5844, 10: 0.6092, 25: 0.6569, 50: 0.7030, 100: 0.7562, 200: 0.8156, 500: 0.9014},
    (0.04, 173.0), None)


def peak_flow(area_km2, years: int, region: PeakFlowRegion, precip_mm=None) -> np.ndarray:
    """Peak flow in m3/s that is reached or passed about once in `years` years on average.

    Args:
        area_km2: Drainage area above each point (upstream_total with cell areas).
        years: One of the region's return periods.
        region: E.g. CALIFORNIA_SOUTH_COAST.
        precip_mm: Mean annual precipitation averaged over each point's basin, not at the
            point: upstream_total(tree, precip * cell_area) / area. Required if the region uses it.
    """
    if years not in region.equations:
        raise ValueError(f"{region.name} has no {years}-year equation; choose from {sorted(region.equations)}")
    k, a, b = region.equations[years]
    q = k * (np.asarray(area_km2, dtype=float) / KM2_PER_MI2) ** a
    if b:
        if precip_mm is None:
            raise ValueError(f"{region.name} needs precip_mm")
        q = q * (np.asarray(precip_mm, dtype=float) / MM_PER_INCH) ** b
    return q * M3_PER_FT3


def within_range(area_km2, region: PeakFlowRegion, precip_mm=None) -> np.ndarray:
    """Where the inputs lie inside the data the region's equations were fitted on."""
    area = np.asarray(area_km2, dtype=float) / KM2_PER_MI2
    ok = (area >= region.area_mi2[0]) & (area <= region.area_mi2[1])
    if region.precip_in is not None:
        if precip_mm is None:
            raise ValueError(f"{region.name} needs precip_mm")
        rain = np.asarray(precip_mm, dtype=float) / MM_PER_INCH
        ok = ok & (rain >= region.precip_in[0]) & (rain <= region.precip_in[1])
    return ok

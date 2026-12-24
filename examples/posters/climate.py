"""Sea level, carbon dioxide and warming: 3.3 million years of record, and what is projected for San Diego."""

import csv

import numpy as np

from region import DATA
from terrain_maker.terrain.data_loading import download_file

# Global mean sea level (m relative to present) by age (thousand years before present).
# Approximate, after Lambeck et al. 2014 and Fairbanks 1989; includes the abrupt
# Meltwater Pulse 1A rise near 14.5 ka.
SEA_LEVEL_CURVE = [
    (21.0, -134.0), (20.0, -132.0), (19.0, -128.0), (18.0, -122.0), (17.0, -118.0),
    (16.0, -110.0), (15.0, -100.0), (14.7, -96.0), (14.3, -78.0), (13.5, -70.0),
    (12.5, -62.0), (11.7, -58.0), (11.0, -50.0), (10.0, -38.0), (9.0, -24.0),
    (8.0, -14.0), (7.0, -6.0), (6.0, -3.0), (4.0, -1.5), (2.0, -0.5), (0.0, 0.0),
]
ICE_AGE_SEA_M = min(level for _, level in SEA_LEVEL_CURVE)

# Heights are NAVD88, whose zero is not the sea: mean sea level at the San Diego tide gauge
# (NOAA 9410170) is 0.896 m above MLLW and NAVD88 zero is 0.132 m above it.
MEAN_SEA_NAVD88_M = 0.764

# CO2 in the air, ppm, by thousands of years ago. Ice-core means within 250 years of each
# millennium: Bereiter et al. 2015 (doi:10.1002/2014GL061957), as compiled at
# github.com/datasets/co2-ice-cores. Then ~1750 from the same record.
CO2_CURVE = [
    (21.0, 190.5), (20.0, 193.5), (19.0, 190.7), (18.0, 188.8), (17.0, 202.4), (16.0, 223.7),
    (15.0, 228.7), (14.0, 238.2), (13.0, 239.2), (12.0, 253.3), (11.0, 265.5), (10.0, 264.0),
    (9.0, 260.3), (8.0, 259.7), (7.0, 260.6), (6.0, 264.9), (5.0, 270.0), (4.0, 273.0),
    (3.0, 275.2), (2.0, 277.5), (1.0, 280.7), (0.28, 277.0),
]
CO2_NOW = {"ppm": 427, "year": 2025}   # NOAA GML, Mauna Loa annual mean

# Sea level at the San Diego tide gauge (PSMSL 158), m above 1995-2014, every ten years from
# 2020: median and likely range, with the scenario's CO2. From the IPCC AR6 projections
# (Garner et al. 2021, doi:10.5281/zenodo.5914709), full samples at
# gs://ar6-lsl-simulations-public-standard. Median: mean of the medium-confidence workflows'
# medians; range: their widest 17th-83rd percentiles. "Ice sheets fail fast" is the 83rd
# percentile with the low-confidence ice-sheet workflows included, which IPCC says cannot be
# ruled out. CO2: Meinshausen et al. 2020, as shipped with the FaIR 1.6.4 climate model.
FUTURE_YEARS = list(range(2020, 2151, 10))
VERY_HIGH_PPM = [415, 452, 500, 563, 643, 744, 864, 998, 1135, 1269, 1398, 1519, 1632, 1737]
SAN_DIEGO_FUTURE = [
    {"name": "Low", "ssp": "SSP1-2.6",
     "ppm": [414, 440, 458, 469, 474, 473, 467, 457, 446, 436, 428, 422, 416, 411],
     "m": [.06, .10, .15, .20, .24, .30, .35, .40, .45, .51, .55, .60, .65, .70],
     "low": [.03, .07, .11, .15, .18, .21, .25, .28, .31, .33, .36, .39, .41, .43],
     "high": [.09, .14, .20, .27, .34, .42, .50, .59, .68, .76, .84, .93, 1.01, 1.09]},
    {"name": "Middle", "ssp": "SSP2-4.5",
     "ppm": [414, 444, 475, 507, 537, 564, 585, 598, 603, 606, 610, 615, 621, 626],
     "m": [.06, .10, .15, .21, .26, .32, .40, .47, .54, .61, .69, .76, .82, .89],
     "low": [.03, .07, .12, .15, .20, .24, .29, .34, .37, .42, .46, .50, .54, .58],
     "high": [.09, .14, .20, .28, .36, .45, .56, .68, .80, .91, 1.03, 1.14, 1.25, 1.37]},
    {"name": "Very high", "ssp": "SSP5-8.5", "ppm": VERY_HIGH_PPM,
     "m": [.06, .11, .16, .23, .30, .39, .49, .61, .73, .83, .95, 1.06, 1.18, 1.28],
     "low": [.04, .08, .13, .17, .23, .29, .36, .43, .50, .58, .65, .73, .80, .86],
     "high": [.09, .14, .22, .31, .41, .54, .68, .85, 1.04, 1.23, 1.41, 1.59, 1.76, 1.93]},
    {"name": "Ice sheets fail fast", "ssp": "SSP5-8.5, low confidence", "ppm": VERY_HIGH_PPM,
     "m": [.09, .16, .27, .41, .58, .80, 1.04, 1.32, 1.62, 1.92, 2.27, 3.07, 4.16, 5.34]},
]
# Average daily higher high tide above mean sea level at San Diego (NOAA 9410170)
HIGH_TIDE_M = 1.745 - 0.896
# The long records. Nothing in them is adjusted: each is used where it is the best there is, and
# the two of sea level are joined where they agree within a metre.
NOAA = "https://www.ncei.noaa.gov/pub/data/paleo/contributions_by_author"
LONG_RECORDS = {
    # Seven reconstructions from ocean sediment: Spratt & Lisiecki 2016, doi:10.5194/cp-12-1079-2016
    "sea_430_ka.txt": f"{NOAA}/spratt2016/spratt2016.txt",
    # From oxygen isotopes in sediment: Rohling et al. 2021, doi:10.1126/sciadv.abf5326
    "sea_5300_ka.txt": f"{NOAA}/rohling2021/rohling2021-lr-main.txt",
    # Measured in ice: Bereiter et al. 2015, doi:10.1002/2014GL061957
    "co2_ice.csv": "https://raw.githubusercontent.com/datasets/co2-ice-cores/main/data/co2-ice-core.csv",
    # From a model of ice and climate: Berends et al. 2021, doi:10.5194/cp-17-361-2021 (CC BY 4.0)
    "co2_model.dat": ("https://zenodo.org/api/records/3793592/files/"
                      "Berends_etal_2020_CP_supplement.dat/content")}
SEDIMENT_FROM_KA, ISOTOPES_FROM_KA = 24, 69
# Mid-Pliocene Warm Period, 3.3-3.0 million years ago (IPCC AR6 WGI Ch. 2)
PLIOCENE = {"ppm_low": 360, "ppm_high": 420, "low": 5.0, "high": 25.0}

# One entry per row of SAN_DIEGO_FUTURE. Warming in 2081-2100 over 1850-1900 (best, very likely
# range) and sea level after 2,000 years: IPCC AR6 WGI, SPM.1 and B.5.4. Storm (change in the
# five-year wettest day) and hottest coastal day, 2070-2100: California's Fourth Climate Change
# Assessment, San Diego region.
WARMING = [
    {'best': 1.8, 'low': 1.3, 'high': 2.4, 'storm': 'no estimate', 'hot': 'no estimate', 'long': '2–6 m at 2 °C'},
    {'best': 2.7, 'low': 2.1, 'high': 3.5, 'storm': '+10–25%', 'hot': 'no estimate', 'long': 'no estimate'},
    {'best': 4.4, 'low': 3.3, 'high': 5.7, 'storm': '+15–30%', 'hot': '100–110 °F', 'long': '19–22 m at 5 °C'},
    {'best': 4.4, 'low': 3.3, 'high': 5.7, 'storm': '+15–30%', 'hot': '100–110 °F', 'long': '19–22 m at 5 °C'},
]

# Warming (C) that could set off lasting change: lowest, best and highest estimate, read from the
# figure in Armstrong McKay et al. (2022), https://doi.org/10.1126/science.abn7950
TIPPING = [
    {'name': 'Greenland ice sheet collapses', 'low': 0.8, 'best': 1.5, 'high': 3},
    {'name': 'West Antarctic ice sheet collapses', 'low': 1, 'best': 1.5, 'high': 3},
    {'name': 'East Antarctic basins collapse', 'low': 2, 'best': 3, 'high': 6},
    {'name': 'Tropical coral reefs die off', 'low': 1, 'best': 1.5, 'high': 2},
    {'name': 'Permafrost thaws abruptly', 'low': 1, 'best': 1.5, 'high': 2.3},
    {'name': 'Labrador Sea current collapses', 'low': 1.1, 'best': 1.8, 'high': 3.8},
    {'name': 'Mountain glaciers disappear', 'low': 1.5, 'best': 2, 'high': 3},
    {'name': 'Amazon rainforest dies back', 'low': 2, 'best': 3.5, 'high': 6},
    {'name': 'Atlantic overturning (AMOC) collapses', 'low': 1.4, 'best': 4, 'high': 8},
]


def sea_level(ka):
    """Global mean sea level (m from today's) some thousands of years ago."""
    return np.interp(ka, *zip(*sorted(SEA_LEVEL_CURVE)))


def long_sea_level():
    """Sea level over 5.3 million years: (thousands of years ago, metres from today's), youngest first."""
    recent = np.array(SEA_LEVEL_CURVE)[::-1]
    sediment, isotopes = _table("sea_430_ka.txt", (0, 1)), _table("sea_5300_ka.txt", (0, 2)) * (-1, 1)
    isotopes = isotopes[np.argsort(isotopes[:, 0])]
    between = (sediment[:, 0] >= SEDIMENT_FROM_KA) & (sediment[:, 0] < ISOTOPES_FROM_KA)
    return np.concatenate([recent, sediment[between], isotopes[isotopes[:, 0] >= ISOTOPES_FROM_KA]]).T


def long_co2(today):
    """Carbon dioxide over 3.6 million years: two arrays of (thousands of years ago, ppm), youngest first.

    The first was measured, in air and ice. The second is a model's, from where the ice ends.
    """
    with open(_record("co2_ice.csv")) as lines:
        ice = np.array([[float(row["years_before_1950"]) + today - 1950, float(row["co2_ppm"])]
                        for row in csv.DictReader(lines)]) / (1000, 1)
    ice = ice[np.argsort(ice[:, 0])]
    model = np.loadtxt(_record("co2_model.dat"), comments="%", usecols=(0, 4))[::-1] * (-1, 1)
    measured = np.concatenate([[[(today - CO2_NOW["year"]) / 1000, CO2_NOW["ppm"]]], ice])
    return measured.T, model[model[:, 0] > ice[-1, 0]].T


def _record(name):
    return download_file(LONG_RECORDS[name], DATA / "climate" / name)


def _table(name, columns):
    """Columns of numbers from one of NOAA's text files, without the rows that lack one of them."""
    rows = [line.split("\t") for line in _record(name).read_text(errors="replace").splitlines()
            if line.strip() and not line.startswith("#")][1:]
    kept = [[row[c].strip() for c in columns] for row in rows]
    return np.array([[float(v) for v in row] for row in kept if all(row)])

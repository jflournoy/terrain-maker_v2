"""How old the rock of a place is, and of what kind, from the geologic maps of the U.S. Geological Survey."""

import json
import logging
from pathlib import Path
from typing import Callable, List, NamedTuple, Tuple

import geopandas as gpd
import numpy as np
from shapely.geometry import box

from .water_bodies import query_arcgis_layer

logger = logging.getLogger(__name__)

_USGS = "https://services.arcgis.com/v01gqwM5QqNysAAi/arcgis/rest/services"
EQUAL_AREA = "EPSG:6933"


class GeologicMap(NamedTuple):
    """An ArcGIS layer of rock units, and its fields for the names of their youngest and oldest age and their kind."""

    url: str
    youngest: str
    oldest: str
    kind: str


STATE_MAPS = GeologicMap(f"{_USGS}/SB_5888bf4fe4b05ccb964bab9d_USGS_SGMC_feature/FeatureServer/3",
                         "AGE_MIN", "AGE_MAX", "GENERALIZED_LITH")                # the 48 states, in detail
NORTH_AMERICA = GeologicMap(f"{_USGS}/Geologic_Map_of_North_America/FeatureServer/27",
                            "MIN_AGE", "MAX_AGE", "ROCKTYPE")                     # coarser: 1 to 5 million

# When each age began, in millions of years, from the International Chronostratigraphic Chart of 2023.
# Ages indented under another are its parts, youngest first: each ended when the one above it began.
_CHART = """
Phanerozoic 538.8
 Cenozoic 66
  Quaternary 2.58
   Holocene .0117
   Pleistocene 2.58
    Late-Pleistocene .129
    Chibanian .774
    Calabrian 1.8
    Gelasian 2.58
  Neogene 23.03
   Pliocene 5.333
    Late-Pliocene 3.6
     Piacenzian 3.6
    Early-Pliocene 5.333
     Zanclean 5.333
   Miocene 23.03
    Late-Miocene 11.63
     Messinian 7.246
     Tortonian 11.63
    Middle-Miocene 15.98
     Serravallian 13.82
     Langhian 15.98
    Early-Miocene 23.03
     Burdigalian 20.44
     Aquitanian 23.03
  Paleogene 66
   Oligocene 33.9
    Late-Oligocene 27.82
     Chattian 27.82
    Early-Oligocene 33.9
     Rupelian 33.9
   Eocene 56
    Late-Eocene 37.71
     Priabonian 37.71
    Middle-Eocene 47.8
     Bartonian 41.2
     Lutetian 47.8
    Early-Eocene 56
     Ypresian 56
   Paleocene 66
    Late-Paleocene 59.2
     Thanetian 59.2
    Middle-Paleocene 61.6
     Selandian 61.6
    Early-Paleocene 66
     Danian 66
 Mesozoic 251.9
  Cretaceous 145
   Late-Cretaceous 100.5
    Maastrichtian 72.1
    Campanian 83.6
    Santonian 86.3
    Coniacian 89.8
    Turonian 93.9
    Cenomanian 100.5
   Early-Cretaceous 145
    Albian 113
    Aptian 121.4
    Barremian 125.77
    Hauterivian 132.6
    Valanginian 139.8
    Berriasian 145
  Jurassic 201.4
   Late-Jurassic 161.5
    Tithonian 149.2
    Kimmeridgian 154.8
    Oxfordian 161.5
   Middle-Jurassic 174.7
    Callovian 165.3
    Bathonian 168.2
    Bajocian 170.9
    Aalenian 174.7
   Early-Jurassic 201.4
    Toarcian 184.2
    Pliensbachian 192.9
    Sinemurian 199.5
    Hettangian 201.4
  Triassic 251.9
   Late-Triassic 237
    Rhaetian 208.5
    Norian 227
    Carnian 237
   Middle-Triassic 247.2
    Ladinian 242
    Anisian 247.2
   Early-Triassic 251.9
    Olenekian 251.2
    Induan 251.9
 Paleozoic 538.8
  Permian 298.9
   Lopingian 259.51
    Changhsingian 254.14
    Wuchiapingian 259.51
   Guadalupian 273.01
    Capitanian 264.28
    Wordian 266.9
    Roadian 273.01
   Cisuralian 298.9
    Kungurian 283.5
    Artinskian 290.1
    Sakmarian 293.52
    Asselian 298.9
  Carboniferous 358.9
   Pennsylvanian 323.2
    Late-Pennsylvanian 307
     Gzhelian 303.7
     Kasimovian 307
    Middle-Pennsylvanian 315.2
     Moscovian 315.2
    Early-Pennsylvanian 323.2
     Bashkirian 323.2
   Mississippian 358.9
    Late-Mississippian 330.9
     Serpukhovian 330.9
    Middle-Mississippian 346.7
     Visean 346.7
    Early-Mississippian 358.9
     Tournaisian 358.9
  Devonian 419.2
   Late-Devonian 382.7
    Famennian 372.2
    Frasnian 382.7
   Middle-Devonian 393.3
    Givetian 387.7
    Eifelian 393.3
   Early-Devonian 419.2
    Emsian 407.6
    Pragian 410.8
    Lochkovian 419.2
  Silurian 443.8
   Pridoli 423
   Ludlow 427.4
   Wenlock 433.4
    Homerian 430.5
    Sheinwoodian 433.4
   Llandovery 443.8
    Telychian 438.5
    Aeronian 440.8
    Rhuddanian 443.8
  Ordovician 485.4
   Late-Ordovician 458.4
    Hirnantian 445.2
    Katian 453
    Sandbian 458.4
   Middle-Ordovician 470
    Darriwilian 467.3
    Dapingian 470
   Early-Ordovician 485.4
    Floian 477.7
    Tremadocian 485.4
  Cambrian 538.8
   Furongian 497
   Miaolingian 509
   Early-Cambrian 538.8
Precambrian 4567
 Proterozoic 2500
  Neoproterozoic 1000
   Ediacaran 635
   Cryogenian 720
   Tonian 1000
  Mesoproterozoic 1600
   Stenian 1200
   Ectasian 1400
   Calymmian 1600
  Paleoproterozoic 2500
   Statherian 1800
   Orosirian 2050
   Rhyacian 2300
   Siderian 2500
 Archean 4000
  Late-Archean 2800
  Middle-Archean 3200
  Early-Archean 4000
"""


def _read_chart(chart: str):
    """The (end, beginning) of each age, in millions of years."""
    ages, ended = {}, [0.0]                 # ended[depth]: when the next age this far in ends
    for line in chart.strip().splitlines():
        depth = len(line) - len(line.lstrip())
        name, began = line.split()
        ended = ended[:depth + 1]
        ages[name] = ended[depth], float(began)
        ended[depth] = float(began)
        ended.append(ages[name][0])
    return ages


AGES = _read_chart(_CHART)
# Names that the maps use and the chart does not, some of them misspelled
AGES |= {"Tertiary": (2.58, 66.0), "Early-Silurian": (427.4, 443.8), "Late-Silurian": (419.2, 427.4),
         "Early-Permian": AGES["Cisuralian"], "Late-Permian": (251.9, 273.01),
         "Late-Cambrian": AGES["Furongian"], "Middle-Cambrian": AGES["Miaolingian"],
         "Middle-Pleistocene": AGES["Chibanian"], "Olenikian": AGES["Olenekian"],
         "Lockhovian": AGES["Lochkovian"], "Darriwillian": AGES["Darriwilian"],
         "preCambrian": AGES["Precambrian"], "Early-Proterozoic": AGES["Paleoproterozoic"],
         "Middle-Proterozoic": AGES["Mesoproterozoic"], "Late-Proterozoic": AGES["Neoproterozoic"],
         "Paleoarchean": (3200, 3600), "Mesoarchean": AGES["Middle-Archean"], "Neoarchean": AGES["Late-Archean"]}
# The middle of the Cretaceous has no formal limits: here, from the Albian to the Turonian
AGES |= dict.fromkeys(("Middle-Cretaceous", "Mid-Cretaceous"), (AGES["Turonian"][0], AGES["Albian"][1]))
AGES |= {f"Pre-{era}": (AGES[era][1], AGES["Precambrian"][1]) for era in ("Cenozoic", "Cretaceous", "Mesozoic")}


# The kinds of rock, and how the names of each begin on the maps. The first that fits is the kind.
_BEGINNINGS = {
    "metamorphic": ("Metamorphic", "Igneous and Metamorphic", "Melange", "Tectonite"),
    "volcanic": ("Volcanic", "Igneous, volcanic", "Igneous and Sedimentary"),      # lava between beds of sediment
    "plutonic": ("Plutonic", "Igneous"),
    "sedimentary": ("Sedimentary", "Unconsolidated"),
}
KINDS = tuple(_BEGINNINGS)
_NOT_ROCK = ["Age unknown", "Undetermined", "Unknown", "Water", "Ice", "Dam"]


class Rock(NamedTuple):
    """An area of rock of one of the KINDS that formed at some time between two ages, in millions of years."""

    youngest: float
    oldest: float
    km2: float
    kind: str


def rock_kind(name: str) -> str:
    """Which of the KINDS a rock is, from its name on a geologic map, such as "Igneous, intrusive".

    Raises:
        ValueError: If the name is not known.
    """
    for kind, beginnings in _BEGINNINGS.items():
        if name.startswith(beginnings):
            return kind
    raise ValueError(f"No kind of rock is known for {name!r}; add it to _BEGINNINGS")


def age_span(name: str) -> Tuple[float, float]:
    """The end and the beginning of an age, in millions of years.

    Args:
        name: As on a geologic map, such as "Upper Cretaceous" or "Phanerozoic - Mesozoic - Jurassic".

    Raises:
        ValueError: If the age is not known.
    """
    last = name.split(" - ")[-1].replace("Lower ", "Early ").replace("Upper ", "Late ").replace(" ", "-")
    last = last.removeprefix("Tertiary-").removeprefix("preCambrian-").removesuffix("-undivided")
    if last not in AGES:
        raise ValueError(f"No age is known for {name!r}; add it to AGES")
    return AGES[last]


def rock_ages(bbox: Tuple[float, float, float, float], path, source: GeologicMap = STATE_MAPS,
              where: str = "1=1") -> List[Rock]:
    """
    The areas of rock of each age and kind in a box, leaving out water, ice and rock the map does not know.

    A geologic map shows what is at the surface, but where glaciers left sand and clay on it, the maps of
    many places show the bedrock below.

    Args:
        bbox: (south, west, north, east) in degrees.
        path: JSON file that keeps the answer; it is read if it exists.
        source: STATE_MAPS, or NORTH_AMERICA for places outside the 48 states.
        where: SQL filter of the rock units.

    Raises:
        ValueError: If there is no rock of a known age, or an age or a kind has a name that is not known.
    """
    path = Path(path)
    if path.exists():
        return [Rock(*row) for row in json.loads(path.read_text())]
    south, west, north, east = bbox
    found = query_arcgis_layer(source.url, bbox, where, ",".join(source[1:]), page=300)
    units = gpd.GeoDataFrame.from_features(found["features"], crs=4326).dropna(subset="geometry")
    inside = units.geometry.make_valid().intersection(box(west, south, east, north))
    units["km2"] = inside.to_crs(EQUAL_AREA).area / 1e6
    names = units[list(source[1:])].fillna("").replace(_NOT_ROCK, "")
    known = (names != "").all(axis=1)
    logger.info("%.0f of %.0f km2 is not rock of a known age", units.km2[~known].sum(), units.km2.sum())
    areas = units[known].groupby(list(source[1:])).km2.sum()
    rocks = [Rock(age_span(young)[0], age_span(old)[1], km2, rock_kind(name))
             for (young, old, name), km2 in areas.items()]
    if not rocks:
        raise ValueError(f"The map has no rock of a known age in {bbox}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rocks))
    return rocks


def share_by_age(rocks: List[Rock], position: Callable[[float], float], bins: int) -> np.ndarray:
    """
    How much of the rock falls in each part of a scale of time.

    The maps give a range of ages for most rock. It is spread evenly over that range, as the scale shows it.

    Args:
        rocks: From rock_ages.
        position: Where an age in millions of years stands on the scale: 0 today, 1 at its far end, and more
            beyond it. It must rise with age.
        bins: Equal parts to divide the scale into.

    Returns:
        Array of shares, from today back, that add up to 1. The last one also has all rock from beyond the scale.
    """
    edges = np.append(np.arange(bins) / bins, np.inf)
    shares = np.zeros(bins)
    for rock in rocks:
        start, end = position(rock.youngest), position(rock.oldest)
        shares += rock.km2 * np.diff(np.clip(edges, start, end)) / (end - start)
    return shares / shares.sum()

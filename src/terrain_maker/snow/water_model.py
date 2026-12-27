"""
Days with snow on the ground, from NOAA's National Water Model.

The model was run over 44 years (February 1979 to January 2023) on a 1 km grid of the lower 48 states and
the basins that drain into them. The results are public, on AWS, and need no account. Where SNODAS starts
in 2003, this goes back to the winter of 1980. Needs numcodecs.

The model's snow is thin. Check a depth against weather stations before giving it a meaning: in Michigan,
its days with 2 inches come out as many as the days when 100 stations measured 4.
"""

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import NamedTuple, Tuple

import numpy as np
import requests
from pyproj import CRS, Transformer
from rasterio import Affine

logger = logging.getLogger(__name__)

STORE = "https://noaa-nwm-retrospective-3-0-pds.s3.amazonaws.com/CONUS/zarr/ldasout.zarr"
START = datetime(1979, 2, 1, 3)
STEP_HOURS, DAILY = 3, slice(5, None, 8)      # the steps of a chunk at 18:00 UTC, around noon
MONTHS = (11, 12, 1, 2, 3, 4)
SEASON = 182                                  # days in them, in a leap year


class SnowDays(NamedTuple):
    """
    Days with snow. Rows run from south to north.

    days counts them, as (winters, months, rows, columns), with the months those of MONTHS. share is the
    part of the land with snow on each day, as (winters, days since November 1), NaN past the end of April.
    valid is False where the model has no land.
    """

    days: np.ndarray
    share: np.ndarray
    valid: np.ndarray
    transform: Affine
    crs: str


def snow_days(bbox: Tuple[float, float, float, float], winters: range, least_m: float, path,
              workers: int = 8) -> SnowDays:
    """
    Count the days from November to April with at least so much snow on the ground.

    It reads about 1.5 GB for each winter in an area the size of Michigan, and keeps only the counts.

    Args:
        bbox: (south, west, north, east) in degrees.
        winters: The years the winters end in, from 1980 to 2022.
        least_m: Depth in metres.
        path: File (.npz) for the counts. Read if it exists, else written; use one per set of arguments.

    Raises:
        ValueError: If a winter is not all in the record.
    """
    if winters[0] < 1980 or winters[-1] > 2022:
        raise ValueError(f"The record holds the winters of 1980 to 2022, not {winters[0]} to {winters[-1]}")
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **_count(bbox, winters, least_m, workers))
    with np.load(path) as kept:
        return SnowDays(kept["days"], kept["share"], kept["valid"], Affine(*kept["transform"]), str(kept["crs"]))


def _count(bbox, winters, least_m, workers):
    about = json.loads(_get(".zmetadata"))["metadata"]
    layout, notes = about["SNOWH/.zarray"], about["SNOWH/.zattrs"]
    steps, tall, wide = layout["chunks"]
    crs = CRS.from_wkt(about["crs/.zattrs"]["esri_pe_string"])
    x, y = (_read(name, about) for name in "xy")
    cell = x[1] - x[0]
    transform = Affine(cell, 0, x[0] - cell / 2, 0, y[1] - y[0], y[0] - (y[1] - y[0]) / 2)
    rows, cols = _window(bbox, transform, crs)
    days = np.zeros((len(winters), len(MONTHS), rows.stop - rows.start, cols.stop - cols.start), np.uint8)
    valid, lying = np.ones(days.shape[2:], bool), np.zeros((len(winters), SEASON))

    def place_of(step):
        """The winter of a step, its month and its day, all counted from the first; or None."""
        when = START + timedelta(hours=STEP_HOURS * step)
        ends = when.year + (when.month >= MONTHS[0])
        if when.month not in MONTHS or ends not in winters:
            return None
        return ends - winters[0], MONTHS.index(when.month), (when - datetime(ends - 1, MONTHS[0], 1)).days

    def count(job):
        number, row, col = job
        part = _read("SNOWH", about, job)[DAILY]
        top, left = row * tall, col * wide
        here = np.s_[max(rows.start - top, 0):rows.stop - top, max(cols.start - left, 0):cols.stop - left]
        there = np.s_[max(top - rows.start, 0):top + tall - rows.start,
                      max(left - cols.start, 0):left + wide - cols.start]
        for depth, step in zip(part[:, *here], range(number * steps, (number + 1) * steps)[DAILY]):
            place = place_of(step)
            if place is not None:
                winter, month, day = place
                valid[there] &= depth != layout["fill_value"]
                snowy = depth * notes["scale_factor"] >= least_m
                days[winter, month][there] += snowy
                with lock:
                    lying[winter, day] += snowy.sum()

    lock = Lock()
    chunks = range(-(-layout["shape"][0] // steps))
    needed = [n for n in chunks
              if any(place_of(step) is not None for step in range(n * steps, (n + 1) * steps)[DAILY])]
    for number in needed:
        jobs = [(number, row, col) for row in range(rows.start // tall, (rows.stop - 1) // tall + 1)
                for col in range(cols.start // wide, (cols.stop - 1) // wide + 1)]
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(count, jobs))
        logger.info(f"Snow: {needed.index(number) + 1} of {len(needed)} parts")
    here = transform * Affine.translation(cols.start, rows.start)
    share = lying / valid.sum()
    share[[winter % 4 != 0 for winter in winters], -1] = np.nan
    return {"days": days, "share": share, "valid": valid, "transform": np.array(here)[:6], "crs": crs.to_wkt()}


def _window(bbox, transform, crs):
    """The rows and columns that hold a box in degrees."""
    south, west, north, east = bbox
    lon = np.concatenate([np.linspace(west, east, 50)] * 2)
    lat = np.repeat([south, north], 50)
    lon, lat = np.append(lon, [west] * 50 + [east] * 50), np.append(lat, [*np.linspace(south, north, 50)] * 2)
    col, row = ~transform * Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    if min(row.min(), col.min()) < 0 or row.max() > 3840 or col.max() > 4608:
        raise ValueError(f"{bbox} reaches past the model's grid")
    return tuple(slice(int(v.min()), int(np.ceil(v.max()))) for v in (row, col))


def _read(name, about, chunk=(0,)):
    import numcodecs

    layout = about[f"{name}/.zarray"]
    raw = numcodecs.get_codec(layout["compressor"]).decode(_get(f"{name}/{'.'.join(map(str, chunk))}"))
    return np.frombuffer(raw, layout["dtype"]).reshape(layout["chunks"])


def _get(name, tries=5):
    for attempt in range(tries):
        try:
            reply = requests.get(f"{STORE}/{name}", timeout=60)
            reply.raise_for_status()
            return reply.content
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)

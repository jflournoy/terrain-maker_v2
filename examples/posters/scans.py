"""Scans of old USGS topographic maps, from the Historical Topographic Map Collection."""

from region import DATA
from terrain_maker.terrain.data_loading import download_file
from terrain_maker.terrain.scanned_maps import Sheet

SCAN_DIR = DATA / "san_diego_1904"
SOURCE = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Maps/HistoricalTopo/GeoTIFF/CA/"


def scan(name, bounds):
    """A sheet by its file name, downloaded once, with the (south, west, north, east) to use of it."""
    path = download_file(SOURCE + name.replace(" ", "%20"), SCAN_DIR / name.replace(" ", ""))
    return Sheet(str(path), bounds)

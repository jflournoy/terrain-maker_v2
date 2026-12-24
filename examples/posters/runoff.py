"""Where rain runs over the bare ground of San Diego County: no dams, pipes, evaporation or soaking in."""

import numpy as np
from rasterio.warp import Resampling
from scipy import ndimage

from region import DATA, UTM, elevation, lonlat
from terrain_maker.terrain.hydrology.accumulation import accumulate
from terrain_maker.terrain.hydrology.conditioning import detect_ocean_mask
from terrain_maker.terrain.hydrology.drainage_tree import downstream_path, drain_to_water
from terrain_maker.terrain.hydrology.peak_flow import CALIFORNIA_DESERT, CALIFORNIA_SOUTH_COAST, peak_flow
from terrain_maker.terrain.precipitation_downloader import annual_precip_on_grid

BBOX = (31.95, -117.65, 33.70, -115.30)   # wide enough to hold whole river basins: south, west, north, east
VIEW = (32.50, -117.60, 33.60, -115.90)
CELL_M = 60.0
SALTON_SEA_M = -68.0
CREST_LON = -116.7      # roughly where the land parts between the ocean and the desert


class Runoff:
    """The county's drainage.

    Attributes:
        dem, grid: Heights in metres and where they are.
        pacific, salton, water: Masks of the two seas, and of both.
        tree: DrainageTree of the land.
        km2: Area draining through each cell.
    """

    def __init__(self):
        self.dem, self.grid = elevation(BBOX, CELL_M, DATA / "san_diego_roads" / f"dem_wide_{CELL_M:.0f}m.tif",
                                        zoom=11, resampling=Resampling.average)
        self.pacific = detect_ocean_mask(self.dem, 1.0, borders=("left",), min_island_cells=3000)
        low, _ = ndimage.label(self.dem < SALTON_SEA_M)
        self.salton = low == 1 + np.bincount(low.ravel())[1:].argmax()
        self.water = self.pacific | self.salton
        self.tree = drain_to_water(self.dem, self.water)
        self.km2 = area_km2(self.tree, self.water, CELL_M)

    def ends(self):
        """For each cell: the cell its water ends in (-1 on the water), and how many metres away that is."""
        return downstream_path(self.tree, CELL_M)

    def to_desert(self):
        """Mask of the cells whose water runs to the Salton Sea rather than the Pacific.

        Water that leaves the grid counts by the side of the crest it leaves on.
        """
        end, _ = self.ends()
        row, col = np.divmod(np.maximum(end, 0), self.dem.shape[1])
        lon, _ = lonlat(*(self.grid.tf * (col, row)))
        off_the_map = ~self.water[row, col]
        return (end >= 0) & (self.salton[row, col] | (off_the_map & (lon > CREST_LON)))

    def view(self):
        """The rows and columns of VIEW: the largest upright box inside its four corners."""
        south, west, north, east = VIEW
        row, col = np.array([self.grid.at(lat, lon) for lat in (north, south) for lon in (west, east)]).T
        rows = slice(int(np.ceil(row[:2].max())), int(row[2:].min()))
        return rows, slice(int(np.ceil(col[[0, 2]].max())), int(col[[1, 3]].min()))


def area_km2(tree, water, cell_m):
    """Land draining through each cell."""
    return accumulate(tree.flow_direction(), ~water * (cell_m ** 2 / 1e6))


def storm_flow(tree, water, grid, years, desert=None):
    """Peak flow (m3/s) through each cell in a 1-in-years storm, by the USGS regional equations.

    desert is a mask of the cells that take the desert's equation instead of the south coast's.
    """
    km2 = ~water * (grid.cell ** 2 / 1e6)
    down = tree.flow_direction()
    area = accumulate(down, km2)
    rain = annual_precip_on_grid(grid.tf, grid.shape, UTM, DATA / "san_diego_roads" / "rain")
    basin_rain = accumulate(down, rain * km2) / np.maximum(area, 1e-9)
    flow = peak_flow(area, years, CALIFORNIA_SOUTH_COAST, basin_rain)
    return flow if desert is None else np.where(desert, peak_flow(area, years, CALIFORNIA_DESERT), flow)

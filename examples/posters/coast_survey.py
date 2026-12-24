"""
The bays, marshes and creeks of San Diego before they were dredged and filled.

From the U.S. Coast Survey's sheets of 1851-52, as traced by SFEI, SCCWRP and CSUN (caltsheets.org).
In 1769 the San Diego River emptied into San Diego Bay, as it did again in 1851. In between it also
ran to False Bay. Its mouth here is the channel surveyed in 1851.
"""

import numpy as np
import pyogrio
import shapely
from scipy import ndimage

from region import DATA, UTM
from terrain_maker.terrain.data_loading import download_file
from terrain_maker.terrain.hydrology.accumulation import accumulate
from terrain_maker.terrain.hydrology.drainage_tree import drain_to_water, drainage_tree
from terrain_maker.terrain.overture import project_shapes
from terrain_maker.terrain.visualization.flow_lines import flow_lines

SURVEY_DIR = DATA / "san_diego_1769"
SOURCE = "https://www.caltsheets.org/geofetch/tsheets/SoCal_TSheets_GIS_2014.zip"
LAYERS = "SoCal_TSheets_GIS__SFEI_SCCWRP_CSUN_2014.gdb"
# What the survey calls each habitat, and the height (m) given to it; beaches and dunes keep their own, up to BEACH_M
HABITATS = {"water": (["Open Water"], 0.0), "flat": (["Unvegetated"], 0.3), "marsh": (["Vegetated"], 0.8),
            "sand": (["Beach", "Dune"], None), "channel": (["Channel"], 0.0)}
WET = ("water", "flat", "marsh", "sand")
BEACH_M = 4.0
# Sheets with the San Diego River's channel, and with an older bed toward False Bay that was dry by then.
# The other channel on that second sheet, Tecolote Creek, is north of OLD_BED_NORTH (UTM)
MOUTH_SHEET, OLD_BED_SHEET, OLD_BED_NORTH = "T333", "T363", 3625000.0
# Streams by the area they drain (km2): from, drawn width (m), opacity
STREAMS = ((0.4, 22.0, .22), (1.5, 28.0, .36), (6.0, 38.0, .52), (25.0, 52.0, .70))
RIVER_OPACITY = .85


class CoastSurvey:
    """The survey on a Grid.

    Attributes:
        masks: {habitat: cells it covers}.
        creeks: The tidal channels that the survey drew as lines.
        mouth: Line of the San Diego River, from the head of its surveyed channel to the open bay.
    """

    def __init__(self, grid, dem):
        self.grid = grid
        shapes, (primary, kind, sheet) = self._read("SoCalTSheets_Habitat_Polygons",
                                                    ["Primary_1", "Subclassification", "Tsheet_Num"])
        river = kind == "Fluvial"
        channel = shapes[river & (sheet == MOUTH_SHEET)]
        old_bed = river & (sheet == OLD_BED_SHEET) & (shapely.get_y(shapely.centroid(shapes)) < OLD_BED_NORTH)
        if not len(channel) or not old_bed.any():
            raise RuntimeError(f"No river channel on sheet {MOUTH_SHEET}, or no old bed on {OLD_BED_SHEET}")
        self.masks = {key: self._mask(shapes[np.isin(primary, names) & ~old_bed], key)
                      for key, (names, _) in HABITATS.items()}
        self.creeks = self._creeks(shapely.union_all(shapes[old_bed]).buffer(120))
        # Outside the survey's shapes, whatever is at sea level and joins its open water is sea
        water = self.masks["water"]
        low, _ = ndimage.label((dem <= 0.5) | water)
        sea = np.isin(low, np.unique(low[water])) & (low > 0)
        water |= sea & ~(self.masks["flat"] | self.masks["marsh"] | self.masks["sand"])
        self.mouth = self._river_mouth(shapely.union_all(channel))

    @property
    def wet(self):
        """Everything from the open water to the dunes."""
        return np.logical_or.reduce([self.masks[key] for key in WET])

    def shape_ground(self, ground, where=True):
        """The ground with each habitat at its own height, in the cells chosen by where."""
        ground = np.maximum(ground, 1.0)
        for key, (_, height) in HABITATS.items():
            here = self.masks[key] & where
            ground[here] = np.minimum(ground[here], BEACH_M) if height is None else height
        return ground

    def layers(self):
        """Every habitat's cover with soft edges, and the creeks', ready to color."""
        cell = self.grid.cell
        layers = {key: ndimage.gaussian_filter(mask.astype(np.float32), 0.7) for key, mask in self.masks.items()}
        return layers | {"creeks": self.grid.lines(self.creeks, max(14.0, 1.1 * cell))}

    def turned_to_mouth(self, line):
        """Today's San Diego River, cut where it once turned to San Diego Bay."""
        return shapely.intersection(line, shapely.box(self.mouth[0][0], 0, 1e7, 1e7))

    def _read(self, layer, columns):
        path = download_file(SOURCE, SURVEY_DIR / SOURCE.rsplit("/", 1)[1])
        source = f"/vsizip/{path}/{LAYERS}"
        crs = pyogrio.read_info(source, layer="SoCalTSheets_Habitat_Polygons")["crs"]
        (rows, cols), tf = self.grid.shape, self.grid.tf
        frame = shapely.box(*(tf * (0, rows)), *(tf * (cols, 0))).buffer(200)
        _, _, shapes, fields = pyogrio.raw.read(source, layer=layer, bbox=frame.bounds, columns=columns)
        return project_shapes(shapely.from_wkb(shapes), UTM, from_crs=crs), fields

    def _mask(self, shapes, key):
        if not len(shapes):
            raise RuntimeError(f"The survey has no {key} here")
        return self.grid.burn(shapes)

    def _creeks(self, dry):
        shapes, _ = self._read("SoCalTSheets_Channel_Lines", ["Primary_1"])
        lines = [shapely.get_coordinates(part) for shape in shapes for part in shapely.get_parts(shape)]
        return [xy for xy in lines if len(xy) > 1 and not dry.intersects(shapely.LineString(xy))]

    def _river_mouth(self, channel):
        """Down the middle of the surveyed channel, then across the marsh by the tidal creeks."""
        x0, y0, x1, y1 = channel.bounds
        head = shapely.intersection(channel, shapely.box(x0, y1 - 60, x1, y1))
        down = [(head.bounds[2], head.centroid.y)]
        for y in np.arange(y1 - 90, y0, -60.0):
            across = shapely.intersection(channel, shapely.LineString([(x0 - 10, y), (x1 + 10, y)]))
            if not across.is_empty:
                down.append((across.centroid.x, y))
        return np.vstack([down, ndimage.gaussian_filter1d(self._way_to_bay(*down[-1]), 4, axis=0, mode="nearest")])

    def _way_to_bay(self, x, y):
        grid, masks = self.grid, self.masks
        creeks = (grid.lines(self.creeks, 2.5 * grid.cell) > 0.3) | masks["channel"]
        marsh = masks["marsh"] | creeks
        shore = (masks["water"] | masks["flat"]) & ndimage.binary_dilation(marsh)
        tree = drainage_tree(np.where(creeks, 0.0, 1.0), shore, marsh | shore)
        row, col, _ = grid.locate(x, y)
        rows, cols = np.nonzero(marsh)
        nearest = np.hypot(rows - row, cols - col).argmin()
        path = [rows[nearest] * grid.shape[1] + cols[nearest]]
        while tree.parent[path[-1]] >= 0:
            path.append(tree.parent[path[-1]])
        row, col = np.divmod(np.array(path), grid.shape[1])
        return np.column_stack(grid.tf * (col + 0.5, row + 0.5))


def stream_cover(ground, wet, rivers, grid):
    """How strongly to draw running water on each cell: every channel that the land would drain, larger ones stronger."""
    # The mapped rivers are cut in, so that streams join them
    surface = np.where(wet, 0, ground - 10.0 * (rivers > 0.3)).astype(np.float32)
    tree = drain_to_water(surface, wet)
    area = accumulate(tree.flow_direction(), ~wet * (grid.cell ** 2 / 1e6))
    lines = flow_lines(tree, area, STREAMS[0][0], ground)
    drained = area.ravel()[lines.cell]
    xy = np.stack(grid.tf * (lines.segments[..., 0], lines.segments[..., 1]), axis=-1)
    cover = RIVER_OPACITY * rivers
    for (least, width, opacity), most in zip(STREAMS, [*(least for least, _, _ in STREAMS[1:]), np.inf]):
        part = list(xy[(drained >= least) & (drained < most)])
        cover = np.maximum(cover, opacity * grid.lines(part, max(width, 1.3 * grid.cell)))
    cover = np.where(wet, 0, cover)
    glow = ndimage.gaussian_filter(cover, 70 / grid.cell)
    return np.where(wet, 0, np.maximum(cover, np.clip(0.9 * glow, 0, .3))).astype(np.float32)

"""A trip of your own on a rendered map: the way you went as a line, and small signs for the places."""

import json

import numpy as np
import shapely
from pyproj import Transformer
from scipy import ndimage

from poster_style import lay_bands, lay_shape
from region import HEIGHT_UNIT

LINE_WIDTH, SIGN_WIDTH = 1 / 560, 1 / 85      # in widths of the picture
WHITE, BLACK, SIGN_RED = (255, 255, 255), (18, 16, 18), (226, 58, 34)
# Clear of red hills, of dark water, and of pale water, to color-blind eyes too
BLUE, GOLD, NAVY = (40, 110, 255), (255, 176, 32), (24, 28, 78)


def read_trip(path):
    """The legs of a trip, oldest first: a JSON list of {"start": time, "line": [[lat, lon], ...]}."""
    return json.loads(path.read_text())


def leg_lines(trip, crs):
    """Each leg as points in a CRS."""
    project = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    return [np.column_stack(project(*np.transpose(leg["line"])[::-1])) for leg in trip]


def on_picture(xy, ground, grid, view):
    """Pixels of points on the ground."""
    col, row = ~grid.tf * np.transpose(xy)
    height = ndimage.map_coordinates(ground, [row - 0.5, col - 0.5], order=1, mode="nearest") * HEIGHT_UNIT
    return view.xyz(*np.transpose(xy), height)


def draw_way(image, lines, ground, grid, view, color, wide=LINE_WIDTH):
    """Lines on the ground, with a white edge."""
    # Smoothed over about 60 m, for the GPS wanders
    even = [shapely.get_coordinates(shapely.segmentize(shapely.LineString(xy), 30)) for xy in lines]
    drawn = [on_picture(np.vstack([xy[0], ndimage.gaussian_filter1d(xy, 2, axis=0, mode="nearest")[1:-1], xy[-1]]),
                        ground, grid, view) for xy in even]
    thick = image.width * wide
    lay_bands(image, drawn, 1.6 * thick, 0.9, color=WHITE, shadow=0.5, round_ends=True)
    lay_bands(image, drawn, thick, 1.0, color=color, round_ends=True)


def lay_sign(image, foot, face_rgb, drawing, drawing_rgb, wide=SIGN_WIDTH):
    """A square sign with a black border, standing on a pixel.

    drawing is a function that gets a maker of polygons, from points in widths of the sign, right
    of and above the foot, and returns the shape on the sign.
    """
    (x, y), wide = foot, wide * image.width

    def shape(*points):
        return shapely.Polygon([(x + right * wide, y - up * wide) for right, up in points])

    face = shape((-.5, 0), (-.5, 1), (.5, 1), (.5, 0))
    lay_shape(image, face.buffer(0.07 * wide, join_style="mitre"), 1.0, color=WHITE, shadow=0.6, blur=0.1 * wide)
    lay_shape(image, face, 1.0, color=BLACK)
    lay_shape(image, face.buffer(-0.075 * wide, join_style="mitre"), 1.0, color=face_rgb)
    lay_shape(image, drawing(shape), 1.0, color=drawing_rgb)


def tent(shape):
    """The park's campsite sign: a tent with its door open."""
    return shape((-.36, .16), (0, .84), (.36, .16)).difference(shape((-.17, .16), (0, .54), (.17, .16)))


def cabin(shape):
    walls = shape((-.25, .16), (-.25, .5), (.25, .5), (.25, .16))
    door = shape((-.08, .16), (-.08, .4), (.08, .4), (.08, .16))
    return walls.union(shape((-.37, .48), (0, .84), (.37, .48))).difference(door)

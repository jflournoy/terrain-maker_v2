"""
The look the posters share, and the page they are laid out on.

Nearly white paper, EB Garamond in dark French gray, one title, one line of credit, and the largest
map that fits a standard print size.
"""

import argparse
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PAPER = (252, 250, 244)     # a step off bright white: seen beside a white mat, not on its own
INK = (72, 75, 89)          # dark French gray
MUTED = (112, 115, 129)     # the same gray, lighter, for sources and notes
HAIRLINE = (190, 192, 200)

FONT_DIR = Path(__file__).parent / "fonts"
OUTPUT = Path(__file__).resolve().parents[2] / "output" / "posters"


def font(size, weight=400, italic=False):
    """EB Garamond at a size in pixels; weight runs from 400 (regular) to 800."""
    path = FONT_DIR / ("EBGaramond-Italic.ttf" if italic else "EBGaramond.ttf")
    if not path.exists():
        raise FileNotFoundError(f"Poster font not found: {path}")
    face = ImageFont.truetype(str(path), round(size))
    face.set_variation_by_axes([weight])
    return face


class Sheet:
    """A blank sheet of the paper in a print size.

    Type sizes and margins are in thousandths of the page's width, and the same on every poster.
    """

    MARGIN, TITLE, ASIDE, KEY, CREDIT = 24, 62, 26, 14, 8.5
    TITLE_BASE, GAP = 68, 12     # the title's baseline, and the space between things

    def __init__(self, inches, unit):
        """inches is the (width, height) of the print, and unit the pixels in a thousandth of its width."""
        self.inches, self.unit = inches, unit
        self.tall = 1000 * inches[1] / inches[0]
        self.margin = self.px(self.MARGIN)
        self.image = Image.new("RGB", (self.px(1000), self.px(self.tall)), PAPER)
        self.draw = ImageDraw.Draw(self.image)

    def px(self, units):
        return round(units * self.unit)

    def font(self, units, weight=400, italic=False):
        return font(units * self.unit, weight, italic)

    def keys(self, y, items):
        """A line of (swatch image or color, words) from the left margin, with its middle at y."""
        x, face = self.margin, self.font(self.KEY)
        for swatch, words in items:
            if not isinstance(swatch, Image.Image):
                swatch = Image.new("RGB", (self.px(24), self.px(11)), swatch)
            self.image.paste(swatch, (round(x), round(y - swatch.height / 2)))
            x += swatch.width + self.px(7)
            self.draw.text((x, y), words, font=face, fill=INK, anchor="lm")
            x += self.draw.textlength(words, font=face) + self.px(22)
        if x - self.px(22) > self.image.width - self.margin:
            raise ValueError("The key is wider than the page")

    def finish(self, credit):
        """The sheet with its one line of credit."""
        face = self.font(self.CREDIT)
        if self.draw.textlength(credit, font=face) > self.image.width - 2 * self.margin:
            raise ValueError(f"The credit is wider than the page: {credit}")
        self.draw.text((self.margin, self.px(self.tall - self.MARGIN)), credit, font=face, fill=MUTED, anchor="ls")
        self.image.info["dpi"] = (self.image.width / self.inches[0],) * 2
        return self.image


class Page(Sheet):
    """A sheet holding a title and the largest picture that fits.

    Attributes:
        left, top, bottom: Where the picture lies on the page, in pixels.
        origin: Add it to a pixel of the render the picture was cut from to get the pixel of the page.
    """

    def __init__(self, inches, picture, title, aside="", below=0, widest=None, corner=(0, 0), fill=False):
        """
        Args:
            inches: (width, height) of the print.
            picture: Image, laid down at its own resolution. One with an alpha channel moves up
                until its skyline nears the title.
            aside: A few small words after the title.
            below: Height to keep free under the picture, above the credit.
            widest: Most width the picture may take. It then sits against the right margin.
            corner: The pixel of the render at the picture's top left, as cut_out returns.
            fill: Take rows off the top of the picture so that it reaches from margin to margin.
        """
        tall, room = 1000 * inches[1] / inches[0], 1000 - 2 * self.MARGIN
        ceiling = self.TITLE_BASE + 0.22 * self.TITLE + self.GAP
        floor = tall - self.MARGIN - 1.6 * self.CREDIT - below - self.GAP
        if fill:
            spare = max(0, int(np.ceil(picture.height - (floor - ceiling) * picture.width / room)))
            picture = picture.crop((0, spare, *picture.size))
            corner = (corner[0], corner[1] + spare)
        aside_at, end = self._heading_ends(title, aside)
        scale, left, top = self._fit(picture, min(room, widest or room), bool(widest), end, ceiling, floor)
        super().__init__(inches, 1 / scale)
        self.left, self.top = self.px(left), self.px(top)
        self.bottom = self.top + picture.height
        self.origin = np.array([self.left - corner[0], self.top - corner[1]])
        self.image.paste(picture, (self.left, self.top), picture if picture.mode == "RGBA" else None)
        base = self.px(self.TITLE_BASE)
        self.draw.text((self.margin - self.px(2.5), base), title, font=self.font(self.TITLE, 500), fill=INK, anchor="ls")
        self.draw.text((self.px(aside_at), base), aside, font=self.font(self.ASIDE), fill=INK, anchor="ls")

    def _heading_ends(self, title, aside):
        """Where the aside starts, and where the heading ends."""
        end = self.MARGIN + font(1000, 500).getlength(title) * self.TITLE / 1000
        start = end + 16
        return start, start + font(1000).getlength(aside) * self.ASIDE / 1000 if aside else end

    def _fit(self, picture, widest, to_the_right, heading_end, ceiling, floor):
        """The largest scale at which the picture fits, and its left and top."""
        skyline = np.zeros(picture.width)
        if picture.mode == "RGBA":
            solid = np.asarray(picture.getchannel("A")) > 0
            skyline = np.where(solid.any(axis=0), solid.argmax(axis=0), solid.shape[0])
        for wide in np.arange(widest, 200, -1.0):
            scale = wide / picture.width
            left = 1000 - self.MARGIN - wide if to_the_right else (1000 - wide) / 2
            under_heading = skyline[:max(1, round((heading_end + self.GAP - left) / scale))]
            top = max(self.MARGIN, ceiling - scale * under_heading.min())
            spare = floor - top - scale * picture.height
            if spare >= 0:
                return scale, left, top + spare / 2
        raise ValueError("No room for the picture on this page")


def lay_bands(image, lines, width, opacity, *, color=(255, 255, 255), shadow=0.0, hollow=0.0, round_ends=False):
    """Lay see-through bands with smooth edges along lines given in pixels.

    Args:
        color: A color, or an image as large as this one to take the color from.
        shadow: Opacity of a soft dark edge under the bands.
        hollow: Width of a part left out along the middle.
    """
    cap, join = ("round", "round") if round_ends else ("flat", "mitre")
    paths = [shapely.LineString(line).simplify(0.8) for line in lines]

    def band(wide):
        # As one shape, so that lines that meet have no seams between them
        return shapely.union_all(shapely.buffer(paths, wide / 2, cap_style=cap, join_style=join, mitre_limit=2))

    shape = shapely.difference(band(width), band(hollow)) if hollow else band(width)
    lay_shape(image, shape, opacity, color=color, shadow=shadow, blur=0.7 * width)


def lay_shape(image, shape, opacity, *, color=(255, 255, 255), shadow=0.0, blur=0.0):
    """Lay a see-through shape with smooth edges, given in pixels, over a soft dark edge of its own."""
    fine = 4      # drawn this much larger, then reduced
    mask = Image.new("L", (image.width * fine, image.height * fine))
    pen = ImageDraw.Draw(mask)
    for part in shapely.get_parts(shape):
        if part.geom_type != "Polygon":
            continue      # where two shapes only touch
        pen.polygon((shapely.get_coordinates(part.exterior) * fine).ravel().tolist(), fill=255)
        for hole in part.interiors:
            pen.polygon((shapely.get_coordinates(hole) * fine).ravel().tolist(), fill=0)
    mask = mask.resize(image.size, Image.BOX)
    if shadow:
        soft = mask.filter(ImageFilter.GaussianBlur(blur))
        image.paste((30, 12, 24), mask=soft.point(lambda v: round(v * shadow)))
    image.paste(color, mask=mask.point(lambda v: round(v * opacity)))


def poster_parser(doc, script, **settings):
    """The command line every poster has: its output folder, --compose-only, and a number for each setting."""
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / Path(script).stem)
    parser.add_argument("--compose-only", action="store_true", help="Lay out the last render again")
    for name, value in settings.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value, help=f"default {value}")
    return parser


def save_print(image, path):
    """Save a finished sheet with its print size, and a JPEG beside it for the lab."""
    path, dpi = Path(path), image.info["dpi"]
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, dpi=dpi)
    image.save(path.with_suffix(".jpg"), quality=96, subsampling=0, dpi=tuple(round(v) for v in dpi))
    print(f"Print: {path} {image.size[0]}x{image.size[1]} px, {image.size[0] / dpi[0]:.0f}x{image.size[1] / dpi[1]:.0f} in, "
          f"{dpi[0]:.0f} ppi")

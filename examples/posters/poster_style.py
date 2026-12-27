"""
The look the posters share, and the page they are laid out on.

Nearly white paper, small type in French gray like the edge of a USGS sheet, and the largest map that
fits a standard print size. Every map is one more look at the same ground at another time, so every
sheet has the same line of time at its foot, with a mark where that map belongs.
"""

import argparse
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

from terrain_maker.terrain.rock_ages import rock_ages, share_by_age

PAPER = (252, 250, 244)     # a step off bright white: seen beside a white mat, not on its own
INK = (72, 75, 89)          # dark French gray
MUTED = (112, 115, 129)     # the same gray, lighter, for sources and notes
FRENCH_GRAY = (128, 132, 150)      # lighter still, for the title and the lines around the map
HAIRLINE = (190, 192, 200)
TODAY, ICE_AGE = 2026, 20_000      # the year, and how many years ago the ice was largest
BACK = 500_000_000                  # how many years the line of time goes back
ROCK_RGB = (172, 176, 190)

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
    """A sheet of the paper in a print size, with what every poster has around its picture.

    The title is at the top left and the place at the top right. Along the bottom runs one line of
    time, from the ice age to today, with a mark at the time the map shows. All of it is measured in
    inches, so it is the same on every size of print: hang them with their bottoms level, and the
    line goes on from one to the next. On the line stands the rock of the place: how much of the land
    is of each age, with all that is older than the line piled up at its start.
    """

    MARGIN, TITLE_BASE, LINE = 0.62, 0.94, 1.15      # LINE is the height of the line above the bottom
    TITLE, PLACE, KEY, SMALL, CREDIT = 0.41, 0.28, 0.27, 0.25, 0.17      # sizes of type
    GAP, KEY_ROOM = 0.32, 0.42
    ROCK, FLOOR = 0.55, LINE + 0.42      # the height of the rock on the line; everything else ends above the floor

    def __init__(self, inches, ppi, title, where, when, words="", rocks=None):
        """
        Args:
            inches: (width, height) of the print.
            where: (latitude, longitude) of the place.
            when: The year the map shows, a (first, last) pair of years, or None for a map of no one time.
            words: What to write at the mark.
            rocks: The Rocks of the place, from rock_ages.
        """
        self.inches, self.ppi, self.rocks = inches, ppi, rocks
        self.margin = self.inch(self.MARGIN)
        self.image = Image.new("RGB", (self.inch(inches[0]), self.inch(inches[1])), PAPER)
        self.draw = ImageDraw.Draw(self.image)
        self.line, self.floor = (self.image.height - self.inch(up) for up in (self.LINE, self.FLOOR))
        right, base = self.image.width - self.margin, self.inch(self.TITLE_BASE)
        face, apart = self.type(self.TITLE, 500), 0.21 * self.TITLE * self.ppi
        x = self.margin
        for letter in title.upper():
            self.draw.text((x, base), letter, font=face, fill=FRENCH_GRAY, anchor="ls")
            x += face.getlength(letter) + apart
        self.draw.text((right, base), degrees(*where), font=self.type(self.PLACE), fill=FRENCH_GRAY, anchor="rs")
        if rocks is not None:
            self._draw_rocks(rocks)
        self._draw_time(when, words)

    def inch(self, inches):
        """Inches in pixels."""
        return round(inches * self.ppi)

    def px(self, units):
        """Thousandths of the page's width in pixels, for what is drawn on the picture."""
        return round(units * self.image.width / 1000)

    def type(self, inches, weight=400, italic=False):
        return font(inches * self.ppi, weight, italic)

    def font(self, units, weight=400, italic=False):
        return font(units * self.image.width / 1000, weight, italic)

    def _draw_rocks(self, rocks):
        """The land by the age of its rock, as a shape that stands on the line of time."""
        wide, tall = self.image.width - 2 * self.margin, self.inch(self.ROCK)
        shares = share_by_age(rocks, lambda age: since(TODAY - 1e6 * age), wide)
        shares[-1], older = 0, shares[-1]
        shares = ndimage.gaussian_filter1d(shares, self.inch(0.1), mode="reflect")
        pile = self.inch(0.3)
        shares[-pile:] += older / pile
        shares = ndimage.gaussian_filter1d(shares, self.inch(0.04), mode="nearest")[::-1]
        up = np.arange(tall)[::-1, None]
        cover = np.clip(tall * shares / shares.max() - up, 0, 1)
        self.image.paste(ROCK_RGB, (self.margin, self.line - tall), Image.fromarray((255 * cover).astype(np.uint8)))

    def _draw_time(self, when, words):
        pen, inch, right = self.draw, self.inch, self.image.width - self.margin

        def along(year):
            return self.margin + (right - self.margin) * (1 - since(year))

        y, thick = self.line, max(1, inch(0.02))
        pen.rectangle([self.margin, y, right, y + thick - 1], fill=FRENCH_GRAY)
        tens = [10 ** n for n in range(1, 10) if 10 ** n < BACK]
        for ago in (0, *tens, BACK):
            x = min(along(TODAY - ago), right - thick)
            pen.rectangle([x, y - inch(0.12 if ago in (0, BACK) else 0.07), x + thick - 1, y], fill=FRENCH_GRAY)
        ends = [(f"{BACK / 1e6:g} million years ago", self.margin, "ls"), ("today", right, "rs")]
        face, base, half = self.type(self.SMALL), y + inch(0.32), inch(0.04)
        if when is not None:
            first, last = when if isinstance(when, tuple) else (when, when)
            if first == last:
                x = min(max(along(first), self.margin + half), right - half)
                pen.rectangle([x - half, y - inch(0.21), x + half, y + thick - 1], fill=INK)
            else:
                pen.rectangle([along(first), y - half + thick / 2, along(last), y + half + thick / 2], fill=INK)
            words = words or ("today" if first == TODAY else "")
            wide = face.getlength(words)
            x = min(max(along(first) - wide / 2, self.margin), right - wide)
            if words:
                pen.text((x, base), words, font=face, fill=INK, anchor="ls")
                # An end of the line keeps its name where there is room
                ends = [(name, at, anchor) for name, at, anchor in ends
                        if abs(at - np.clip(at, x, x + wide)) > face.getlength(name) + inch(0.2)]
        for name, at, anchor in ends:
            pen.text((at, base), name, font=face, fill=MUTED, anchor=anchor)

    def keys(self, items):
        """A row of (swatch image or color, words) above the rock."""
        x, y, face = self.margin, self.floor - self.inch(0.52), self.type(self.KEY)
        for swatch, words in items:
            if not isinstance(swatch, Image.Image):
                swatch = Image.new("RGB", (self.inch(0.46), self.inch(0.2)), swatch)
            self.image.paste(swatch, (round(x), round(y - swatch.height / 2)))
            x += swatch.width + self.inch(0.14)
            self.draw.text((x, y), words, font=face, fill=INK, anchor="lm")
            x += self.draw.textlength(words, font=face) + self.inch(0.45)
        if x - self.inch(0.45) > self.image.width - self.margin:
            raise ValueError("The key is wider than the page")

    def finish(self, credit):
        """The sheet with its credit on one line, and what the rock means after it, or below it for want of room."""
        face, room = self.type(self.CREDIT), self.image.width - 2 * self.margin
        lines = [credit]
        if self.rocks is not None:
            note = "Gray: the land by the age of its rock (USGS)."
            both = f"{credit} {note}"
            lines = [both] if self.draw.textlength(both, font=face) <= room else [credit, note]
        for i, line in enumerate(lines):
            if self.draw.textlength(line, font=face) > room:
                raise ValueError(f"The credit is wider than the page: {line}")
            self.draw.text((self.margin, self.line + self.inch(0.62 + 0.21 * i)), line, font=face, fill=MUTED, anchor="ls")
        self.image.info["dpi"] = (self.image.width / self.inches[0],) * 2
        return self.image


class Page(Sheet):
    """A sheet with the largest picture that fits.

    Attributes:
        left, top, bottom: Where the picture lies on the page, in pixels.
        origin: Add it to a pixel of the render the picture was cut from to get the pixel of the page.
    """

    def __init__(self, inches, picture, title, where, when, words="", below=0.0, corner=(0, 0), fill=False,
                 rocks=None):
        """
        Args:
            picture: Image, laid down at its own resolution.
            below: Inches to keep free under the picture, above the rock.
            corner: The pixel of the render at the picture's top left, as cut_out returns.
            fill: Take rows off the top of the picture so that it reaches from margin to margin.
            The others are a Sheet's.
        """
        ceiling = self.TITLE_BASE + self.GAP
        wide, tall = inches[0] - 2 * self.MARGIN, inches[1] - self.FLOOR - self.GAP - below - ceiling
        if tall <= 0:
            raise ValueError("No room for the picture on this page")
        if fill:
            spare = max(0, int(np.ceil(picture.height - tall * picture.width / wide)))
            picture = picture.crop((0, spare, *picture.size))
            corner = (corner[0], corner[1] + spare)
        super().__init__(inches, max(picture.width / wide, picture.height / tall), title, where, when, words, rocks)
        self.left = (self.image.width - picture.width) // 2
        self.top = self.inch(ceiling) + max(0, self.inch(tall) - picture.height) // 2
        self.bottom = self.top + picture.height
        self.origin = np.array([self.left - corner[0], self.top - corner[1]])
        self.image.paste(picture, (self.left, self.top), picture if picture.mode == "RGBA" else None)


def since(year):
    """How far back a year is on the line of time: 0 today, 1 at its start, and more before that.

    The scale is a logarithm that starts at 20 years.
    """
    return np.log1p(np.maximum(TODAY - year, 0) / 20) / np.log1p(BACK / 20)


def rocks_of(box, **options):
    """The rock_ages of a (south, west, north, east) box, for a Sheet; kept in the data folder."""
    name = "_".join(f"{edge:g}" for edge in box)
    return rock_ages(box, OUTPUT.parents[1] / "data" / "rocks" / f"{name}.json", **options)


def degrees(lat, lon):
    """A place in degrees and minutes."""
    def one(value, positive, negative):
        whole, minutes = divmod(round(abs(value) * 60), 60)
        return f"{whole}\N{DEGREE SIGN}{minutes:02d}\N{PRIME} {positive if value >= 0 else negative}"
    return f"{one(lat, 'N', 'S')}   {one(lon, 'E', 'W')}"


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

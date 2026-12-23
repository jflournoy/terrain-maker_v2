"""The look every San Diego poster shares: nearly white paper, and EB Garamond in dark French gray."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAPER = (252, 250, 244)     # a step off bright white: seen beside a white mat, not on its own
INK = (72, 75, 89)          # dark French gray
MUTED = (112, 115, 129)     # the same gray, lighter, for sources and notes
HAIRLINE = (190, 192, 200)

FONT_DIR = Path(__file__).parent / "fonts"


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
    TITLE_BASE, GAP = 68, 12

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
    """A sheet of the paper in a print size, holding a title and the largest picture that fits."""

    @classmethod
    def room(cls, inches, below=0):
        """Where a picture under the title may start and must end, in thousandths of the width."""
        floor = 1000 * inches[1] / inches[0] - cls.MARGIN - 1.6 * cls.CREDIT - below - cls.GAP
        return cls.TITLE_BASE + 0.22 * cls.TITLE + cls.GAP, floor

    @classmethod
    def spare_rows(cls, inches, picture, below=0):
        """Rows to take off a flat map so that it fills the page from margin to margin."""
        start, floor = cls.room(inches, below)
        return max(0, int(np.ceil(picture.height - (floor - start) * picture.width / (1000 - 2 * cls.MARGIN))))

    def __init__(self, inches, picture, title, aside="", below=0, widest=None):
        """The heading is drawn here; the caller pastes picture, at its own resolution, at (left, top).

        Args:
            inches: (width, height) of the print.
            picture: Image to make room for. One with an alpha channel moves up until its
                skyline nears the title.
            aside: A few small words after the title.
            below: Height to keep free under the picture, above the credit.
            widest: Most width the picture may take. It then sits against the right margin.
        """
        room = 1000 - 2 * self.MARGIN
        end = self.MARGIN + font(1000, 500).getlength(title) * self.TITLE / 1000
        aside_at = end + 16
        if aside:
            end = aside_at + font(1000).getlength(aside) * self.ASIDE / 1000
        under_title, floor = self.room(inches, below)
        sky = np.zeros(picture.width)
        if picture.mode == "RGBA":
            solid = np.asarray(picture.getchannel("A")) > 0
            sky = np.where(solid.any(axis=0), solid.argmax(axis=0), solid.shape[0])
        for wide in np.arange(min(room, widest or room), 200, -1.0):
            scale = wide / picture.width
            left = 1000 - self.MARGIN - wide if widest else (1000 - wide) / 2
            under = sky[:max(1, round((end + self.GAP - left) / scale))]
            top = max(self.MARGIN, under_title - scale * under.min())
            if top + scale * picture.height <= floor:
                break
        else:
            raise ValueError(f"No room for the picture on a {inches[0]}x{inches[1]} page")
        # Whatever height is left over goes evenly above and below the picture
        top += (floor - top - scale * picture.height) / 2
        super().__init__(inches, 1 / scale)
        self.left, self.top = self.px(left), self.px(top)
        self.bottom = self.top + picture.height
        base = self.px(self.TITLE_BASE)
        self.draw.text((self.margin - self.px(2.5), base), title, font=self.font(self.TITLE, 500), fill=INK, anchor="ls")
        self.draw.text((self.px(aside_at), base), aside, font=self.font(self.ASIDE), fill=INK, anchor="ls")


def save_print(image, path):
    """Save a finished sheet with its print size, and a JPEG beside it for the lab."""
    path, dpi = Path(path), image.info["dpi"]
    image.save(path, dpi=dpi)
    image.save(path.with_suffix(".jpg"), quality=96, subsampling=0, dpi=tuple(round(v) for v in dpi))
    print(f"Print: {path} {image.size[0]}x{image.size[1]} px, {image.size[0] / dpi[0]:.0f}x{image.size[1] / dpi[1]:.0f} in, "
          f"{dpi[0]:.0f} ppi")

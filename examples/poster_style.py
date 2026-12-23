"""The look every San Diego poster shares: nearly white paper, and EB Garamond in dark French gray."""

from pathlib import Path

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


class Page:
    """A sheet of the paper with the shared margins and type sizes, all in thousandths of its width.

    Every poster is laid out with the same numbers, so side by side they line up at any size.
    """

    MARGIN, TITLE, SUBTITLE, KEY, NOTE = 50, 70, 20, 15.5, 11.5
    FOOT = 600      # room under the picture, until finish() trims it

    def __init__(self, width, body, subtitle=""):
        """body and width are in pixels; subtitle's lines set where the body starts (self.top)."""
        self.unit = width / 1000
        self.margin = self.px(self.MARGIN)
        self.lines = subtitle.split("\n") if subtitle else []
        self.top = self.px(112 + 28 * len(self.lines) + (14 if self.lines else 0))
        self.bottom = self.top + body
        self.image = Image.new("RGB", (width, self.bottom + self.px(self.FOOT)), PAPER)
        self.draw = ImageDraw.Draw(self.image)

    @classmethod
    def around(cls, picture_width, body, subtitle=""):
        """A page whose margins just hold a picture of this width."""
        return cls(round(picture_width / (1 - 2 * cls.MARGIN / 1000)), body, subtitle)

    def px(self, units):
        return round(units * self.unit)

    def font(self, units, weight=400, italic=False):
        return font(units * self.unit, weight, italic)

    def heading(self, title):
        self.draw.text((self.margin - self.px(3), self.px(92)), title, font=self.font(self.TITLE, 500), fill=INK, anchor="ls")
        for i, line in enumerate(self.lines):
            self.draw.text((self.margin, self.px(134 + 28 * i)), line, font=self.font(self.SUBTITLE), fill=INK, anchor="ls")

    def finish(self, y, notes):
        """The finished sheet: notes in small print from y down, trimmed to the same foot on every poster."""
        face, width = self.font(self.NOTE), self.image.width - 2 * self.margin
        for paragraph in notes.split("\n"):
            line = ""
            for word in [*paragraph.split(), None]:
                longer = f"{line} {word}".strip()
                if word is not None and self.draw.textlength(longer, font=face) <= width:
                    line = longer
                    continue
                self.draw.text((self.margin, y), line, font=face, fill=MUTED)
                y += self.px(1.45 * self.NOTE)
                line = word
        height = round(y + self.px(26))
        if height > self.image.height:
            raise ValueError(f"The notes run past the foot of the page by {height - self.image.height} px")
        return self.image.crop((0, 0, self.image.width, height))

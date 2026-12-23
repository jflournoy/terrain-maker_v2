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


class Page:
    """A sheet of the paper with the shared margins and type sizes, all in thousandths of its width.

    Every poster is laid out with the same numbers, so side by side they line up at any size.
    """

    MARGIN, TITLE, SUBTITLE, KEY, NOTE = 30, 70, 20, 15.5, 11.5
    TITLE_BASE, SUBTITLE_BASE, LEADING, GAP = 75, 116, 26, 14
    FOOT = 600      # room under the picture, until finish() trims it

    def __init__(self, width, picture, title="", subtitle=""):
        """A page width pixels wide with a heading, and its picture against the right margin.

        picture is only measured here; the caller pastes it at (self.left, self.top). One with an
        alpha channel is moved up until its skyline nears the words.
        """
        self.unit = width / 1000
        self.margin = self.px(self.MARGIN)
        self.title, self.lines = title, subtitle.split("\n") if subtitle else []
        words = [(self.TITLE_BASE + 0.25 * self.TITLE, self.font(self.TITLE, 500).getlength(title))] if title else []
        words += [(self.SUBTITLE_BASE + self.LEADING * i + 0.25 * self.SUBTITLE, self.font(self.SUBTITLE).getlength(line))
                  for i, line in enumerate(self.lines)]
        gap = self.px(self.GAP)
        self.left = width - self.margin - picture.width
        self.top = max([self.margin, *(self.px(low) + gap for low, _ in words)])
        if picture.mode == "RGBA":
            solid = np.asarray(picture.getchannel("A")) > 0
            sky = np.where(solid.any(axis=0), solid.argmax(axis=0), solid.shape[0])
            self.top = self.margin
            for low, length in words:
                under = sky[:max(0, round(self.margin + length + gap - self.left))]
                if len(under):
                    self.top = max(self.top, self.px(low) + gap - int(under.min()))
        self.bottom = self.top + picture.height
        self.image = Image.new("RGB", (width, self.bottom + self.px(self.FOOT)), PAPER)
        self.draw = ImageDraw.Draw(self.image)

    @classmethod
    def around(cls, picture, title="", subtitle=""):
        """A page whose margins just hold this picture."""
        return cls(round(picture.width / (1 - 2 * cls.MARGIN / 1000)), picture, title, subtitle)

    def px(self, units):
        return round(units * self.unit)

    def font(self, units, weight=400, italic=False):
        return font(units * self.unit, weight, italic)

    def heading(self):
        self.draw.text((self.margin - self.px(3), self.px(self.TITLE_BASE)), self.title, font=self.font(self.TITLE, 500),
                       fill=INK, anchor="ls")
        for i, line in enumerate(self.lines):
            self.draw.text((self.margin, self.px(self.SUBTITLE_BASE + self.LEADING * i)), line,
                           font=self.font(self.SUBTITLE), fill=INK, anchor="ls")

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
        height = round(y + self.px(18))
        if height > self.image.height:
            raise ValueError(f"The notes run past the foot of the page by {height - self.image.height} px")
        return self.image.crop((0, 0, self.image.width, height))

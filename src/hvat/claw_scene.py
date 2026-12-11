"""Композиция пиксельной сцены HVAT в логическом разрешении."""

from pathlib import Path

from PIL import Image, ImageDraw

ASSETS = Path(__file__).with_name("assets")
SIZE = (240, 160)
SCALE = 2


def grab_frame(elapsed, awarded):
    if elapsed < 0.24:
        return "open", round(48 + 34 * elapsed / 0.24)
    if elapsed < 0.38:
        return "closing", 82
    if elapsed < 0.66:
        return "prize" if awarded else "closing", round(82 - 34 * (elapsed - 0.38) / 0.28)
    return "open", 48


class ClawScene:
    def __init__(self, events=()):
        self.extent = max(3, max((abs(row["x"]) for row in events), default=0))
        self.base = self.load("cabinet")
        draw = ImageDraw.Draw(self.base)
        for x in range(-self.extent, self.extent + 1):
            slot = self.coordinate(x)
            draw.point((slot, 46), fill="#a2c6bd")
        toys = {name: self.load(f"toy-{name}") for name in ("bear", "frog", "rocket", "star")}
        pile = (
            ("rocket", 44, 86), ("star", 72, 91), ("frog", 104, 85), ("bear", 143, 87),
            ("rocket", 171, 87), ("bear", 58, 93), ("frog", 87, 94), ("star", 118, 94),
            ("rocket", 134, 93), ("frog", 162, 94),
        )
        for name, x, y in pile:
            draw.ellipse((x + 1, y + 18, x + 23, y + 24), fill="#294a58")
            self.base.alpha_composite(toys[name], (x, y))
        self.frames = {name: self.load(f"claw-{name}") for name in ("open", "closing", "prize")}

    @staticmethod
    def load(name):
        with Image.open(ASSETS / f"{name}.png") as sprite:
            return sprite.convert("RGBA")

    def coordinate(self, position):
        return 47 + round(146 * (position + self.extent) / (2 * self.extent))

    def render(self, position=0, frame="open", y=48):
        image = self.base.copy()
        x = self.coordinate(position)
        ImageDraw.Draw(image).line((x, 43, x, y + 4), fill="#ffdc8c", width=2)
        image.alpha_composite(self.frames[frame], (x - 12, y))
        return image.resize((SIZE[0] * SCALE, SIZE[1] * SCALE), Image.Resampling.NEAREST)

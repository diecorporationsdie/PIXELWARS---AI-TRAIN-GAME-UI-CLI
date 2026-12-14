"""Space theme for the PixelWars control desk.

Everything visual lives here so the viewer stays about layout and behaviour:
a drifting starfield, nebula clouds, glass panels, glowing borders and a small
text kit. All surfaces are built once and reused, so drawing a frame stays cheap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
SPACE_VOID: tuple[int, int, int] = (6, 7, 14)
SPACE_DEEP: tuple[int, int, int] = (10, 12, 24)
SPACE_PANEL: tuple[int, int, int] = (17, 20, 36)
SPACE_PANEL_HI: tuple[int, int, int] = (24, 28, 50)
SPACE_EDGE: tuple[int, int, int] = (52, 62, 104)
SPACE_EDGE_HI: tuple[int, int, int] = (92, 118, 190)

NEBULA_VIOLET: tuple[int, int, int] = (86, 52, 148)
NEBULA_CYAN: tuple[int, int, int] = (28, 96, 132)
NEBULA_MAGENTA: tuple[int, int, int] = (128, 44, 104)

TEXT_BRIGHT: tuple[int, int, int] = (232, 238, 255)
TEXT_NORMAL: tuple[int, int, int] = (176, 188, 218)
TEXT_DIM: tuple[int, int, int] = (118, 130, 165)
TEXT_FAINT: tuple[int, int, int] = (78, 88, 118)

ACCENT: tuple[int, int, int] = (96, 176, 255)
ACCENT_SOFT: tuple[int, int, int] = (58, 108, 180)
SUCCESS: tuple[int, int, int] = (96, 226, 158)
WARNING: tuple[int, int, int] = (248, 200, 96)
DANGER: tuple[int, int, int] = (248, 104, 120)
PLASMA: tuple[int, int, int] = (196, 132, 255)

#: Cell colours per ``(owner, type)``.
#:
#: Types: 0 none, 1 farm, 2 crystal, 3 soldier, 4 raider, 5 turret, 6 base.
#: P0 uses the green/cyan family, P1 the red/magenta family, so ownership is
#: readable from hue alone even before the frame is drawn.
CELL_COLORS: dict[tuple[int, int], tuple[int, int, int]] = {
    (0, 0): (22, 25, 40),
    # P0 — cool green / cyan
    (1, 1): (64, 214, 128),   # farm
    (1, 2): (74, 176, 255),   # crystal
    (1, 3): (140, 255, 196),  # soldier
    (1, 4): (44, 226, 226),   # raider (siege)
    (1, 5): (168, 214, 96),   # turret (defence)
    (1, 6): (255, 226, 120),  # base
    # P1 — warm red / magenta
    (2, 1): (196, 74, 96),    # farm
    (2, 2): (148, 92, 232),   # crystal
    (2, 3): (255, 148, 148),  # soldier
    (2, 4): (255, 96, 196),   # raider (siege)
    (2, 5): (226, 132, 88),   # turret (defence)
    (2, 6): (255, 176, 96),   # base
}

#: Distinct outline colour per owner. Every owned cell is framed with this, so
#: it is always obvious which blocks belong to which side.
OWNER_FRAME: dict[int, tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (0, 255, 190),    # P0 frame: electric mint
    2: (255, 40, 120),   # P1 frame: hot magenta
}

#: Dark separator drawn under the owner frame so it reads on any fill.
FRAME_SHADOW: tuple[int, int, int] = (8, 10, 18)

#: Faint fill used behind each owner's territory tint.
OWNER_TINT: dict[int, tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (16, 46, 34),
    2: (52, 18, 32),
}

#: Glow colour used behind each owner's cells.
OWNER_GLOW: dict[int, tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (70, 240, 170),
    2: (255, 86, 140),
}

#: Glyph drawn on top of each building type (ASCII, so it always renders).
TYPE_GLYPHS: dict[int, str] = {
    1: "F",   # farm
    2: "C",   # crystal
    3: "S",   # soldier
    4: "R",   # raider
    5: "T",   # turret
    6: "B",   # base
}


@dataclass
class Star:
    """One star in the drifting field.

    Attributes:
        x: Horizontal position in pixels.
        y: Vertical position in pixels.
        speed: Downward drift in pixels per second.
        size: Radius in pixels (1..2).
        brightness: Base alpha multiplier in ``[0.2, 1]``.
        phase: Twinkle phase offset.
    """

    x: float
    y: float
    speed: float
    size: int
    brightness: float
    phase: float


class Starfield:
    """A parallax starfield with twinkle, sized to the window.

    Attributes:
        width: Window width.
        height: Window height.
        stars: The star list.
    """

    def __init__(self, width: int, height: int, count: int = 160, seed: int = 7) -> None:
        """Create the field.

        Args:
            width: Window width in pixels.
            height: Window height in pixels.
            count: Number of stars.
            seed: Deterministic seed so the sky is stable between runs.
        """
        import random

        rng = random.Random(seed)
        self.width = width
        self.height = height
        self.stars: list[Star] = [
            Star(
                x=rng.uniform(0, width),
                y=rng.uniform(0, height),
                speed=rng.uniform(3.0, 16.0),
                size=1 if rng.random() < 0.72 else 2,
                brightness=rng.uniform(0.25, 1.0),
                phase=rng.uniform(0.0, math.tau),
            )
            for _ in range(count)
        ]

    def update(self, dt: float) -> None:
        """Advance the drift.

        Args:
            dt: Seconds since the previous frame.
        """
        for star in self.stars:
            star.y += star.speed * dt
            if star.y > self.height:
                star.y -= self.height

    def draw(self, surf: Any, pygame: Any, t: float) -> None:
        """Render every star.

        Args:
            surf: Target surface.
            pygame: The pygame module.
            t: Seconds since start, used for the twinkle.
        """
        for star in self.stars:
            twinkle = 0.65 + 0.35 * math.sin(t * 2.0 + star.phase)
            value = int(150 + 105 * star.brightness * twinkle)
            value = max(60, min(255, value))
            color = (value, value, min(255, value + 20))
            surf.fill(color, (int(star.x), int(star.y), star.size, star.size))


def draw_vertical_gradient(
    surf: Any,
    rect: tuple[int, int, int, int],
    top: tuple[int, int, int],
    bottom: tuple[int, int, int],
) -> None:
    """Fill ``rect`` with a vertical gradient.

    Args:
        surf: Target surface.
        rect: ``(x, y, w, h)`` region.
        top: Colour at the top edge.
        bottom: Colour at the bottom edge.
    """
    x, y, w, h = rect
    if h <= 0:
        return
    for row in range(h):
        ratio = row / max(1, h - 1)
        color = (
            int(top[0] + (bottom[0] - top[0]) * ratio),
            int(top[1] + (bottom[1] - top[1]) * ratio),
            int(top[2] + (bottom[2] - top[2]) * ratio),
        )
        surf.fill(color, (x, y + row, w, 1))


def draw_nebula(surf: Any, pygame: Any, rect: tuple[int, int, int, int], t: float) -> None:
    """Draw soft nebula clouds inside ``rect``.

    Concentric alpha-blended circles fake a cheap blur without per-pixel work.

    Args:
        surf: Target surface.
        pygame: The pygame module.
        rect: Region to fill.
        t: Seconds since start, used for a slow drift.
    """
    x, y, w, h = rect
    clouds = (
        (0.22, 0.28, 0.30, NEBULA_VIOLET, 0.0),
        (0.78, 0.22, 0.26, NEBULA_CYAN, 1.7),
        (0.60, 0.82, 0.34, NEBULA_MAGENTA, 3.1),
        (0.12, 0.78, 0.24, NEBULA_CYAN, 4.6),
    )
    layer = pygame.Surface((w, h), pygame.SRCALPHA)
    for cx, cy, size, color, phase in clouds:
        drift_x = math.sin(t * 0.05 + phase) * w * 0.02
        drift_y = math.cos(t * 0.04 + phase) * h * 0.02
        center = (int(w * cx + drift_x), int(h * cy + drift_y))
        radius = int(min(w, h) * size)
        steps = 14
        for step in range(steps, 0, -1):
            ratio = step / steps
            alpha = int(10 * (1.0 - ratio) + 2)
            pygame.draw.circle(
                layer, (*color, alpha), center, max(1, int(radius * ratio))
            )
    surf.blit(layer, (x, y))


def draw_panel(
    surf: Any,
    pygame: Any,
    rect: Any,
    *,
    fill: tuple[int, int, int] = SPACE_PANEL,
    edge: tuple[int, int, int] = SPACE_EDGE,
    radius: int = 10,
    glow: bool = False,
    glow_color: tuple[int, int, int] = ACCENT,
) -> None:
    """Draw a glass panel with an optional outer glow.

    Args:
        surf: Target surface.
        pygame: The pygame module.
        rect: Panel rectangle.
        fill: Background colour.
        edge: Border colour.
        radius: Corner radius.
        glow: Draw a soft glow around the border.
        glow_color: Colour of that glow.
    """
    if glow:
        for offset in range(6, 0, -1):
            alpha = 26 - offset * 3
            if alpha <= 0:
                continue
            layer = pygame.Surface((rect.width + offset * 4, rect.height + offset * 4), pygame.SRCALPHA)
            pygame.draw.rect(
                layer,
                (*glow_color, alpha),
                (offset * 2, offset * 2, rect.width, rect.height),
                width=2,
                border_radius=radius,
            )
            surf.blit(layer, (rect.x - offset * 2, rect.y - offset * 2))
    pygame.draw.rect(surf, fill, rect, border_radius=radius)
    pygame.draw.rect(surf, edge, rect, width=1, border_radius=radius)


def draw_progress_bar(
    surf: Any,
    pygame: Any,
    rect: Any,
    ratio: float,
    *,
    color: tuple[int, int, int] = ACCENT,
    background: tuple[int, int, int] = (30, 34, 54),
    radius: int = 4,
) -> None:
    """Draw a horizontal progress bar.

    Args:
        surf: Target surface.
        pygame: The pygame module.
        rect: Bar rectangle.
        ratio: Fill ratio in ``[0, 1]``.
        color: Fill colour.
        background: Track colour.
        radius: Corner radius.
    """
    pygame.draw.rect(surf, background, rect, border_radius=radius)
    filled = int(rect.width * max(0.0, min(1.0, ratio)))
    if filled > 2:
        pygame.draw.rect(surf, color, (rect.x, rect.y, filled, rect.height), border_radius=radius)


def draw_sparkline(
    surf: Any,
    pygame: Any,
    rect: Any,
    values: Sequence[float],
    *,
    color: tuple[int, int, int] = SUCCESS,
    baseline: float | None = None,
    draw_background: bool = True,
) -> None:
    """Draw a tiny line chart of ``values`` inside ``rect``.

    Several series can share one chart: pass ``draw_background=False`` for every
    call after the first, otherwise the later calls paint over the earlier lines.

    Args:
        surf: Target surface.
        pygame: The pygame module.
        rect: Chart area.
        values: Series to plot, oldest first.
        color: Line colour.
        baseline: Optional horizontal reference line value.
        draw_background: Whether to clear the chart area first.
    """
    if draw_background:
        pygame.draw.rect(surf, (14, 17, 30), rect, border_radius=4)
    if len(values) < 2:
        return

    # Adaptive vertical scale: when the series barely moves, zoom into its own
    # range (with padding) so the trend is readable; when it spans a real range,
    # anchor to [0, 1] so the absolute fitness stays honest.
    data_low = min(values)
    data_high = max(values)
    if data_high - data_low < 0.35:
        padding = max(0.05, (data_high - data_low) * 0.25)
        low = max(0.0, data_low - padding)
        high = min(1.0, data_high + padding)
        if high - low < 0.12:
            low = max(0.0, (data_low + data_high) / 2 - 0.06)
            high = min(1.0, low + 0.12)
    else:
        low = 0.0
        high = 1.0
    span = max(1e-6, high - low)

    def to_y(value: float) -> int:
        """Map a fitness value onto the chart's vertical pixel range."""
        ratio = (value - low) / span
        return rect.bottom - 4 - int((rect.height - 8) * ratio)

    points: list[tuple[int, int]] = []
    for index, value in enumerate(values):
        px = rect.x + 2 + int((rect.width - 4) * index / (len(values) - 1))
        points.append((px, to_y(value)))
    pygame.draw.lines(surf, color, False, points, 2)
    for point in points:
        pygame.draw.rect(surf, color, (point[0] - 1, point[1] - 1, 2, 2))
    if baseline is not None:
        py = to_y(baseline)
        pygame.draw.line(surf, (60, 70, 100), (rect.x + 2, py), (rect.right - 2, py), 1)


def draw_check(surf: Any, pygame: Any, center: tuple[int, int], color: tuple[int, int, int]) -> None:
    """Draw a small check mark.

    Args:
        surf: Target surface.
        pygame: The pygame module.
        center: Marker centre.
        color: Line colour.
    """
    cx, cy = center
    pygame.draw.lines(surf, color, False, [(cx - 5, cy), (cx - 1, cy + 4), (cx + 5, cy - 5)], 2)


def draw_pulse_dot(
    surf: Any,
    pygame: Any,
    center: tuple[int, int],
    color: tuple[int, int, int],
    phase: float,
    *,
    base_radius: int = 4,
) -> None:
    """Draw a pulsing dot used for running battles.

    Args:
        surf: Target surface.
        pygame: The pygame module.
        center: Dot centre.
        color: Dot colour.
        phase: Time value driving the pulse.
        base_radius: Radius at the smallest point of the pulse.
    """
    pulse = 0.5 + 0.5 * abs(((phase * 1.4) % 2.0) - 1.0)
    pygame.draw.circle(surf, color, center, base_radius + int(2 * pulse))
    halo = tuple(min(255, c + 40) for c in color)
    pygame.draw.circle(surf, halo, center, max(1, base_radius - 1))


class TextKit:
    """Cached text rendering with a consistent font family.

    Attributes:
        font: Body font.
        small: Small font.
        tiny: Tiny font.
        title: Section title font.
        big: Headline font.
    """

    def __init__(self, pygame: Any, family: str = "consolas") -> None:
        """Create the fonts.

        Args:
            pygame: The pygame module (already initialised).
            family: Preferred system font family.
        """
        def make(size: int) -> Any:
            try:
                return pygame.font.SysFont(family, size)
            except Exception:  # pragma: no cover - depends on the environment
                return pygame.font.Font(None, size)

        self.font = make(16)
        self.small = make(13)
        self.tiny = make(11)
        self.title = make(18)
        self.big = make(24)
        self._cache: dict[tuple[str, int, tuple[int, int, int]], Any] = {}
        self._fonts = {0: self.tiny, 1: self.small, 2: self.font, 3: self.title, 4: self.big}

    def render(
        self,
        text: str,
        color: tuple[int, int, int],
        size: int = 2,
    ) -> Any:
        """Return a cached surface for ``text``.

        Args:
            text: String to render.
            color: RGB colour.
            size: Font slot: 0 tiny, 1 small, 2 body, 3 title, 4 big.
        """
        key = (text, size, color)
        surface = self._cache.get(key)
        if surface is None:
            font = self._fonts.get(size, self.font)
            surface = font.render(text, True, color)
            if len(self._cache) > 1200:
                self._cache.clear()
            self._cache[key] = surface
        return surface

    def draw(
        self,
        surf: Any,
        text: str,
        pos: tuple[int, int],
        color: tuple[int, int, int] = TEXT_NORMAL,
        size: int = 2,
    ) -> None:
        """Blit ``text`` at ``pos``.

        Args:
            surf: Target surface.
            text: String to render.
            pos: Top-left position.
            color: RGB colour.
            size: Font slot.
        """
        surf.blit(self.render(text, color, size), pos)

    def width(self, text: str, size: int = 2) -> int:
        """Return the pixel width of ``text``.

        Args:
            text: String to measure.
            size: Font slot.
        """
        return int(self._fonts.get(size, self.font).size(text)[0])

    def height(self, size: int = 2) -> int:
        """Return the line height of a font slot.

        Args:
            size: Font slot.
        """
        return int(self._fonts.get(size, self.font).get_height())

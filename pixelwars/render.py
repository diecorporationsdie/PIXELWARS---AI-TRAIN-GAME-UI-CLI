"""Optional rendering helpers: ASCII board, pygame window and GIF recording.

Everything here is optional: pygame is imported lazily so the rest of the project
works without it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .env import CRYSTAL, EMPTY, FARM, NONE, P0, P1, SOLDIER, PixelWars

#: Emoji glyphs per ``(owner, type)``; the empty cell uses a dark square.
EMOJI: dict[tuple[int, int], str] = {
    (EMPTY, NONE): "⬛",
    (P0, FARM): "🟩",
    (P0, CRYSTAL): "🟦",
    (P0, SOLDIER): "🟥",
    (1, FARM): "🟩",
    (2, FARM): "🟢",
    (2, CRYSTAL): "🔵",
    (2, SOLDIER): "🔴",
}

#: ASCII fallback letters per type; P1 is drawn lowercase.
LETTERS: dict[int, str] = {NONE: ".", FARM: "F", CRYSTAL: "C", SOLDIER: "S"}

#: RGB colours matching the spectator UI.
COLORS: dict[tuple[int, int], tuple[int, int, int]] = {
    (EMPTY, NONE): (30, 30, 30),
    (P0, FARM): (60, 200, 60),
    (P0, CRYSTAL): (60, 120, 240),
    (P0, SOLDIER): (240, 60, 60),
    (P1, FARM): (30, 120, 30),
    (P1, CRYSTAL): (30, 60, 150),
    (P1, SOLDIER): (150, 30, 30),
}


def _cell_glyph(owner: int, type_: int) -> str:
    """Return the emoji for a cell, falling back to a letter."""
    if owner == EMPTY or type_ == NONE:
        return EMOJI[(EMPTY, NONE)]
    glyph = EMOJI.get((owner, type_))
    if glyph is not None:
        return glyph
    letter = LETTERS.get(type_, "?")
    return letter if owner == P0 else letter.lower()


def render_ascii(env: PixelWars, action_log: Sequence[int] | None = None) -> str:
    """Render the board as coloured emoji rows.

    Args:
        env: Environment to render.
        action_log: Optional list of recent actions, appended as a footer.

    Returns:
        A multi-line string with the board, money and turn information.
    """
    lines: list[str] = []
    header = f"turn={env.turn} cur=P{env.cur} money=P0:{env.money[0]} P1:{env.money[1]}"
    lines.append(header)
    for r in range(env.config.grid):
        row = "".join(_cell_glyph(int(env.owner[r, c]), int(env.type[r, c])) for c in range(env.config.grid))
        lines.append(row)
    tiles0, tiles1 = env.tiles_pair()
    lines.append(f"tiles P0={tiles0} P1={tiles1} farm_timer={env.farm_timer}")
    if action_log:
        lines.append("actions: " + ",".join(str(a) for a in action_log[-12:]))
    return "\n".join(lines)


def render_ascii_plain(env: PixelWars) -> str:
    """Render the board with ASCII letters only (for terminals without emoji).

    Args:
        env: Environment to render.

    Returns:
        A multi-line ASCII board.
    """
    lines: list[str] = []
    for r in range(env.config.grid):
        row = ""
        for c in range(env.config.grid):
            owner = int(env.owner[r, c])
            type_ = int(env.type[r, c])
            if owner == EMPTY or type_ == NONE:
                row += "."
            else:
                letter = LETTERS.get(type_, "?")
                row += letter if owner == P0 else letter.lower()
        lines.append(row)
    return "\n".join(lines)


def replay_frames(actions: Sequence[int], seed: int = 0) -> list[dict[str, Any]]:
    """Replay a list of actions and return the board snapshot after each move.

    Args:
        actions: Alternating actions for P0 and P1.
        seed: Environment seed used when the replay was recorded.

    Returns:
        A list of :meth:`PixelWars.snapshot` dicts, one per action.
    """
    env = PixelWars(seed=seed)
    frames: list[dict[str, Any]] = [env.snapshot()]
    for action in actions:
        if env.done:
            break
        env.step(int(action))
        frames.append(env.snapshot())
    return frames


def _import_pygame() -> Any:
    """Import pygame lazily.

    Returns:
        The ``pygame`` module, or ``None`` when it is not installed.
    """
    try:
        import pygame  # noqa: F401  (imported for the side effect of checking availability)
    except Exception:  # pragma: no cover - depends on the environment
        return None
    return pygame


def render_pygame(
    replay: Sequence[dict[str, Any]] | dict[str, Any],
    cell: int = 40,
    fps: int = 6,
    title: str = "PixelWars",
) -> Any:
    """Show a replay in a small pygame window.

    Args:
        replay: Either a list of snapshots or a replay dict with a ``history``
            key (as produced by :mod:`pixelwars.ui.replay`).
        cell: Pixel size of one board cell.
        fps: Playback speed.
        title: Window caption.

    Returns:
        The ``pygame`` module when the window ran, or ``None`` when pygame is
        unavailable.
    """
    pygame = _import_pygame()
    if pygame is None:
        print("pygame is not installed; run `pip install pygame` to use the window renderer")
        return None

    frames = list(replay["history"]) if isinstance(replay, dict) else list(replay)
    if not frames:
        print("replay is empty; nothing to show")
        return None

    grid = len(frames[0]["owner"])
    pygame.init()
    screen = pygame.display.set_mode((grid * cell, grid * cell + 24))
    pygame.display.set_caption(title)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 14)
    index = 0
    paused = False

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_RIGHT:
                    index = min(index + 1, len(frames) - 1)
                    paused = True
                elif event.key == pygame.K_LEFT:
                    index = max(index - 1, 0)
                    paused = True

        if not paused and index < len(frames) - 1:
            index += 1

        frame = frames[index]
        screen.fill((20, 20, 20))
        for r, row in enumerate(frame["owner"]):
            for c, owner in enumerate(row):
                type_ = frame["type"][r][c]
                color = COLORS.get((int(owner), int(type_)), COLORS[(EMPTY, NONE)])
                pygame.draw.rect(screen, color, (c * cell, r * cell, cell - 1, cell - 1))
        label = font.render(f"turn {frame['turn']}  frame {index + 1}/{len(frames)}", True, (220, 220, 220))
        screen.blit(label, (4, grid * cell + 4))
        pygame.display.flip()
        clock.tick(fps)

    pygame.quit()
    return pygame


def record_gif(replay: Sequence[dict[str, Any]], path: str, fps: int = 6) -> str | None:
    """Save a replay as an animated GIF when ``imageio`` is available.

    Args:
        replay: Snapshots to render.
        path: Destination ``.gif`` path.
        fps: Playback speed.

    Returns:
        The written path, or ``None`` when neither pygame nor imageio is usable.
        A plain-text ASCII log is written next to the target as a fallback.
    """
    pygame = _import_pygame()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if pygame is None:
        _write_ascii_log(replay, target.with_suffix(".txt"))
        return None

    try:
        import imageio.v2 as imageio
    except Exception:  # pragma: no cover - depends on the environment
        _write_ascii_log(replay, target.with_suffix(".txt"))
        return None

    cell = 24
    grid = len(replay[0]["owner"])
    surface = pygame.Surface((grid * cell, grid * cell))
    frames = []
    for frame in replay:
        surface.fill((20, 20, 20))
        for r, row in enumerate(frame["owner"]):
            for c, owner in enumerate(row):
                type_ = frame["type"][r][c]
                color = COLORS.get((int(owner), int(type_)), COLORS[(EMPTY, NONE)])
                pygame.draw.rect(surface, color, (c * cell, r * cell, cell - 1, cell - 1))
        frames.append(pygame.surfarray.array3d(surface).swapaxes(0, 1))
    imageio.mimsave(str(target), frames, fps=fps)
    return str(target)


def _write_ascii_log(replay: Iterable[dict[str, Any]], path: Path) -> None:
    """Write an ASCII dump of ``replay`` as a fallback for :func:`record_gif`."""
    lines: list[str] = []
    for index, frame in enumerate(replay):
        lines.append(f"# frame {index} turn={frame['turn']}")
        for row in frame["owner"]:
            lines.append("".join("." if o == EMPTY else str(o) for o in row))
    path.write_text("\n".join(lines), encoding="utf-8")


def save_actions_json(path: str, actions: Sequence[int], seed: int = 0) -> None:
    """Persist a raw action log next to the training checkpoint.

    Args:
        path: Destination JSON path.
        actions: Recorded actions.
        seed: Environment seed the actions were played with.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"seed": seed, "actions": list(actions)}), encoding="utf-8")


def board_array(snapshot: dict[str, Any]) -> np.ndarray:
    """Convert a snapshot into an ``(grid, grid)`` array of ``(owner, type)`` ids.

    Args:
        snapshot: Dict produced by :meth:`PixelWars.snapshot`.

    Returns:
        An ``int8`` array where empty cells are ``0`` and buildings are encoded
        as ``owner * 4 + type`` for compact comparisons in tests.
    """
    owner = np.asarray(snapshot["owner"], dtype=np.int8)
    type_ = np.asarray(snapshot["type"], dtype=np.int8)
    return (owner * 4 + type_).astype(np.int8)

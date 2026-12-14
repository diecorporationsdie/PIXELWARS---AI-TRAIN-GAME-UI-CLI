"""The pygame control desk — a space-themed console for PixelWars.

Layout (1440x900)::

    +-------------+--------------------------------+------------------+
    |  BATTLES    |            ARENA               |   TRAINING       |
    |  sidebar    |         (big board)            |   console        |
    |  (280)      |                                |   (360)          |
    +-------------+--------------------------------+------------------+
    |                        control deck                             |
    +-----------------------------------------------------------------+

Design rules:

* There are **no top tabs**. The sidebar lists battles and always keeps the
  *live* one in view: the list follows the newest unfinished battle, so the
  running game can never scroll out of the window.
* The board always shows a battle that is actually being simulated. Selecting a
  finished battle is allowed, but the sidebar keeps a "LIVE" row pinned so one
  click returns to the action.
* The training console answers two questions at a glance: *how far along is this
  generation* and *how good is it getting*. A progress bar, ETA, counters and a
  sparkline of best/mean fitness cover both.

This module contains only presentation and input; simulation lives in
:class:`~pixelwars.ui.battle.Battle`, scheduling in
:class:`~pixelwars.ui.arena.Arena`, training in
:class:`~pixelwars.ui.trainer.Trainer`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..env import BASE, CRYSTAL, EMPTY, FARM, NONE, P0, P1, RAIDER, SOLDIER, TURRET
from . import theme
from .arena import Arena
from .battle import Battle
from .replay import save_replay
from .roster import Roster, list_weight_files

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
WINDOW_WIDTH: int = 1440
WINDOW_HEIGHT: int = 900
FPS: int = 60

MARGIN: int = 20
HEADER_HEIGHT: int = 54

#: Content band between the header and the deck.
CONTENT_TOP: int = HEADER_HEIGHT + 8
CONTENT_HEIGHT: int = 674

SIDEBAR_RECT: tuple[int, int, int, int] = (MARGIN, CONTENT_TOP, 300, CONTENT_HEIGHT)
BOARD_X: int = MARGIN + 300 + 16
BOARD_Y: int = CONTENT_TOP
BOARD_SIZE: int = 636
TILE: int = BOARD_SIZE // 12
CONSOLE_RECT: tuple[int, int, int, int] = (BOARD_X + BOARD_SIZE + 16, CONTENT_TOP, 380, CONTENT_HEIGHT)

CAPTION_TOP: int = BOARD_Y + BOARD_SIZE + 8
DECK_TOP: int = 744
DECK_BOTTOM: int = 836
STATUS_BAR_Y: int = 844

BUTTON_HEIGHT: int = 34
BUTTON_GAP: int = 6
BUTTON_PADDING: int = 12

#: Sidebar row height.
ROW_HEIGHT: int = 30
#: Height of the pinned "live battle" strip.
LIVE_STRIP_HEIGHT: int = 52

#: Button palettes: ``(base, hover)``.
BUTTON_STYLES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "neutral": ((32, 38, 62), (48, 58, 92)),
    "train": ((30, 74, 58), (44, 104, 80)),
    "weights": ((40, 52, 96), (58, 76, 136)),
    "danger": ((84, 40, 52), (118, 56, 72)),
    "view": ((44, 44, 60), (64, 64, 88)),
}

#: Winner accent colours.
WINNER_COLORS: dict[int, tuple[int, int, int]] = {
    0: theme.SUCCESS,
    1: theme.DANGER,
    -1: theme.WARNING,
}


def _import_pygame() -> Any:
    """Import pygame, returning ``None`` when it is not installed."""
    try:
        import pygame  # noqa: F401
    except Exception:  # pragma: no cover - depends on the environment
        return None
    return pygame


@dataclass
class Button:
    """One clickable control.

    Attributes:
        action: Identifier dispatched to :meth:`PygameViewer._run_action`.
        label: Text drawn on the button.
        rect: Absolute rectangle.
        style: Palette key.
        enabled: Dimmed and inert when false.
        active: Toggle state, drawn with an accent border.
    """

    action: str
    label: str
    rect: Any
    style: str = "neutral"
    enabled: bool = True
    active: bool = False


class PygameViewer:
    """Render the arena, the battle list and the training console.

    Attributes:
        arena: Source of battles and of the simulation tick.
        ckpt_dir: Checkpoint directory for replays and weight exports.
        trainer: Optional trainer powering the training console.
        roster: Which weights each corner of a staged fight uses.
        paused: When true the arena does not tick.
        running: Loop flag.
        read_only: Replay mode: no new battles, no training, no imports.
        follow_live: When true the selection snaps to the newest live battle.
    """

    def __init__(
        self,
        arena: Arena,
        ckpt_dir: str = "checkpoints",
        read_only: bool = False,
        trainer: Any | None = None,
    ) -> None:
        """Create the viewer.

        Args:
            arena: Arena to display and drive.
            ckpt_dir: Directory for replays, exports and checkpoints.
            read_only: Disable creation, training and imports (replay mode).
            trainer: Optional :class:`~pixelwars.ui.trainer.Trainer`.
        """
        self.arena: Arena = arena
        self.ckpt_dir: str = ckpt_dir
        self.read_only: bool = bool(read_only)
        self.trainer: Any | None = trainer
        self.paused: bool = False
        self.running: bool = True
        self.follow: bool = False
        self.follow_live: bool = True

        self._pygame: Any = None
        self._screen: Any = None
        self._clock: Any = None
        self._text: Any = None
        self._stars: Any = None
        self._buttons: list[Button] = []
        self._row_rects: list[tuple[int, Any]] = []
        self._started_at: float = time.monotonic()
        self._last_frame: float = time.monotonic()
        self._message: str = ""
        self._message_until: float = 0.0
        self._message_color: tuple[int, int, int] = theme.TEXT_NORMAL
        self._overlay: str = ""
        self._overlay_items: list[Path] = []
        self._overlay_index: int = 0
        self._overlay_side: int = 0
        self._random_start: bool = bool(arena.game_config.random_start)
        self.roster: Roster = Roster(game_config=arena.game_config)
        self.weights_dir: str = str(Path(ckpt_dir) / "exports")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        """Open the window and run the main loop until the user quits.

        Raises:
            SystemExit: When pygame is missing (exit code 1 after a hint).
        """
        pygame = _import_pygame()
        if pygame is None:
            print("pip install pygame")
            raise SystemExit(1)

        self._pygame = pygame
        pygame.init()
        self._screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("PixelWars — control desk")
        self._clock = pygame.time.Clock()
        self._text = theme.TextKit(pygame)
        self._stars = theme.Starfield(WINDOW_WIDTH, WINDOW_HEIGHT)
        self._started_at = time.monotonic()
        self._last_frame = self._started_at

        try:
            while self.running:
                now = time.monotonic()
                dt = min(0.1, now - self._last_frame)
                self._last_frame = now

                self._handle_input()
                self._poll_trainer()
                if not self.paused:
                    self.arena.tick()
                    if self.arena.auto_enqueue and not self.arena.running():
                        self.arena.start_new()
                self._follow_live_battle()
                self._stars.update(dt)
                self._draw(now - self._started_at)
                pygame.display.flip()
                self._clock.tick(self.arena.fps)
        finally:
            pygame.quit()

    # ------------------------------------------------------------------
    # Selection policy
    # ------------------------------------------------------------------
    def _follow_live_battle(self) -> None:
        """Keep the selection on a running battle while ``follow_live`` is on.

        This is what stops the "tabs flying away" problem: the visible battle is
        always one that is actually being simulated, so the board never freezes
        on a finished game unless the user explicitly picked one.
        """
        if not self.follow_live:
            return
        running = self.arena.running()
        if not running:
            return
        current = self.arena.selected()
        if current is None or current.done:
            self.arena.select(running[-1].id)

    def _select_newest_live(self) -> None:
        """Jump to the newest running battle and resume following."""
        running = self.arena.running()
        self.follow_live = True
        if running:
            self.arena.select(running[-1].id)
            self._flash(f"following live battle #{running[-1].id}", theme.ACCENT)
        else:
            self._flash("no live battle yet", theme.WARNING)

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------
    def _handle_input(self) -> None:
        """Process this frame's keyboard and mouse events."""
        pygame = self._pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self._handle_click(event.pos)
                continue
            if event.type == pygame.MOUSEWHEEL:
                self._handle_wheel(event.y)
                continue
            if event.type != pygame.KEYDOWN:
                continue
            key = event.key
            mods = getattr(event, "mod", 0)
            shift = bool(mods & pygame.KMOD_SHIFT)
            if self._overlay:
                self._handle_overlay_key(key)
                continue
            self._handle_key(key, shift)

    def _handle_key(self, key: int, shift: bool) -> None:
        """Handle one key press.

        Args:
            key: pygame key code.
            shift: Whether shift was held.
        """
        pygame = self._pygame
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_n:
            self._action_new_battle()
        elif key == pygame.K_a:
            self._action_toggle_auto()
        elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self._action_speed(1)
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self._action_speed(-1)
        elif key == pygame.K_RIGHTBRACKET:
            self._action_fps(5)
        elif key == pygame.K_LEFTBRACKET:
            self._action_fps(-5)
        elif key == pygame.K_SPACE:
            self._action_toggle_pause()
        elif key == pygame.K_TAB:
            self._cycle_battle(-1 if shift else 1)
        elif key == pygame.K_HOME:
            self.arena.first_tab()
            self.follow_live = False
        elif key == pygame.K_END:
            self.arena.last_tab()
            self.follow_live = False
        elif key == pygame.K_l:
            self._select_newest_live()
        elif key == pygame.K_r:
            self._action_restart()
        elif key == pygame.K_s:
            self._action_save_replay()
        elif key in (pygame.K_d, pygame.K_DELETE):
            self._action_close_tab()
        elif key == pygame.K_t:
            self._action_train_once()
        elif key == pygame.K_g:
            self._action_toggle_training()
        elif key == pygame.K_e:
            self._action_export_weights()
        elif key == pygame.K_i:
            self._action_begin_import()
        elif key == pygame.K_F5:
            self._action_save_checkpoint()
        elif key == pygame.K_F6:
            self._action_toggle_random_start()
        elif key == pygame.K_F7:
            self._action_begin_slot(0)
        elif key == pygame.K_F8:
            self._action_begin_slot(1)
        elif key == pygame.K_f:
            self._action_fight()
        elif pygame.K_1 <= key <= pygame.K_9:
            index = key - pygame.K_1
            if index < len(self.arena.order):
                self.arena.select(self.arena.order[index])
                self.follow_live = False

    def _handle_click(self, pos: tuple[int, int]) -> None:
        """Dispatch a left click.

        Args:
            pos: Mouse position.
        """
        if self._overlay:
            self._handle_overlay_click(pos)
            return
        for button in self._buttons:
            if button.enabled and button.rect.collidepoint(pos):
                self._run_action(button.action)
                return
        for battle_id, rect in self._row_rects:
            if rect.collidepoint(pos):
                self.arena.select(battle_id)
                self.follow_live = False
                battle = self.arena.battles.get(battle_id)
                if battle is not None and battle.done:
                    self._flash(f"viewing finished battle #{battle_id}", theme.TEXT_DIM)
                return

    def _handle_wheel(self, direction: int) -> None:
        """Scroll the battle list.

        Args:
            direction: ``+1`` scrolls down, ``-1`` up.
        """
        if self._overlay:
            if self._overlay_items:
                self._overlay_index = (self._overlay_index + direction) % len(self._overlay_items)
            return
        self._cycle_battle(direction)

    def _cycle_battle(self, direction: int) -> None:
        """Move the selection through the battle list.

        Args:
            direction: ``+1`` for the next battle, ``-1`` for the previous.
        """
        self.follow_live = False
        self.arena.next_tab(direction)

    def _handle_overlay_key(self, key: int) -> None:
        """Handle keys while a picker overlay is open.

        Args:
            key: pygame key code.
        """
        pygame = self._pygame
        if key == pygame.K_ESCAPE:
            self._overlay = ""
        elif key in (pygame.K_DOWN, pygame.K_TAB):
            if self._overlay_items:
                self._overlay_index = (self._overlay_index + 1) % len(self._overlay_items)
        elif key == pygame.K_UP:
            if self._overlay_items:
                self._overlay_index = (self._overlay_index - 1) % len(self._overlay_items)
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            if self._overlay_items:
                self._choose_overlay_item(self._overlay_items[self._overlay_index])
        elif key in (pygame.K_l, pygame.K_BACKSPACE, pygame.K_DELETE):
            self._choose_overlay_item(None)

    def _handle_overlay_click(self, pos: tuple[int, int]) -> None:
        """Select a row in the picker.

        Args:
            pos: Mouse position.
        """
        for index, rect in enumerate(self._overlay_rects()):
            if rect.collidepoint(pos):
                self._overlay_index = index
                self._choose_overlay_item(self._overlay_items[index])
                return
        if not self._overlay_rect().collidepoint(pos):
            self._overlay = ""

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _run_action(self, action: str) -> None:
        """Dispatch a button action.

        Args:
            action: Identifier stored on the :class:`Button`.
        """
        dispatch: dict[str, Callable[[], None]] = {
            "new": self._action_new_battle,
            "auto": self._action_toggle_auto,
            "speed_up": lambda: self._action_speed(1),
            "speed_down": lambda: self._action_speed(-1),
            "fps_up": lambda: self._action_fps(5),
            "fps_down": lambda: self._action_fps(-5),
            "fps_reset": self._action_fps_reset,
            "restart": self._action_restart,
            "save_replay": self._action_save_replay,
            "close": self._action_close_tab,
            "train_once": self._action_train_once,
            "train_auto": self._action_toggle_training,
            "save_ckpt": self._action_save_checkpoint,
            "export": self._action_export_weights,
            "import": self._action_begin_import,
            "random_start": self._action_toggle_random_start,
            "pause": self._action_toggle_pause,
            "slot_p0": lambda: self._action_begin_slot(0),
            "slot_p1": lambda: self._action_begin_slot(1),
            "fight": self._action_fight,
            "clear_corners": self._action_clear_corners,
            "follow_live": self._select_newest_live,
        }
        handler = dispatch.get(action)
        if handler is not None:
            handler()

    def _action_new_battle(self) -> None:
        """Start a battle from the factory."""
        if self.read_only:
            self._flash("replay mode: new battles disabled", theme.WARNING)
            return
        new_id = self.arena.start_new()
        if new_id is None:
            self._flash("no free slot for a new battle", theme.WARNING)
        else:
            self._flash(f"started battle #{new_id}", theme.SUCCESS)
            self.follow_live = True

    def _action_toggle_auto(self) -> None:
        """Toggle automatic battle spawning."""
        if self.read_only:
            self._flash("replay mode: auto disabled", theme.WARNING)
            return
        self.arena.auto_enqueue = not self.arena.auto_enqueue
        state = "on" if self.arena.auto_enqueue else "off"
        self._flash(f"auto battles: {state}", theme.ACCENT)

    def _action_speed(self, delta: int) -> None:
        """Change simulation speed.

        Args:
            delta: Signed steps per tick.
        """
        self.arena.set_speed(self.arena.steps_per_tick + delta)
        self._flash(f"speed x{self.arena.steps_per_tick}", theme.ACCENT)

    def _action_fps(self, delta: int) -> None:
        """Change the render frame rate.

        Args:
            delta: Signed frames per second.
        """
        self.arena.nudge_fps(delta)
        self._flash(f"fps {self.arena.fps}", theme.ACCENT)

    def _action_fps_reset(self) -> None:
        """Restore the default frame rate."""
        self.arena.set_fps(FPS)
        self._flash(f"fps {self.arena.fps}", theme.ACCENT)

    def _action_toggle_pause(self) -> None:
        """Toggle the pause flag."""
        self.paused = not self.paused
        self._flash("paused" if self.paused else "resumed", theme.WARNING if self.paused else theme.SUCCESS)

    def _action_restart(self) -> None:
        """Restart the selected battle as a new battle."""
        if self.read_only:
            self._flash("replay mode: restart disabled", theme.WARNING)
            return
        battle = self.arena.selected()
        if battle is None:
            return
        new_id = self.arena.restart(battle.id)
        if new_id is not None:
            self.arena.select(new_id)
            self.follow_live = True
            self._flash(f"battle #{battle.id} restarted as #{new_id}", theme.SUCCESS)

    def _action_save_replay(self) -> None:
        """Save the selected battle as a replay."""
        battle = self.arena.selected()
        if battle is None:
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = Path(self.ckpt_dir) / "replays" / f"watch_{stamp}.json"
        save_replay(battle, str(path))
        self._flash(f"saved {path.as_posix()}", theme.SUCCESS)

    def _action_close_tab(self) -> None:
        """Close the selected battle."""
        battle = self.arena.selected()
        if battle is None:
            return
        self.arena.close_tab(battle.id)
        self._flash(f"closed #{battle.id}", theme.TEXT_DIM)

    # -- training ------------------------------------------------------
    def _action_train_once(self) -> None:
        """Run exactly one training generation."""
        if self.trainer is None or self.read_only:
            self._flash("training unavailable in this mode", theme.WARNING)
            return
        if self.trainer.step():
            self._flash("training generation started", theme.SUCCESS)
        else:
            self._flash("a generation is already running", theme.WARNING)

    def _action_toggle_training(self) -> None:
        """Start or stop continuous training."""
        if self.trainer is None or self.read_only:
            self._flash("training unavailable in this mode", theme.WARNING)
            return
        if self.trainer.snapshot().continuous:
            self.trainer.stop()
            self._flash("continuous training stopped", theme.WARNING)
        else:
            self.trainer.start()
            self._flash("continuous training started", theme.SUCCESS)

    def _action_save_checkpoint(self) -> None:
        """Persist the current training state."""
        if self.trainer is None or self.read_only:
            self._flash("checkpoint unavailable in this mode", theme.WARNING)
            return
        path = self.trainer.save_checkpoint()
        self._flash(f"checkpoint saved {path}", theme.SUCCESS)

    def _action_export_weights(self) -> None:
        """Export the current weights for play-only use."""
        if self.trainer is None or self.read_only:
            self._flash("export unavailable in this mode", theme.WARNING)
            return
        from ..weights import export_weights

        state = self.trainer.state
        path = Path(self.ckpt_dir) / "exports" / f"weights_gen_{state.gen:04d}.npz"
        written = export_weights(state, str(path))
        self._flash(f"exported {written}", theme.SUCCESS)

    def _action_begin_import(self) -> None:
        """Open the trainer-import picker."""
        if self.trainer is None or self.read_only:
            self._flash("import unavailable in this mode", theme.WARNING)
            return
        self._overlay_items = list_weight_files(self.ckpt_dir, [self.weights_dir])
        if not self._overlay_items:
            self._flash("no .npz weights found", theme.WARNING)
            return
        self._overlay = "import"
        self._overlay_index = 0

    def _action_import_weights(self, path: Path) -> None:
        """Install a weights file into the trainer.

        Args:
            path: Selected weights file.
        """
        if self.trainer is None:
            return
        from ..weights import import_weights

        try:
            state = import_weights(str(path))
        except (FileNotFoundError, ValueError) as error:
            self._flash(f"import failed: {error}", theme.DANGER)
            self._overlay = ""
            return
        state.history_path = str(Path(self.ckpt_dir) / "history.jsonl")
        self.trainer.set_state(state)
        self._overlay = ""
        self._flash(f"imported {path.name} (gen {state.gen})", theme.SUCCESS)

    # -- cross-weight fights ------------------------------------------
    def _action_begin_slot(self, side: int) -> None:
        """Open the weights picker for one corner.

        Args:
            side: ``0`` for P0, ``1`` for P1.
        """
        self._overlay_items = list_weight_files(self.ckpt_dir, [self.weights_dir])
        self._overlay_side = side
        self._overlay_index = 0
        self._overlay = "slot"
        if not self._overlay_items:
            self._flash("no .npz weights found to fight with", theme.WARNING)

    def _choose_overlay_item(self, path: Path | None) -> None:
        """Apply a picker selection.

        Args:
            path: Chosen file, or ``None`` to clear back to live.
        """
        if self._overlay == "slot":
            side = self._overlay_side
            self._overlay = ""
            self._set_corner(side, path)
            return
        self._overlay = ""
        if path is not None:
            self._action_import_weights(path)

    def _set_corner(self, side: int, path: Path | None) -> None:
        """Point one corner at ``path`` (or live training).

        Args:
            side: ``0`` or ``1``.
            path: Weights file, or ``None``.
        """
        from ..weights import describe_weights

        corner = self.roster.set_corner(side, path)
        if path is None:
            self._flash(f"P{side} -> live training", theme.ACCENT)
            return
        info = describe_weights(str(path))
        if info["kind"] == "invalid":
            corner.error = info["error"]
            self.roster.set_corner(side, None, label=f"live P{side}")
            self._flash(f"P{side} rejected {path.name}", theme.DANGER)
            return
        detail = f"gen {info['gen']} pop {info['population']}" if info["kind"] == "state" else "policy"
        self._flash(f"P{side} -> {path.name} ({detail})", theme.SUCCESS)

    def _action_fight(self) -> None:
        """Stage a fight between the two chosen corners."""
        if self.read_only:
            self._flash("replay mode: fights disabled", theme.WARNING)
            return
        if len(self.arena.running()) >= self.arena.max_concurrent:
            self._flash("no free slot for a fight", theme.WARNING)
            return
        seed = int(np.random.default_rng().integers(1 << 30))
        try:
            p0, p1 = self.roster.pair(self._live_policy)
        except (FileNotFoundError, ValueError) as error:
            self._flash(f"fight failed: {error}", theme.DANGER)
            return
        meta = self.roster.meta({"gen": self._current_gen()})
        new_id = self.arena.enqueue(p0, p1, seed, meta)
        self.arena.select(new_id)
        self.follow_live = True
        self._flash(f"fight #{new_id}: {self.roster.describe()}", theme.PLASMA)

    def _action_clear_corners(self) -> None:
        """Reset both corners to the live population."""
        self.roster.set_corner(0, None, label="live P0")
        self.roster.set_corner(1, None, label="live P1")
        self._flash("both corners -> live training", theme.ACCENT)

    def _action_toggle_random_start(self) -> None:
        """Toggle random starting positions for new battles."""
        if self.read_only:
            self._flash("replay mode: start layout is fixed", theme.WARNING)
            return
        self._random_start = not self._random_start
        self.arena.game_config.random_start = self._random_start
        state = "on" if self._random_start else "off"
        self._flash(f"random start: {state}", theme.ACCENT)

    def _live_policy(self, side: int) -> Any:
        """Return a policy from the live training state.

        Args:
            side: ``0`` or ``1`` (unused beyond variety).
        """
        from ..evolve import hof_policies, policies_of

        if self.trainer is None:
            raise ValueError("no live training state available")
        state = self.trainer.state
        pool = policies_of(state) + hof_policies(state)
        if not pool:
            raise ValueError("live training state has no genomes")
        rng = np.random.default_rng()
        return pool[int(rng.integers(len(pool)))]

    def _current_gen(self) -> int:
        """Return the current training generation (0 without a trainer)."""
        if self.trainer is None:
            return 0
        return int(self.trainer.snapshot().gen)

    def _poll_trainer(self) -> None:
        """Move trainer highlight battles into the arena."""
        if self.trainer is None:
            return
        for match in self.trainer.drain_highlights():
            self.arena.post_from_thread(match.p0, match.p1, int(match.seed), dict(match.meta))
        self.arena.drain_inbox()

    def _flash(self, message: str, color: tuple[int, int, int] = theme.TEXT_NORMAL) -> None:
        """Show a transient status message.

        Args:
            message: Text to show.
            color: Message colour.
        """
        self._message = message
        self._message_color = color
        self._message_until = time.monotonic() + 4.0

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def _draw(self, t: float) -> None:
        """Draw one frame.

        Args:
            t: Seconds since the viewer started.
        """
        surf = self._screen
        pygame = self._pygame
        surf.fill(theme.SPACE_VOID)
        theme.draw_vertical_gradient(
            surf, (0, 0, WINDOW_WIDTH, WINDOW_HEIGHT), theme.SPACE_VOID, theme.SPACE_DEEP
        )
        theme.draw_nebula(surf, pygame, (0, 0, WINDOW_WIDTH, WINDOW_HEIGHT), t)
        self._stars.draw(surf, pygame, t)

        self._render_header(surf, t)
        self._render_sidebar(surf, t)
        battle = self.arena.selected()
        if battle is not None:
            self._render_arena(surf, battle, t)
            self._render_console(surf, battle, t)
        else:
            self._render_empty_state(surf)
        self._render_deck(surf)
        self._render_status(surf)
        if self._overlay:
            self._render_overlay(surf)

    # -- header --------------------------------------------------------
    def _render_header(self, surf: Any, t: float) -> None:
        """Draw the title bar.

        Args:
            surf: Target surface.
            t: Seconds since start.
        """
        pygame = self._pygame
        text = self._text
        rect = pygame.Rect(0, 0, WINDOW_WIDTH, HEADER_HEIGHT)
        pygame.draw.rect(surf, (12, 15, 30), rect)
        pygame.draw.line(surf, theme.SPACE_EDGE, (0, HEADER_HEIGHT), (WINDOW_WIDTH, HEADER_HEIGHT))

        # A small orbit motif instead of a logo asset.
        center = (34, HEADER_HEIGHT // 2)
        pygame.draw.circle(surf, theme.ACCENT_SOFT, center, 13, 1)
        pygame.draw.circle(surf, theme.PLASMA, center, 5)
        angle = t * 0.9
        px = center[0] + int(13 * np.cos(angle))
        py = center[1] + int(13 * np.sin(angle))
        pygame.draw.circle(surf, theme.TEXT_BRIGHT, (px, py), 2)

        text.draw(surf, "PIXELWARS", (60, 12), theme.TEXT_BRIGHT, size=4)
        text.draw(surf, "EVOLUTION ARENA", (62, 36), theme.TEXT_FAINT, size=0)

        stats = self.arena.stats()
        snap = self.trainer.snapshot() if self.trainer is not None else None
        chips: list[tuple[str, tuple[int, int, int]]] = [
            (f"{stats['running']} live", theme.SUCCESS if stats["running"] else theme.TEXT_DIM),
            (f"{stats['finished']} done", theme.TEXT_DIM),
            (f"x{stats['speed']}", theme.ACCENT),
            (f"{stats['fps']} fps", theme.ACCENT),
        ]
        if snap is not None:
            chips.append((f"gen {snap.gen}", theme.PLASMA))
        x = WINDOW_WIDTH - MARGIN
        for label, color in reversed(chips):
            width = text.width(label, size=1) + 18
            x -= width
            chip = pygame.Rect(x, 15, width, 24)
            pygame.draw.rect(surf, (22, 26, 44), chip, border_radius=12)
            pygame.draw.rect(surf, color, chip, width=1, border_radius=12)
            text.draw(surf, label, (x + 9, 19), color, size=1)
            x -= 8

    # -- sidebar -------------------------------------------------------
    def _sidebar_rows(self) -> list[tuple[int, Any]]:
        """Return the visible battle rows and their rectangles.

        The newest battles are shown first, so a fresh fight is always at the top
        of the list and cannot be pushed out of the window.
        """
        pygame = self._pygame
        rect = pygame.Rect(*SIDEBAR_RECT)
        ids = list(reversed(self.arena.order))
        capacity = max(1, (rect.height - LIVE_STRIP_HEIGHT - 64) // ROW_HEIGHT)
        rows: list[tuple[int, Any]] = []
        y = rect.y + LIVE_STRIP_HEIGHT + 46
        for battle_id in ids[:capacity]:
            rows.append((battle_id, pygame.Rect(rect.x + 10, y, rect.width - 20, ROW_HEIGHT - 4)))
            y += ROW_HEIGHT
        return rows

    def _render_sidebar(self, surf: Any, t: float) -> None:
        """Draw the battle list with the live battle pinned at the top.

        Args:
            surf: Target surface.
            t: Seconds since start.
        """
        pygame = self._pygame
        text = self._text
        rect = pygame.Rect(*SIDEBAR_RECT)
        theme.draw_panel(surf, pygame, rect, fill=(14, 17, 32), edge=theme.SPACE_EDGE)

        text.draw(surf, "BATTLES", (rect.x + 14, rect.y + 12), theme.TEXT_FAINT, size=0)

        # Pinned live strip: always shows the newest unfinished battle.
        running = self.arena.running()
        strip = pygame.Rect(rect.x + 10, rect.y + 32, rect.width - 20, LIVE_STRIP_HEIGHT - 8)
        if running:
            live = running[-1]
            selected = live.id == self.arena.selected_id
            fill = (26, 44, 40) if not selected else (32, 58, 52)
            pygame.draw.rect(surf, fill, strip, border_radius=8)
            pygame.draw.rect(surf, theme.SUCCESS, strip, width=1, border_radius=8)
            theme.draw_pulse_dot(
                surf, pygame, (strip.x + 16, strip.centery), theme.SUCCESS, t
            )
            text.draw(surf, "LIVE", (strip.x + 30, strip.y + 6), theme.SUCCESS, size=0)
            frame = live.current()
            label = f"#{live.id}  turn {frame['turn']}"
            text.draw(surf, label, (strip.x + 30, strip.y + 20), theme.TEXT_BRIGHT, size=1)
        else:
            pygame.draw.rect(surf, (24, 26, 40), strip, border_radius=8)
            pygame.draw.rect(surf, theme.SPACE_EDGE, strip, width=1, border_radius=8)
            text.draw(surf, "NO LIVE BATTLE", (strip.x + 14, strip.y + 6), theme.TEXT_DIM, size=0)
            text.draw(surf, "press N to start one", (strip.x + 14, strip.y + 20), theme.TEXT_FAINT, size=1)

        # Follow indicator.
        follow_rect = pygame.Rect(rect.x + 10, rect.y + 32 + LIVE_STRIP_HEIGHT - 4, rect.width - 20, 20)
        if self.follow_live:
            text.draw(surf, "following live", (follow_rect.x + 2, follow_rect.y), theme.SUCCESS, size=0)
        else:
            text.draw(surf, "manual selection", (follow_rect.x + 2, follow_rect.y), theme.WARNING, size=0)

        self._row_rects = self._sidebar_rows()
        shown = {battle_id for battle_id, _ in self._row_rects}
        for battle_id, row in self._row_rects:
            battle = self.arena.battles.get(battle_id)
            if battle is None:
                continue
            selected = battle_id == self.arena.selected_id
            if selected:
                pygame.draw.rect(surf, theme.SPACE_PANEL_HI, row, border_radius=6)
                pygame.draw.rect(surf, theme.ACCENT, row, width=1, border_radius=6)
            elif row.collidepoint(pygame.mouse.get_pos()):
                pygame.draw.rect(surf, (24, 28, 46), row, border_radius=6)

            frame = battle.current()
            marker_x = row.x + 12
            if battle.done:
                color = WINNER_COLORS.get(battle.winner if battle.winner is not None else -1, theme.TEXT_DIM)
                theme.draw_check(surf, pygame, (marker_x, row.centery), color)
            else:
                pygame.draw.circle(surf, theme.SUCCESS, (marker_x, row.centery), 4)

            label = f"#{battle.id}"
            gen = battle.meta.get("gen")
            if gen is not None:
                label += f" g{gen}"
            kind = battle.meta.get("kind")
            if kind == "cross_weights":
                label += " vs"
            text.draw(surf, label, (row.x + 24, row.y + 7), theme.TEXT_BRIGHT if selected else theme.TEXT_NORMAL, size=1)

            if battle.done:
                winner = battle.winner
                tag = f"P{winner}" if winner in (0, 1) else "draw"
                color = WINNER_COLORS.get(winner if winner is not None else -1, theme.TEXT_DIM)
            else:
                tag = f"{frame['turn']}/{battle.env.config.max_turns}"
                color = theme.TEXT_DIM
            text.draw(surf, tag, (row.right - text.width(tag, size=1) - 8, row.y + 7), color, size=1)

        hidden = len(self.arena.order) - len(shown)
        if hidden > 0:
            text.draw(
                surf,
                f"+{hidden} older",
                (rect.x + 14, rect.bottom - 20),
                theme.TEXT_FAINT,
                size=0,
            )

    # -- arena ---------------------------------------------------------
    def _render_arena(self, surf: Any, battle: Battle, t: float) -> None:
        """Draw the big board plus its caption strip.

        Args:
            surf: Target surface.
            battle: Battle to draw.
            t: Seconds since start.
        """
        pygame = self._pygame
        text = self._text
        frame = battle.current()
        board = pygame.Rect(BOARD_X, BOARD_Y, BOARD_SIZE, BOARD_SIZE)

        theme.draw_panel(
            surf,
            pygame,
            board.inflate(20, 20),
            fill=(9, 11, 22),
            edge=theme.SPACE_EDGE_HI if not battle.done else theme.SPACE_EDGE,
            glow=not battle.done,
            glow_color=theme.ACCENT_SOFT,
        )

        owner = frame["owner"]
        type_ = frame["type"]
        hp = frame["hp"]
        build = frame.get("build") or [[0] * 12 for _ in range(12)]
        grid = len(owner)
        tile = BOARD_SIZE // grid

        for r in range(grid):
            for c in range(grid):
                cell_owner = int(owner[r][c])
                cell_type = int(type_[r][c])
                x = board.x + c * tile
                y = board.y + r * tile
                cell = (x, y, tile - 2, tile - 2)

                # Territory tint makes "whose half is this" readable at a glance.
                if cell_owner != EMPTY:
                    pygame.draw.rect(surf, theme.OWNER_TINT[cell_owner], cell, border_radius=3)

                if cell_owner != EMPTY and cell_type != NONE:
                    color = theme.CELL_COLORS.get((cell_owner, cell_type), theme.CELL_COLORS[(0, 0)])
                    pygame.draw.rect(surf, color, cell, border_radius=3)
                    # The owner frame is drawn on the full tile, not the inset
                    # one, so adjacent cells of the same side merge into a
                    # continuous territory outline. A dark shadow underneath
                    # keeps it legible on top of the bright fills.
                    full = (x, y, tile, tile)
                    pygame.draw.rect(surf, theme.FRAME_SHADOW, full, width=3)
                    pygame.draw.rect(surf, theme.OWNER_FRAME[cell_owner], full, width=2)
                    self._decorate_cell(
                        surf, x, y, tile, cell_owner, cell_type, int(hp[r][c]), int(build[r][c]), t
                    )

        # Base markers pulse so they read as objectives, not scenery.
        pulse = 0.5 + 0.5 * abs(((t * 1.1) % 2.0) - 1.0)
        for side in (0, 1):
            r, c = battle.env.bases[side]
            if int(type_[r][c]) != BASE or int(owner[r][c]) != side + 1:
                continue
            x = board.x + c * tile
            y = board.y + r * tile
            color = theme.SUCCESS if side == 0 else theme.DANGER
            pygame.draw.rect(
                surf,
                color,
                (x - 1, y - 1, tile, tile),
                width=2 + int(2 * pulse),
                border_radius=3,
            )

        caption = pygame.Rect(board.x, CAPTION_TOP, board.width, 32)
        pygame.draw.rect(surf, (12, 15, 30), caption, border_radius=8)
        kind = battle.meta.get("kind", "-")
        gen = battle.meta.get("gen", "-")
        text.draw(
            surf,
            f"BATTLE #{battle.id}   gen {gen}   {kind}",
            (caption.x + 12, caption.y + 8),
            theme.TEXT_BRIGHT,
            size=2,
        )
        state = "FINISHED" if battle.done else ("PAUSED" if self.paused else "RUNNING")
        color = theme.WARNING if self.paused else (theme.TEXT_DIM if battle.done else theme.SUCCESS)
        text.draw(
            surf,
            f"{state}   turn {frame['turn']}/{battle.env.config.max_turns}",
            (caption.right - text.width(f"{state}   turn {frame['turn']}/{battle.env.config.max_turns}", size=1) - 12, caption.y + 10),
            color,
            size=1,
        )

    def _decorate_cell(
        self,
        surf: Any,
        x: int,
        y: int,
        tile: int,
        owner: int,
        type_: int,
        hp: int,
        build: int,
        t: float,
    ) -> None:
        """Draw per-cell details: hp pips, build progress and base glyph.

        Args:
            surf: Target surface.
            x: Cell left edge.
            y: Cell top edge.
            tile: Cell size.
            owner: Cell owner.
            type_: Cell type.
            hp: Current hit points.
            build: Remaining construction turns.
            t: Seconds since start.
        """
        pygame = self._pygame
        glyph = theme.TYPE_GLYPHS.get(type_, "")
        if type_ == BASE:
            # A diamond core plus a B glyph marks the home base.
            cx, cy = x + tile // 2, y + tile // 2
            size = tile // 4
            pygame.draw.polygon(
                surf,
                (20, 20, 30),
                [(cx, cy - size), (cx + size, cy), (cx, cy + size), (cx - size, cy)],
                width=2,
            )
            self._text.draw(
                surf,
                "B",
                (cx - self._text.width("B", size=1) // 2, cy - 8),
                (20, 20, 30),
                size=1,
            )
            for index in range(min(max(0, hp - 1), 7)):
                pygame.draw.rect(
                    surf,
                    theme.SPACE_VOID,
                    (x + 4 + index * 6, y + tile - 9, 4, 4),
                )
            return

        if build > 0:
            # Scaffolding: a hatched overlay plus a progress sliver at the bottom.
            total = max(1, int(self.arena.game_config.build_time.get(type_, 1)))
            ratio = 1.0 - (build / total)
            pygame.draw.rect(surf, (18, 20, 34), (x + 2, y + 2, tile - 6, tile - 6), width=1)
            bar = pygame.Rect(x + 4, y + tile - 9, tile - 10, 3)
            theme.draw_progress_bar(surf, pygame, bar, ratio, color=theme.WARNING, radius=1)
            return

        # Type glyph, dark on the bright cell so it stays readable.
        if glyph:
            self._text.draw(
                surf,
                glyph,
                (x + tile // 2 - self._text.width(glyph, size=1) // 2, y + tile // 2 - 9),
                (16, 18, 28),
                size=1,
            )

        if hp > 1:
            size = max(3, tile // 12)
            for index in range(min(hp - 1, 4)):
                pygame.draw.rect(
                    surf,
                    (255, 255, 255),
                    (x + tile - size - 5, y + 5 + index * (size + 2), size, size),
                )

    # -- console -------------------------------------------------------
    def _render_console(self, surf: Any, battle: Battle, t: float) -> None:
        """Draw the right-hand console: battle stats and the training panel.

        Args:
            surf: Target surface.
            battle: Currently selected battle.
            t: Seconds since start.
        """
        pygame = self._pygame
        text = self._text
        rect = pygame.Rect(*CONSOLE_RECT)
        theme.draw_panel(surf, pygame, rect, fill=(14, 17, 32), edge=theme.SPACE_EDGE)

        frame = battle.current()
        x = rect.x + 16
        y = rect.y + 14

        text.draw(surf, "MATCH", (x, y), theme.TEXT_FAINT, size=0)
        y += 18

        counts = self._count_buildings(frame)
        for side, label, accent in ((0, "P0", theme.SUCCESS), (1, "P1", theme.DANGER)):
            pygame.draw.circle(surf, accent, (x + 5, y + 8), 4)
            text.draw(surf, label, (x + 16, y), accent, size=2)
            base_hp = self._base_hp_from_frame(frame, side)
            text.draw(
                surf,
                f"base {base_hp}/{battle.env.config.hp_base}",
                (x + 44, y),
                theme.TEXT_DIM,
                size=1,
            )
            y += 20
            cursor = x + 16
            for type_ in (FARM, CRYSTAL, SOLDIER, RAIDER, TURRET):
                color = theme.CELL_COLORS[(side + 1, type_)]
                pygame.draw.rect(surf, color, (cursor, y + 1, 12, 12), border_radius=2)
                # The type letter lives inside the swatch, so a count is never
                # ambiguous even though space is tight.
                letter = theme.TYPE_GLYPHS[type_]
                text.draw(
                    surf,
                    letter,
                    (cursor + 6 - text.width(letter, size=0) // 2, y + 1),
                    (16, 18, 28),
                    size=0,
                )
                value = str(counts[side][type_])
                text.draw(surf, value, (cursor + 15, y - 1), theme.TEXT_NORMAL, size=0)
                cursor += 15 + text.width(value, size=0) + 7
            money = frame["money"][side]
            text.draw(surf, f"${money}", (cursor + 2, y - 1), theme.WARNING, size=0)
            y += 20

        y += 6
        winner = battle.winner
        if battle.done:
            label = f"WINNER  P{winner}" if winner in (0, 1) else "DRAW"
            color = WINNER_COLORS.get(winner if winner is not None else -1, theme.TEXT_DIM)
            text.draw(surf, label, (x, y), color, size=3)
        else:
            text.draw(surf, f"turn {frame['turn']} / {battle.env.config.max_turns}", (x, y), theme.TEXT_NORMAL, size=1)
        y += 26

        pygame.draw.line(surf, theme.SPACE_EDGE, (x, y), (rect.right - 16, y))
        y += 12

        self._render_training_console(surf, rect, x, y, t)

    def _base_hp_from_frame(self, frame: dict[str, Any], side: int) -> int:
        """Read a base's hp out of a snapshot.

        Args:
            frame: Snapshot dict.
            side: ``0`` or ``1``.
        """
        bases = frame.get("bases") or [[0, 0], [11, 11]]
        r, c = bases[side]
        if int(frame["type"][r][c]) != BASE or int(frame["owner"][r][c]) != side + 1:
            return 0
        return int(frame["hp"][r][c])

    def _render_training_console(
        self, surf: Any, rect: Any, x: int, y: int, t: float
    ) -> None:
        """Draw the training progress block.

        This is the part that answers "what is happening with training": a live
        progress bar while a generation runs, plus the fitness trend.

        Args:
            surf: Target surface.
            rect: Console rectangle.
            x: Content left edge.
            y: Content top edge.
            t: Seconds since start.
        """
        pygame = self._pygame
        text = self._text
        text.draw(surf, "TRAINING", (x, y), theme.TEXT_FAINT, size=0)
        y += 18

        if self.trainer is None:
            text.draw(surf, "not attached", (x, y), theme.TEXT_DIM, size=1)
            text.draw(surf, "(replay mode)", (x, y + 18), theme.TEXT_FAINT, size=0)
            return

        snap = self.trainer.snapshot()

        # Status line.
        if snap.last_error:
            status, color = "ERROR", theme.DANGER
        elif snap.busy:
            status, color = "EVALUATING", theme.WARNING
        elif snap.continuous:
            status, color = "CONTINUOUS", theme.SUCCESS
        else:
            status, color = "IDLE", theme.TEXT_DIM
        pygame.draw.circle(surf, color, (x + 4, y + 8), 4)
        text.draw(surf, status, (x + 16, y), color, size=1)
        text.draw(surf, f"gen {snap.gen}", (rect.right - 16 - text.width(f"gen {snap.gen}", size=1), y), theme.PLASMA, size=1)
        y += 22

        # Progress bar: the clearest possible "how far along".
        bar = pygame.Rect(x, y, rect.width - 32, 12)
        ratio = snap.progress if snap.busy else 1.0
        theme.draw_progress_bar(
            surf, pygame, bar, ratio, color=theme.ACCENT if snap.busy else theme.SUCCESS
        )
        y += 16
        if snap.busy:
            detail = f"{snap.done_count}/{snap.total_count} genomes"
            if snap.eta > 0:
                detail += f"   ~{snap.eta:.0f}s left"
        elif snap.elapsed:
            detail = f"last generation took {snap.elapsed:.1f}s"
        elif snap.gen:
            detail = "idle - press T or G to train"
        else:
            detail = "idle - press T to train one generation"
        text.draw(surf, detail, (x, y), theme.TEXT_DIM, size=0)
        y += 20

        # Fitness numbers.
        text.draw(surf, f"best {snap.best_fitness:.3f}", (x, y), theme.SUCCESS, size=1)
        text.draw(surf, f"mean {snap.mean_fitness:.3f}", (x + 110, y), theme.ACCENT, size=1)
        text.draw(surf, f"hof {snap.hof_size}", (x + 224, y), theme.TEXT_DIM, size=1)
        y += 18
        text.draw(surf, f"elo {snap.best_elo}", (x, y), theme.TEXT_DIM, size=1)
        text.draw(surf, f"sigma {self.trainer.state.mutation_sigma:.3f}", (x + 110, y), theme.TEXT_FAINT, size=0)
        y += 20

        # Fitness trend. The legend sits above the plot so it never covers a line.
        history = list(snap.history)
        legend_y = y
        text.draw(surf, "best", (x, legend_y), theme.SUCCESS, size=0)
        text.draw(surf, "mean", (x + 40, legend_y), theme.ACCENT_SOFT, size=0)
        if history:
            label = f"{len(history)} gens"
            text.draw(
                surf,
                label,
                (rect.right - 16 - text.width(label, size=0), legend_y),
                theme.TEXT_FAINT,
                size=0,
            )
        y += 14
        chart = pygame.Rect(x, y, rect.width - 32, 82)
        if len(history) >= 2:
            best = [pair[0] for pair in history]
            mean = [pair[1] for pair in history]
            theme.draw_sparkline(surf, pygame, chart, mean, color=theme.ACCENT_SOFT, baseline=0.5)
            theme.draw_sparkline(
                surf, pygame, chart, best, color=theme.SUCCESS, draw_background=False
            )
        else:
            pygame.draw.rect(surf, (14, 17, 30), chart, border_radius=4)
            text.draw(
                surf,
                "fitness trend appears after 2 generations",
                (chart.x + 8, chart.centery - 6),
                theme.TEXT_FAINT,
                size=0,
            )
        y = chart.bottom + 16

        # "Done training -> play only" workflow, spelled out.
        pygame.draw.line(surf, theme.SPACE_EDGE, (x, y), (rect.right - 16, y))
        y += 10
        text.draw(surf, "NEXT STEP", (x, y), theme.TEXT_FAINT, size=0)
        y += 16
        steps = [
            ("1", "EXPORT WTS saves this generation", theme.ACCENT),
            ("2", "IMPORT WTS loads it into a corner", theme.ACCENT),
            ("3", "FIGHT plays weights vs weights", theme.PLASMA),
        ]
        for number, label, color in steps:
            pygame.draw.circle(surf, color, (x + 7, y + 7), 7)
            text.draw(surf, number, (x + 4, y), theme.SPACE_VOID, size=0)
            text.draw(surf, label, (x + 20, y - 1), theme.TEXT_DIM, size=0)
            y += 17

    def _render_empty_state(self, surf: Any) -> None:
        """Draw the placeholder shown when the arena is empty.

        Args:
            surf: Target surface.
        """
        pygame = self._pygame
        rect = pygame.Rect(BOARD_X, BOARD_Y, BOARD_SIZE, BOARD_SIZE)
        theme.draw_panel(surf, pygame, rect.inflate(20, 20), fill=(9, 11, 22), edge=theme.SPACE_EDGE)
        self._text.draw(
            surf,
            "no battles yet",
            (rect.centerx - self._text.width("no battles yet", size=4) // 2, rect.centery - 20),
            theme.TEXT_DIM,
            size=4,
        )
        self._text.draw(
            surf,
            "press N to spawn one",
            (rect.centerx - self._text.width("press N to spawn one", size=2) // 2, rect.centery + 16),
            theme.TEXT_FAINT,
            size=2,
        )

    # -- deck ----------------------------------------------------------
    def _build_buttons(self) -> list[Button]:
        """Lay out the control deck.

        Returns:
            Every button in draw order.
        """
        pygame = self._pygame
        has_trainer = self.trainer is not None and not self.read_only
        snap = self.trainer.snapshot() if self.trainer is not None else None

        rows: list[list[tuple[str, str, str, bool, bool]]] = [
            [
                ("train_once", "TRAIN +1", "train", has_trainer, False),
                ("train_auto", "AUTO-TRAIN", "train", has_trainer, bool(snap.continuous) if snap else False),
                ("save_ckpt", "SAVE", "train", has_trainer, False),
                ("export", "EXPORT WTS", "weights", has_trainer, False),
                ("import", "IMPORT WTS", "weights", has_trainer, False),
                ("slot_p0", f"P0: {self._corner_label(0)}", "weights", not self.read_only, not self.roster.corners[0].is_live),
                ("slot_p1", f"P1: {self._corner_label(1)}", "weights", not self.read_only, not self.roster.corners[1].is_live),
                ("fight", "FIGHT", "train", not self.read_only, False),
                ("clear_corners", "LIVE BOTH", "view", not self.read_only, self.roster.both_are_live()),
            ],
            [
                ("new", "NEW", "neutral", not self.read_only, False),
                ("restart", "RESTART", "neutral", not self.read_only, False),
                ("close", "CLOSE", "danger", True, False),
                ("follow_live", "FOLLOW LIVE", "view", True, self.follow_live),
                ("auto", "AUTO", "view", not self.read_only, self.arena.auto_enqueue),
                ("random_start", "RAND START", "view", not self.read_only, self._random_start),
                ("pause", "RESUME" if self.paused else "PAUSE", "view", True, self.paused),
                ("fps_down", "FPS -", "view", True, False),
                ("fps_reset", f"FPS {self.arena.fps}", "view", True, False),
                ("fps_up", "FPS +", "view", True, False),
                ("speed_down", "SPD -", "view", True, False),
                ("speed_up", f"SPD x{self.arena.steps_per_tick}", "view", True, False),
            ],
        ]

        buttons: list[Button] = []
        y = DECK_TOP + 8
        for row in rows:
            x = MARGIN
            for action, label, style, enabled, active in row:
                width = self._text.width(label, size=1) + 2 * BUTTON_PADDING
                if x + width > WINDOW_WIDTH - MARGIN:
                    break
                rect = pygame.Rect(x, y, width, BUTTON_HEIGHT)
                buttons.append(Button(action, label, rect, style, enabled, active))
                x += width + BUTTON_GAP
            y += BUTTON_HEIGHT + BUTTON_GAP
        return buttons

    def _corner_label(self, side: int) -> str:
        """Return a short deck label for one corner.

        Args:
            side: ``0`` for P0, ``1`` for P1.
        """
        corner = self.roster.corners[side]
        if corner.is_live:
            return "live"
        name = corner.label
        return name if len(name) <= 12 else name[:11] + "~"

    def _render_deck(self, surf: Any) -> None:
        """Draw the button deck.

        Args:
            surf: Target surface.
        """
        pygame = self._pygame
        band = pygame.Rect(0, DECK_TOP, WINDOW_WIDTH, DECK_BOTTOM - DECK_TOP)
        pygame.draw.rect(surf, (11, 13, 26), band)
        pygame.draw.line(surf, theme.SPACE_EDGE, (0, DECK_TOP), (WINDOW_WIDTH, DECK_TOP))

        self._buttons = self._build_buttons()
        mouse = pygame.mouse.get_pos()
        for button in self._buttons:
            base, hover = BUTTON_STYLES.get(button.style, BUTTON_STYLES["neutral"])
            hovered = button.enabled and button.rect.collidepoint(mouse)
            background = hover if hovered else base
            if not button.enabled:
                background = (26, 29, 44)
            pygame.draw.rect(surf, background, button.rect, border_radius=6)
            if button.active:
                pygame.draw.rect(surf, theme.ACCENT, button.rect, width=2, border_radius=6)
            elif hovered:
                pygame.draw.rect(surf, theme.SPACE_EDGE_HI, button.rect, width=1, border_radius=6)
            color = theme.TEXT_BRIGHT if button.enabled else theme.TEXT_FAINT
            label_width = self._text.width(button.label, size=1)
            self._text.draw(
                surf,
                button.label,
                (button.rect.centerx - label_width // 2, button.rect.y + 10),
                color,
                size=1,
            )

    # -- status --------------------------------------------------------
    def _render_status(self, surf: Any) -> None:
        """Draw the bottom status bar.

        Args:
            surf: Target surface.
        """
        pygame = self._pygame
        pygame.draw.rect(
            surf, (8, 10, 20), (0, STATUS_BAR_Y, WINDOW_WIDTH, WINDOW_HEIGHT - STATUS_BAR_Y)
        )
        pygame.draw.line(surf, theme.SPACE_EDGE, (0, STATUS_BAR_Y), (WINDOW_WIDTH, STATUS_BAR_Y))

        stats = self.arena.stats()
        parts = [
            f"{stats['running']} live",
            f"{stats['finished']} done",
            f"x{stats['speed']}",
            f"{stats['fps']} fps",
            f"auto:{'on' if self.arena.auto_enqueue else 'off'}",
        ]
        if self.trainer is not None:
            snap = self.trainer.snapshot()
            parts.append(f"gen {snap.gen}")
            if snap.busy:
                parts.append(f"{snap.progress * 100:.0f}%")
        if self.paused:
            parts.append("PAUSED")
        self._text.draw(surf, "  |  ".join(parts), (MARGIN, STATUS_BAR_Y + 12), theme.TEXT_DIM, size=1)

        if self._message and time.monotonic() < self._message_until:
            width = self._text.width(self._message, size=1)
            self._text.draw(
                surf, self._message, (WINDOW_WIDTH - MARGIN - width, STATUS_BAR_Y + 12), self._message_color, size=1
            )

    # -- overlay -------------------------------------------------------
    def _overlay_rect(self) -> Any:
        """Return the picker rectangle, sized to fit its rows.

        A short list gets a short dialog instead of a mostly-empty box.
        """
        pygame = self._pygame
        rows = max(1, len(self._overlay_items))
        height = min(560, 130 + rows * 26 + 16)
        width = 720
        x = (WINDOW_WIDTH - width) // 2
        y = max(80, (WINDOW_HEIGHT - height) // 2 - 40)
        return pygame.Rect(x, y, width, height)

    def _overlay_rects(self) -> list[Any]:
        """Return one rectangle per picker row."""
        pygame = self._pygame
        rect = self._overlay_rect()
        return [
            pygame.Rect(rect.x + 16, rect.y + 78 + index * 26, rect.width - 32, 24)
            for index in range(len(self._overlay_items))
        ]

    def _render_overlay(self, surf: Any) -> None:
        """Draw the picker overlay.

        Args:
            surf: Target surface.
        """
        pygame = self._pygame
        shade = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        shade.fill((4, 6, 14, 200))
        surf.blit(shade, (0, 0))

        rect = self._overlay_rect()
        theme.draw_panel(
            surf, pygame, rect, fill=(18, 21, 38), edge=theme.ACCENT, glow=True, glow_color=theme.ACCENT
        )

        if self._overlay == "slot":
            side = self._overlay_side
            corner = self.roster.corners[side]
            title = f"P{side} WEIGHTS   now: {corner.label}"
            hint = "Up/Down select    Enter load    L live    Esc cancel"
        else:
            title = "IMPORT WEIGHTS INTO TRAINER"
            hint = "Up/Down select    Enter import    Esc cancel"
        self._text.draw(surf, title, (rect.x + 18, rect.y + 16), theme.TEXT_BRIGHT, size=3)
        self._text.draw(surf, hint, (rect.x + 18, rect.y + 48), theme.TEXT_FAINT, size=0)

        if not self._overlay_items:
            self._text.draw(
                surf, "no .npz weights found", (rect.x + 18, rect.y + 84), theme.WARNING, size=1
            )
            return

        for index, (path, row) in enumerate(zip(self._overlay_items, self._overlay_rects())):
            if index == self._overlay_index:
                pygame.draw.rect(surf, theme.SPACE_PANEL_HI, row, border_radius=4)
                pygame.draw.rect(surf, theme.ACCENT, row, width=1, border_radius=4)
                color = theme.TEXT_BRIGHT
            else:
                color = theme.TEXT_DIM
            self._text.draw(surf, path.name, (row.x + 8, row.y + 4), color, size=1)
            detail = self._overlay_detail(path)
            if detail:
                self._text.draw(
                    surf,
                    detail,
                    (row.right - self._text.width(detail, size=0) - 10, row.y + 5),
                    theme.TEXT_FAINT,
                    size=0,
                )

    def _overlay_detail(self, path: Path) -> str:
        """Return the right-aligned description of a weights file.

        Args:
            path: Weights file being listed.
        """
        from ..weights import describe_weights

        info = describe_weights(str(path))
        if info["kind"] == "invalid":
            return info["error"] or "invalid"
        if info["kind"] == "policy":
            return "policy"
        return f"gen {info['gen']}  pop {info['population']}  hof {info['hof']}"

    # ------------------------------------------------------------------
    # Helpers used by tests and the console
    # ------------------------------------------------------------------
    def _count_buildings(self, frame: dict[str, Any]) -> dict[int, dict[int, int]]:
        """Count farms/crystals/soldiers per player for a frame.

        Args:
            frame: Snapshot dict with ``owner`` and ``type`` grids.

        Returns:
            ``{player: {type: count}}``.
        """
        tracked = (FARM, CRYSTAL, SOLDIER, RAIDER, TURRET)
        counts: dict[int, dict[int, int]] = {
            0: {type_: 0 for type_ in tracked},
            1: {type_: 0 for type_ in tracked},
        }
        for row_owner, row_type in zip(frame["owner"], frame["type"]):
            for owner, type_ in zip(row_owner, row_type):
                if owner in (P0, P1) and type_ in tracked:
                    counts[owner - 1][type_] += 1
        return counts

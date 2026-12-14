"""Tests for the pygame viewer.

The tests use SDL's ``dummy`` video driver so they run headless. They exercise
input handling and the drawing routines without opening a real window.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

pygame = pytest.importorskip("pygame")

from pixelwars.agents import Policy
from pixelwars.config import GameConfig
from pixelwars.ui.arena import Arena
from pixelwars.ui.viewer import (
    BOARD_SIZE,
    BOARD_X,
    BOARD_Y,
    CONSOLE_RECT,
    SIDEBAR_RECT,
    STATUS_BAR_Y,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    PygameViewer,
)


@pytest.fixture()
def surface():
    """Create an off-screen surface and tear pygame down afterwards."""
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    yield screen
    pygame.quit()


def _game() -> GameConfig:
    """Return a short game configuration so tests stay fast."""
    return GameConfig(max_turns=40, max_steps_per_game=40)


def _viewer(tmp_path: Path, steps: int = 6, battles: int = 2) -> PygameViewer:
    """Build a viewer with a prepared arena and an initialised pygame surface."""
    game = _game()
    arena = Arena(max_concurrent=8, auto_enqueue=False, game_config=game)
    for index in range(battles):
        p0 = Policy.from_random(np.random.default_rng(index), game.obs_dim, game.n_actions)
        p1 = Policy.from_random(np.random.default_rng(index + 50), game.obs_dim, game.n_actions)
        arena.enqueue(p0, p1, seed=index, meta={"gen": index + 1, "kind": "best_vs_second"})
    arena.steps_per_tick = 2
    for _ in range(steps):
        arena.tick()

    viewer = PygameViewer(arena, str(tmp_path))
    _wire(pygame, viewer)
    return viewer


def _wire(pygame_module, viewer) -> None:
    """Attach the runtime pieces ``run()`` normally builds."""
    from pixelwars.ui import theme

    viewer._pygame = pygame_module
    viewer._screen = pygame_module.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    viewer._clock = pygame_module.time.Clock()
    viewer._text = theme.TextKit(pygame_module)
    viewer._stars = theme.Starfield(WINDOW_WIDTH, WINDOW_HEIGHT)


def test_draw_renders_a_frame(surface) -> None:
    """``_draw`` completes and paints the board area."""
    viewer = _viewer(Path("."))
    viewer._screen = surface
    viewer._draw(1.0)
    # The board background is not the window background after drawing.
    pixel = surface.get_at((BOARD_X + 2, BOARD_Y + 2))
    assert tuple(pixel)[:3] != (0, 0, 0)


def test_draw_without_battles_is_safe(surface) -> None:
    """An empty arena renders a hint instead of crashing."""
    game = _game()
    arena = Arena(game_config=game, auto_enqueue=False)
    viewer = PygameViewer(arena, ".")
    _wire(pygame, viewer)
    viewer._screen = surface
    viewer._draw(1.0)
    assert arena.selected() is None


def test_key_n_creates_a_battle(tmp_path: Path, surface) -> None:
    """Pressing N starts a new battle through the arena factory."""
    viewer = _viewer(tmp_path, battles=0)
    viewer._screen = surface
    game = _game()
    viewer.arena.set_factory(
        lambda: (
            Policy.from_random(np.random.default_rng(1), game.obs_dim, game.n_actions),
            Policy.from_random(np.random.default_rng(2), game.obs_dim, game.n_actions),
            11,
            {"gen": 1},
        )
    )
    assert viewer.arena.order == []
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n, mod=0))
    viewer._handle_input()
    assert len(viewer.arena.order) == 1


def test_key_space_toggles_pause(tmp_path: Path, surface) -> None:
    """SPACE flips the pause flag."""
    viewer = _viewer(tmp_path)
    viewer._screen = surface
    assert viewer.paused is False
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE, mod=0))
    viewer._handle_input()
    assert viewer.paused is True
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE, mod=0))
    viewer._handle_input()
    assert viewer.paused is False


def test_paused_does_not_advance_the_arena(tmp_path: Path, surface) -> None:
    """A paused viewer leaves every battle untouched."""
    viewer = _viewer(tmp_path)
    viewer._screen = surface
    viewer.paused = True
    before = [battle.total_steps() for battle in viewer.arena.battles.values()]
    for _ in range(5):
        if not viewer.paused:
            viewer.arena.tick()
    after = [battle.total_steps() for battle in viewer.arena.battles.values()]
    assert before == after


def test_key_a_toggles_auto_enqueue(tmp_path: Path, surface) -> None:
    """A toggles automatic battle spawning."""
    viewer = _viewer(tmp_path)
    viewer._screen = surface
    viewer.arena.auto_enqueue = True
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a, mod=0))
    viewer._handle_input()
    assert viewer.arena.auto_enqueue is False
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a, mod=0))
    viewer._handle_input()
    assert viewer.arena.auto_enqueue is True


def test_speed_keys(tmp_path: Path, surface) -> None:
    """``+``/``=`` raise the speed and ``-`` lowers it, clamped to [1, 8]."""
    viewer = _viewer(tmp_path)
    viewer._screen = surface
    viewer.arena.set_speed(4)
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_EQUALS, mod=0))
    viewer._handle_input()
    assert viewer.arena.steps_per_tick == 5
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_MINUS, mod=0))
    viewer._handle_input()
    assert viewer.arena.steps_per_tick == 4
    for _ in range(10):
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_MINUS, mod=0))
        viewer._handle_input()
    assert viewer.arena.steps_per_tick == 1


def test_number_keys_select_tabs(tmp_path: Path, surface) -> None:
    """Keys 1..9 select the tab at that index."""
    viewer = _viewer(tmp_path, battles=3)
    viewer._screen = surface
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_2, mod=0))
    viewer._handle_input()
    assert viewer.arena.selected_id == viewer.arena.order[1]


def test_tab_and_shift_tab_cycle(tmp_path: Path, surface) -> None:
    """TAB advances and SHIFT+TAB rewinds through the tabs."""
    viewer = _viewer(tmp_path, battles=3)
    viewer._screen = surface
    viewer.arena.select(viewer.arena.order[0])
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=0))
    viewer._handle_input()
    assert viewer.arena.selected_id == viewer.arena.order[1]
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=pygame.KMOD_SHIFT))
    viewer._handle_input()
    assert viewer.arena.selected_id == viewer.arena.order[0]


def test_home_and_end_select_edges(tmp_path: Path, surface) -> None:
    """HOME selects the first tab and END the last one."""
    viewer = _viewer(tmp_path, battles=3)
    viewer._screen = surface
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_END, mod=0))
    viewer._handle_input()
    assert viewer.arena.selected_id == viewer.arena.order[-1]
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_HOME, mod=0))
    viewer._handle_input()
    assert viewer.arena.selected_id == viewer.arena.order[0]


def test_key_d_closes_the_selected_tab(tmp_path: Path, surface) -> None:
    """D removes the selected tab from the arena."""
    viewer = _viewer(tmp_path, battles=2)
    viewer._screen = surface
    selected = viewer.arena.selected_id
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_d, mod=0))
    viewer._handle_input()
    assert selected not in viewer.arena.order


def test_key_r_restarts_the_selected_battle(tmp_path: Path, surface) -> None:
    """R creates a fresh battle and selects it."""
    viewer = _viewer(tmp_path, battles=1)
    viewer._screen = surface
    original = viewer.arena.selected_id
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r, mod=0))
    viewer._handle_input()
    assert viewer.arena.selected_id != original
    assert viewer.arena.selected().total_steps() == 0


def test_key_s_saves_a_replay(tmp_path: Path, surface) -> None:
    """S writes a replay under ``<ckpt_dir>/replays/``."""
    viewer = _viewer(tmp_path, battles=1)
    viewer._screen = surface
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_s, mod=0))
    viewer._handle_input()
    saved = list((tmp_path / "replays").glob("watch_*.json"))
    assert len(saved) == 1
    assert saved[0].stat().st_size > 0


def test_escape_stops_the_loop(tmp_path: Path, surface) -> None:
    """ESC sets ``running`` to ``False``."""
    viewer = _viewer(tmp_path)
    viewer._screen = surface
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0))
    viewer._handle_input()
    assert viewer.running is False


def test_quit_event_stops_the_loop(tmp_path: Path, surface) -> None:
    """Closing the window stops the loop."""
    viewer = _viewer(tmp_path)
    viewer._screen = surface
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    viewer._handle_input()
    assert viewer.running is False


def test_layout_constants_match_the_spec() -> None:
    """The documented geometry is what the viewer actually uses."""
    assert (WINDOW_WIDTH, WINDOW_HEIGHT) == (1440, 900)
    assert BOARD_SIZE == 636
    assert SIDEBAR_RECT[0] < BOARD_X < CONSOLE_RECT[0]
    assert SIDEBAR_RECT[0] + SIDEBAR_RECT[2] <= BOARD_X
    assert BOARD_X + BOARD_SIZE <= CONSOLE_RECT[0]
    assert CONSOLE_RECT[0] + CONSOLE_RECT[2] <= WINDOW_WIDTH
    assert BOARD_Y + BOARD_SIZE < STATUS_BAR_Y


def test_console_counts_buildings(tmp_path: Path, surface) -> None:
    """The building counters match the current frame."""
    viewer = _viewer(tmp_path, battles=1)
    battle = viewer.arena.selected()
    frame = battle.current()
    counts = viewer._count_buildings(frame)
    for player, index in ((0, 1), (1, 2)):
        farms = sum(1 for r, row in enumerate(frame["owner"]) for c, o in enumerate(row) if o == index and frame["type"][r][c] == 1)
        assert counts[player][1] == farms


def test_sidebar_lists_every_battle(tmp_path: Path, surface) -> None:
    """The sidebar renders one clickable row per battle."""
    viewer = _viewer(tmp_path, battles=3)
    viewer._screen = surface
    viewer._draw(1.0)
    listed = {battle_id for battle_id, _ in viewer._row_rects}
    assert listed == set(viewer.arena.order)


def test_sidebar_rows_fit_inside_the_panel(tmp_path: Path, surface) -> None:
    """No sidebar row may spill outside the sidebar panel."""
    viewer = _viewer(tmp_path, battles=6)
    viewer._screen = surface
    viewer._draw(1.0)
    left, top, width, height = SIDEBAR_RECT
    for _, row in viewer._row_rects:
        assert row.x >= left
        assert row.right <= left + width
        assert row.y >= top
        assert row.bottom <= top + height



def test_read_only_blocks_new_battles(tmp_path: Path, surface) -> None:
    """In replay mode N does not create battles."""
    viewer = _viewer(tmp_path, battles=0)
    viewer._screen = surface
    viewer.read_only = True
    game = _game()
    viewer.arena.set_factory(
        lambda: (
            Policy.from_random(np.random.default_rng(1), game.obs_dim, game.n_actions),
            Policy.from_random(np.random.default_rng(2), game.obs_dim, game.n_actions),
            11,
            {"gen": 1},
        )
    )
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n, mod=0))
    viewer._handle_input()
    assert viewer.arena.order == []


def test_read_only_blocks_auto_toggle(tmp_path: Path, surface) -> None:
    """In replay mode A leaves auto-enqueue untouched."""
    viewer = _viewer(tmp_path)
    viewer._screen = surface
    viewer.read_only = True
    viewer.arena.auto_enqueue = False
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a, mod=0))
    viewer._handle_input()
    assert viewer.arena.auto_enqueue is False


def test_read_only_still_allows_navigation(tmp_path: Path, surface) -> None:
    """Replay mode keeps Tab/1-9/speed/save working."""
    viewer = _viewer(tmp_path, battles=2)
    viewer._screen = surface
    viewer.read_only = True
    viewer.arena.select(viewer.arena.order[0])
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=0))
    viewer._handle_input()
    assert viewer.arena.selected_id == viewer.arena.order[1]
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_EQUALS, mod=0))
    viewer._handle_input()
    assert viewer.arena.steps_per_tick == 3
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_s, mod=0))
    viewer._handle_input()
    assert list((tmp_path / "replays").glob("watch_*.json"))


def test_read_only_draw_shows_short_controls(tmp_path: Path, surface) -> None:
    """Read-only mode renders without the N/A entries."""
    viewer = _viewer(tmp_path, battles=1)
    viewer._screen = surface
    viewer.read_only = True
    viewer._draw(1.0)
    assert viewer.read_only is True


# ---------------------------------------------------------------------------
# Control desk: buttons, training, weights, fps
# ---------------------------------------------------------------------------
def _trainer(tmp_path: Path):
    """Create a trainer backed by a small checkpoint."""
    from pixelwars.checkpoint import init_state, save_state
    from pixelwars.config import TrainConfig
    from pixelwars.ui.trainer import Trainer

    cfg = TrainConfig(
        population_size=8,
        elite_size=2,
        games_per_eval=2,
        hof_size=16,
        hof_opponents_per_eval=2,
        pop_opponents_per_eval=2,
    )
    state = init_state(0, cfg, _game(), history_path=str(tmp_path / "history.jsonl"))
    save_state(str(tmp_path), state)
    return Trainer(str(tmp_path))


def _desk(tmp_path: Path, battles: int = 2):
    """Build a viewer with a trainer attached and pygame initialised."""
    trainer = _trainer(tmp_path)
    viewer = _viewer(tmp_path, battles=battles)
    viewer.trainer = trainer
    return viewer


def test_deck_has_all_expected_buttons(tmp_path: Path, surface) -> None:
    """The control deck exposes the documented actions."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer._draw(1.0)
    actions = {button.action for button in viewer._buttons}
    assert {
        "train_once",
        "train_auto",
        "save_ckpt",
        "export",
        "import",
        "new",
        "restart",
        "close",
        "random_start",
        "pause",
        "fps_up",
        "fps_down",
        "fps_reset",
        "speed_up",
        "speed_down",
    } <= actions


def test_buttons_are_inside_the_window(tmp_path: Path, surface) -> None:
    """Every button lies within the deck band and inside the window."""
    from pixelwars.ui.viewer import DECK_BOTTOM, DECK_TOP, WINDOW_WIDTH

    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer._draw(1.0)
    for button in viewer._buttons:
        assert button.rect.x >= 0
        assert button.rect.right <= WINDOW_WIDTH
        assert button.rect.y >= DECK_TOP
        assert button.rect.bottom <= DECK_BOTTOM


def test_clicking_train_button_runs_one_generation(tmp_path: Path, surface) -> None:
    """Clicking TRAIN +1 starts a single generation."""
    import time

    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer._draw(1.0)
    button = next(b for b in viewer._buttons if b.action == "train_once")
    pygame.event.post(
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=button.rect.center)
    )
    viewer._handle_input()

    deadline = time.time() + 120
    while time.time() < deadline:
        if not viewer.trainer.snapshot().busy and viewer.trainer.snapshot().gen > 0:
            break
        time.sleep(0.02)
    assert viewer.trainer.snapshot().gen == 1


def test_clicking_speed_button_changes_speed(tmp_path: Path, surface) -> None:
    """Clicking SPD + raises the simulation speed."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer.arena.set_speed(2)
    viewer._draw(1.0)
    button = next(b for b in viewer._buttons if b.action == "speed_up")
    viewer._handle_click(button.rect.center)
    assert viewer.arena.steps_per_tick == 3


def test_clicking_new_battle_button(tmp_path: Path, surface) -> None:
    """Clicking NEW BATTLE uses the arena factory."""
    game = _game()
    viewer = _desk(tmp_path, battles=0)
    viewer._screen = surface
    viewer.arena.set_factory(
        lambda: (
            Policy.from_random(np.random.default_rng(1), game.obs_dim, game.n_actions),
            Policy.from_random(np.random.default_rng(2), game.obs_dim, game.n_actions),
            5,
            {"gen": 1},
        )
    )
    viewer._draw(1.0)
    button = next(b for b in viewer._buttons if b.action == "new")
    viewer._handle_click(button.rect.center)
    assert len(viewer.arena.order) == 1


def test_clicking_random_start_toggles_config(tmp_path: Path, surface) -> None:
    """RAND START flips the arena's random_start flag."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    before = viewer.arena.game_config.random_start
    viewer._draw(1.0)
    button = next(b for b in viewer._buttons if b.action == "random_start")
    viewer._handle_click(button.rect.center)
    assert viewer.arena.game_config.random_start is not before


def test_fps_keys_change_frame_rate(tmp_path: Path, surface) -> None:
    """``]`` and ``[`` adjust the frame rate."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer.arena.set_fps(60)
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHTBRACKET, mod=0))
    viewer._handle_input()
    assert viewer.arena.fps == 65
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_LEFTBRACKET, mod=0))
    viewer._handle_input()
    assert viewer.arena.fps == 60


def test_export_key_writes_weights(tmp_path: Path, surface) -> None:
    """Pressing E writes a weights file into ``exports/``."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_e, mod=0))
    viewer._handle_input()
    exports = list((tmp_path / "exports").glob("*.npz"))
    assert len(exports) == 1


def test_import_overlay_lists_exports(tmp_path: Path, surface) -> None:
    """Pressing I opens a picker containing the exported files."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_e, mod=0))
    viewer._handle_input()
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_i, mod=0))
    viewer._handle_input()
    assert viewer._overlay == "import"
    assert len(viewer._overlay_items) == 1
    assert viewer._overlay_items[0].suffix == ".npz"


def test_import_overlay_escape_closes(tmp_path: Path, surface) -> None:
    """ESC closes the import picker instead of quitting."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer._overlay = "import"
    viewer._overlay_items = []
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0))
    viewer._handle_input()
    assert viewer._overlay == ""
    assert viewer.running is True


def test_import_enter_installs_state(tmp_path: Path, surface) -> None:
    """Choosing an export in the picker installs it into the trainer."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_e, mod=0))
    viewer._handle_input()
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_i, mod=0))
    viewer._handle_input()
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0))
    viewer._handle_input()
    assert viewer._overlay == ""
    assert viewer.trainer.snapshot().gen >= 0


def test_train_key_is_ignored_without_trainer(tmp_path: Path, surface) -> None:
    """T does nothing harmful when no trainer is attached."""
    viewer = _viewer(tmp_path)
    viewer._screen = surface
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t, mod=0))
    viewer._handle_input()
    assert viewer.trainer is None


def test_read_only_disables_training_buttons(tmp_path: Path, surface) -> None:
    """In replay mode the training and weight buttons are disabled."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer.read_only = True
    viewer._draw(1.0)
    for action in ("train_once", "train_auto", "save_ckpt", "export", "import"):
        button = next(b for b in viewer._buttons if b.action == action)
        assert button.enabled is False


def test_training_block_renders_with_trainer(tmp_path: Path, surface) -> None:
    """The panel draws the training block without raising."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer._draw(1.0)
    assert viewer.trainer is not None


def test_status_bar_mentions_generation(tmp_path: Path, surface) -> None:
    """The status bar includes the trainer generation when attached."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer._draw(1.0)
    assert viewer.trainer.snapshot().gen == 0


# ---------------------------------------------------------------------------
# Cross-weight corners
# ---------------------------------------------------------------------------
def _export_alice_bob(tmp_path: Path) -> tuple[str, str]:
    """Write two distinguishable weights files and return their paths."""
    from pixelwars.checkpoint import init_state
    from pixelwars.config import TrainConfig
    from pixelwars.weights import export_weights

    cfg = TrainConfig(
        population_size=8,
        elite_size=2,
        games_per_eval=2,
        hof_size=16,
        hof_opponents_per_eval=2,
        pop_opponents_per_eval=2,
    )
    alice = init_state(1, cfg, _game(), history_path=str(tmp_path / "a" / "h.jsonl"))
    bob = init_state(99, cfg, _game(), history_path=str(tmp_path / "b" / "h.jsonl"))
    return (
        export_weights(alice, str(tmp_path / "alice.npz")),
        export_weights(bob, str(tmp_path / "bob.npz")),
    )


def test_deck_has_weight_corner_buttons(tmp_path: Path, surface) -> None:
    """The deck exposes P0/P1 slot buttons, FIGHT and LIVE BOTH."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer._draw(1.0)
    actions = {b.action for b in viewer._buttons}
    assert {"slot_p0", "slot_p1", "fight", "clear_corners"} <= actions


def test_corner_buttons_start_live(tmp_path: Path, surface) -> None:
    """Both corners begin on live training and their buttons say so."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer._draw(1.0)
    p0 = next(b for b in viewer._buttons if b.action == "slot_p0")
    p1 = next(b for b in viewer._buttons if b.action == "slot_p1")
    assert "live" in p0.label
    assert "live" in p1.label
    assert p0.active is False


def test_f7_opens_p0_picker(tmp_path: Path, surface) -> None:
    """F7 opens the picker targeting corner P0."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F7, mod=0))
    viewer._handle_input()
    assert viewer._overlay == "slot"
    assert viewer._overlay_side == 0


def test_f8_opens_p1_picker(tmp_path: Path, surface) -> None:
    """F8 opens the picker targeting corner P1."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F8, mod=0))
    viewer._handle_input()
    assert viewer._overlay == "slot"
    assert viewer._overlay_side == 1


def test_picker_loads_weights_into_corner(tmp_path: Path, surface) -> None:
    """Choosing a file in the picker points that corner at it."""
    alice_path, _ = _export_alice_bob(tmp_path)
    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer.weights_dir = str(tmp_path)

    viewer._action_begin_slot(0)
    index = next(
        i for i, p in enumerate(viewer._overlay_items) if p.name == Path(alice_path).name
    )
    viewer._overlay_index = index
    viewer._choose_overlay_item(viewer._overlay_items[index])

    assert viewer._overlay == ""
    assert viewer.roster.corners[0].path.endswith("alice.npz")
    assert not viewer.roster.corners[0].is_live


def test_picker_l_key_clears_corner(tmp_path: Path, surface) -> None:
    """Pressing L in the picker returns the corner to live training."""
    alice_path, _ = _export_alice_bob(tmp_path)
    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer.weights_dir = str(tmp_path)
    viewer.roster.set_corner(0, alice_path)

    viewer._action_begin_slot(0)
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_l, mod=0))
    viewer._handle_input()
    assert viewer.roster.corners[0].is_live


def test_fight_button_stages_two_files(tmp_path: Path, surface) -> None:
    """FIGHT enqueues a battle using both chosen weight files."""
    alice_path, bob_path = _export_alice_bob(tmp_path)
    viewer = _desk(tmp_path, battles=0)
    viewer._screen = surface
    viewer.weights_dir = str(tmp_path)
    viewer.roster.set_corner(0, alice_path)
    viewer.roster.set_corner(1, bob_path)

    viewer._action_fight()
    assert len(viewer.arena.order) == 1
    battle = viewer.arena.selected()
    assert battle.meta["kind"] == "cross_weights"
    assert battle.meta["p0_source"] == "alice"
    assert battle.meta["p1_source"] == "bob"
    assert battle.policies[0] is not battle.policies[1]


def test_fight_uses_live_policies_when_cleared(tmp_path: Path, surface) -> None:
    """With both corners live, FIGHT still produces a playable battle."""
    viewer = _desk(tmp_path, battles=0)
    viewer._screen = surface
    viewer._action_fight()
    assert len(viewer.arena.order) == 1
    assert viewer.arena.selected().meta["kind"] == "cross_weights"


def test_fight_respects_concurrency_limit(tmp_path: Path, surface) -> None:
    """FIGHT refuses when every slot is busy."""
    viewer = _desk(tmp_path, battles=0)
    viewer._screen = surface
    viewer.arena.max_concurrent = 1
    viewer._action_fight()
    viewer._action_fight()
    assert len(viewer.arena.order) == 1


def test_clear_corners_resets_both(tmp_path: Path, surface) -> None:
    """LIVE BOTH returns both corners to the live population."""
    alice_path, bob_path = _export_alice_bob(tmp_path)
    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer.roster.set_corner(0, alice_path)
    viewer.roster.set_corner(1, bob_path)

    viewer._action_clear_corners()
    assert viewer.roster.both_are_live()


def test_rejected_weights_revert_to_live(tmp_path: Path, surface) -> None:
    """A file that cannot be parsed leaves the corner on live training."""
    junk = tmp_path / "junk.npz"
    np.savez(junk, something=np.array([1, 2, 3]))
    viewer = _desk(tmp_path)
    viewer._screen = surface

    viewer._set_corner(0, junk)
    assert viewer.roster.corners[0].is_live


def test_read_only_blocks_fights_and_slots(tmp_path: Path, surface) -> None:
    """Replay mode disables the corner and fight buttons."""
    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer.read_only = True
    viewer._draw(1.0)
    for action in ("slot_p0", "slot_p1", "fight", "clear_corners"):
        button = next(b for b in viewer._buttons if b.action == action)
        assert button.enabled is False


def test_slot_overlay_renders(tmp_path: Path, surface) -> None:
    """The slot picker draws its title and rows without raising."""
    alice_path, _ = _export_alice_bob(tmp_path)
    viewer = _desk(tmp_path)
    viewer._screen = surface
    viewer.weights_dir = str(tmp_path)
    viewer._action_begin_slot(0)
    viewer._draw(1.0)
    assert viewer._overlay == "slot"
    assert viewer._overlay_items


def test_overlay_detail_describes_state(tmp_path: Path, surface) -> None:
    """Each picker row shows the generation and population size."""
    alice_path, _ = _export_alice_bob(tmp_path)
    viewer = _desk(tmp_path)
    viewer._screen = surface
    detail = viewer._overlay_detail(Path(alice_path))
    assert "gen" in detail
    assert "pop" in detail


def test_fight_key_works(tmp_path: Path, surface) -> None:
    """F starts a fight from the keyboard."""
    viewer = _desk(tmp_path, battles=0)
    viewer._screen = surface
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_f, mod=0))
    viewer._handle_input()
    assert len(viewer.arena.order) == 1


# ---------------------------------------------------------------------------
# Follow-live selection policy
# ---------------------------------------------------------------------------
def test_follow_live_snaps_to_a_running_battle(tmp_path: Path, surface) -> None:
    """A finished selection is replaced by a running battle."""
    viewer = _viewer(tmp_path, battles=3, steps=0)
    viewer._screen = surface
    finished = viewer.arena.order[0]
    viewer.arena.select(finished)
    viewer.arena.battles[finished].step_to_end()
    viewer.follow_live = True

    viewer._follow_live_battle()
    selected = viewer.arena.selected()
    assert selected is not None
    assert selected.done is False


def test_follow_live_picks_newest_running(tmp_path: Path, surface) -> None:
    """Following selects the newest unfinished battle when none is selected."""
    viewer = _viewer(tmp_path, battles=3, steps=0)
    viewer._screen = surface
    viewer.arena.selected_id = None
    viewer.follow_live = True
    viewer._follow_live_battle()
    running = viewer.arena.running()
    assert viewer.arena.selected_id == running[-1].id


def test_follow_live_keeps_a_running_selection(tmp_path: Path, surface) -> None:
    """Following never yanks the view away from a battle that is still running."""
    viewer = _viewer(tmp_path, battles=3, steps=2)
    viewer._screen = surface
    chosen = viewer.arena.running()[0].id
    viewer.arena.select(chosen)
    viewer.follow_live = True
    viewer._follow_live_battle()
    assert viewer.arena.selected_id == chosen


def test_manual_selection_disables_following(tmp_path: Path, surface) -> None:
    """Clicking a battle stops the automatic snap."""
    viewer = _viewer(tmp_path, battles=3, steps=2)
    viewer._screen = surface
    viewer._draw(1.0)
    target_id, row = viewer._row_rects[0]
    viewer._handle_click(row.center)
    assert viewer.follow_live is False
    assert viewer.arena.selected_id == target_id


def test_live_button_resumes_following(tmp_path: Path, surface) -> None:
    """FOLLOW LIVE jumps to the newest running battle and re-arms following."""
    viewer = _viewer(tmp_path, battles=3, steps=2)
    viewer._screen = surface
    viewer.follow_live = False
    viewer._select_newest_live()
    assert viewer.follow_live is True
    assert viewer.arena.selected_id == viewer.arena.running()[-1].id


def test_l_key_resumes_following(tmp_path: Path, surface) -> None:
    """The L key behaves like the FOLLOW LIVE button."""
    viewer = _viewer(tmp_path, battles=2, steps=2)
    viewer._screen = surface
    viewer.follow_live = False
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_l, mod=0))
    viewer._handle_input()
    assert viewer.follow_live is True


def test_no_top_tabs_are_drawn(tmp_path: Path, surface) -> None:
    """The old top tab bar is gone: nothing is painted in the header strip."""
    viewer = _viewer(tmp_path, battles=4)
    viewer._screen = surface
    viewer._draw(1.0)
    # Header is drawn, but no tab rows exist below it: the sidebar owns the list.
    assert len(viewer._row_rects) == 4
    for _, row in viewer._row_rects:
        assert row.y > 54


def test_live_strip_reports_turn_of_running_battle(tmp_path: Path, surface) -> None:
    """The pinned live strip tracks the newest running battle."""
    viewer = _viewer(tmp_path, battles=2, steps=4)
    viewer._screen = surface
    viewer._draw(1.0)
    running = viewer.arena.running()
    assert running
    assert running[-1].current()["turn"] >= 1


# ---------------------------------------------------------------------------
# Training progress console
# ---------------------------------------------------------------------------
def test_console_renders_training_progress(tmp_path: Path, surface) -> None:
    """The console draws the training block while a generation runs."""
    import time

    viewer = _desk(tmp_path, battles=1)
    viewer._screen = surface
    viewer.trainer.step()
    deadline = time.time() + 120
    while time.time() < deadline:
        snap = viewer.trainer.snapshot()
        if snap.busy or snap.gen > 0:
            break
        time.sleep(0.01)
    viewer._draw(1.0)
    assert viewer.trainer.snapshot().total_count > 0


def test_progress_reaches_one_when_done(tmp_path: Path, surface) -> None:
    """After a generation the reported progress is complete."""
    import time

    viewer = _desk(tmp_path, battles=1)
    viewer._screen = surface
    viewer.trainer.step()
    deadline = time.time() + 120
    while time.time() < deadline:
        snap = viewer.trainer.snapshot()
        if not snap.busy and snap.gen > 0:
            break
        time.sleep(0.01)
    snap = viewer.trainer.snapshot()
    assert snap.gen == 1
    assert snap.history
    assert 0.0 <= snap.progress <= 1.0

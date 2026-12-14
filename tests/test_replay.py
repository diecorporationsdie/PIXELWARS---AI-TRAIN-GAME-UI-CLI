"""Tests for replay persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pixelwars.agents import Policy
from pixelwars.config import GameConfig
from pixelwars.ui.arena import Arena
from pixelwars.ui.battle import Battle
from pixelwars.ui.replay import battle_from_replay, load_replay, replay_arena, save_replay


def _game() -> GameConfig:
    """Return a short game configuration so tests stay fast."""
    return GameConfig(max_turns=40, max_steps_per_game=40)


def _battle(seed: int = 1, steps: int = 12) -> Battle:
    """Create a battle and advance it by ``steps`` half-moves."""
    game = _game()
    arena = Arena(game_config=game, auto_enqueue=False)
    p0 = Policy.from_random(np.random.default_rng(0), game.obs_dim, game.n_actions)
    p1 = Policy.from_random(np.random.default_rng(1), game.obs_dim, game.n_actions)
    battle_id = arena.enqueue(p0, p1, seed=seed, meta={"gen": 3, "kind": "best_vs_second"})
    battle = arena.battles[battle_id]
    for _ in range(steps):
        battle.step()
    return battle


def test_save_and_load_preserve_winner_and_history(tmp_path: Path) -> None:
    """A roundtrip keeps the winner, the done flag and the history length."""
    battle = _battle()
    battle.step_to_end()
    path = tmp_path / "replay.json"

    save_replay(battle, str(path))
    loaded = load_replay(str(path))

    assert loaded["version"] == 1
    assert loaded["winner"] == battle.winner
    assert loaded["done"] is True
    assert len(loaded["history"]) == len(battle.history)
    assert loaded["initial"] == battle.initial
    assert loaded["meta"]["gen"] == 3
    assert loaded["seed"] == battle.seed


def test_replay_json_is_compact_single_line(tmp_path: Path) -> None:
    """Replays are written as compact JSON without indentation."""
    battle = _battle()
    path = tmp_path / "replay.json"
    save_replay(battle, str(path))

    text = path.read_text(encoding="utf-8")
    assert "\n" not in text.strip()
    assert ", " not in text
    assert json.loads(text)["version"] == 1


def test_save_creates_missing_directories(tmp_path: Path) -> None:
    """Saving into a non-existent ``replays/`` folder creates it."""
    battle = _battle()
    path = tmp_path / "checkpoints" / "replays" / "watch_1.json"
    save_replay(battle, str(path))
    assert path.exists()


def test_load_missing_file_raises(tmp_path: Path) -> None:
    """Loading a missing replay raises ``FileNotFoundError``."""
    with pytest.raises(FileNotFoundError):
        load_replay(str(tmp_path / "nope.json"))


def test_load_invalid_json_raises(tmp_path: Path) -> None:
    """A malformed replay raises ``ValueError``."""
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_replay(str(path))


def test_load_missing_history_raises(tmp_path: Path) -> None:
    """A replay without history is rejected."""
    path = tmp_path / "bad.json"
    path.write_text('{"version": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        load_replay(str(path))


def test_newer_version_raises(tmp_path: Path) -> None:
    """A replay from a newer format version is rejected."""
    path = tmp_path / "future.json"
    path.write_text(
        json.dumps({"version": 99, "initial": {}, "history": []}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="newer"):
        load_replay(str(path))


def test_battle_from_replay_restores_frames(tmp_path: Path) -> None:
    """The rebuilt battle exposes the same current frame."""
    battle = _battle(steps=20)
    path = tmp_path / "replay.json"
    save_replay(battle, str(path))

    restored = battle_from_replay(load_replay(str(path)))
    assert restored.total_steps() == battle.total_steps()
    assert restored.current() == battle.current()
    assert restored.initial == battle.initial
    assert restored.meta == battle.meta


def test_replay_arena_holds_exactly_one_battle(tmp_path: Path) -> None:
    """The replay arena is a single-tab, non-enqueuing arena."""
    battle = _battle(steps=5)
    path = tmp_path / "replay.json"
    save_replay(battle, str(path))

    arena = replay_arena(load_replay(str(path)))
    assert len(arena.order) == 1
    assert arena.auto_enqueue is False
    assert arena.selected() is not None
    assert arena.selected().current() == battle.current()


def test_replay_arena_tick_does_not_advance(tmp_path: Path) -> None:
    """Viewing a replay never advances the simulation."""
    battle = _battle(steps=5)
    path = tmp_path / "replay.json"
    save_replay(battle, str(path))
    arena = replay_arena(load_replay(str(path)))

    before = arena.selected().current()
    for _ in range(10):
        arena.tick()
    assert arena.selected().current() == before


def test_replay_of_finished_battle_keeps_draw(tmp_path: Path) -> None:
    """A drawn battle keeps ``winner == -1`` through the roundtrip."""
    battle = _battle()
    battle.done = True
    battle.winner = -1
    path = tmp_path / "draw.json"
    save_replay(battle, str(path))

    loaded = load_replay(str(path))
    assert loaded["winner"] == -1
    assert loaded["done"] is True

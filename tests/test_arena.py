"""Tests for the arena scheduler."""

from __future__ import annotations

import numpy as np

from pixelwars.agents import Policy
from pixelwars.config import GameConfig
from pixelwars.ui.arena import MAX_FINISHED_BATTLES, Arena
from pixelwars.ui.battle import Battle


def _game() -> GameConfig:
    """Return a short game configuration so tests stay fast."""
    return GameConfig(max_turns=40, max_steps_per_game=40)


def _policy(seed: int, game: GameConfig) -> Policy:
    """Return a random policy matching ``game``."""
    return Policy.from_random(np.random.default_rng(seed), game.obs_dim, game.n_actions)


def _arena(**kwargs) -> Arena:
    """Return an arena with a short game configuration."""
    kwargs.setdefault("game_config", _game())
    kwargs.setdefault("auto_enqueue", False)
    return Arena(**kwargs)


def test_enqueue_creates_battle_and_selects_it() -> None:
    """The first enqueued battle becomes the selected tab."""
    game = _game()
    arena = _arena()
    battle_id = arena.enqueue(_policy(0, game), _policy(1, game), seed=1, meta={"gen": 1})
    assert battle_id == 1
    assert arena.selected_id == battle_id
    assert len(arena.order) == 1
    assert isinstance(arena.battles[battle_id], Battle)


def test_tick_advances_the_battle() -> None:
    """Five ticks move the battle forward by ``steps_per_tick`` each."""
    game = _game()
    arena = _arena(steps_per_tick=1)
    battle_id = arena.enqueue(_policy(0, game), _policy(1, game), seed=1)
    for _ in range(5):
        arena.tick()
    battle = arena.battles[battle_id]
    assert battle.total_steps() == 5
    assert battle.current()["turn"] == 5


def test_tick_does_not_run_past_the_end() -> None:
    """A finished battle is never stepped again."""
    game = _game()
    arena = _arena(steps_per_tick=8)
    battle_id = arena.enqueue(_policy(0, game), _policy(1, game), seed=2)
    for _ in range(200):
        arena.tick()
    battle = arena.battles[battle_id]
    assert battle.done is True
    steps = battle.total_steps()
    arena.tick()
    assert battle.total_steps() == steps


def test_post_from_thread_then_drain_creates_battle() -> None:
    """Battles posted from another thread appear after ``drain_inbox``."""
    game = _game()
    arena = _arena()
    assert arena.order == []
    arena.post_from_thread(_policy(2, game), _policy(3, game), 5, {"gen": 9})
    assert arena.order == []  # still buffered
    arena.drain_inbox()
    assert len(arena.order) == 1
    battle = arena.battles[arena.order[0]]
    assert battle.meta["gen"] == 9
    assert battle.seed == 5


def test_post_from_thread_before_ui_start_accumulates() -> None:
    """Posting before the UI runs only fills the inbox."""
    game = _game()
    arena = _arena()
    for index in range(3):
        arena.post_from_thread(_policy(index, game), _policy(index + 10, game), index)
    assert len(arena.order) == 0
    arena.tick()
    assert len(arena.order) == 3


def test_tick_drains_inbox() -> None:
    """``tick`` drains the inbox before advancing."""
    game = _game()
    arena = _arena(steps_per_tick=1)
    arena.post_from_thread(_policy(0, game), _policy(1, game), 3)
    arena.tick()
    assert len(arena.order) == 1
    assert arena.battles[arena.order[0]].total_steps() >= 1


def test_auto_enqueue_creates_new_battles_when_finished() -> None:
    """With a factory installed, finishing a battle spawns a replacement."""
    game = _game()
    calls = {"count": 0}

    def factory():
        calls["count"] += 1
        index = calls["count"]
        return (_policy(index, game), _policy(index + 100, game), index, {"gen": index})

    arena = _arena(max_concurrent=2, auto_enqueue=True, steps_per_tick=8)
    arena.set_factory(factory)
    arena.tick()
    assert len(arena.running()) == 2
    assert calls["count"] == 2

    first_ids = list(arena.order)
    for _ in range(300):
        arena.tick()
        if calls["count"] >= 5:
            break

    assert calls["count"] >= 5
    assert len(arena.running()) == 2
    assert arena.order[:2] == first_ids  # old battles stay in the tabs


def test_auto_enqueue_respects_max_concurrent() -> None:
    """The factory is not called once the concurrency limit is reached."""
    game = _game()
    calls = {"count": 0}

    def factory():
        calls["count"] += 1
        return (_policy(0, game), _policy(1, game), calls["count"])

    arena = _arena(max_concurrent=3, auto_enqueue=True)
    arena.set_factory(factory)
    arena.tick()
    assert calls["count"] == 3
    arena.tick()
    assert calls["count"] == 3


def test_start_new_without_factory_returns_none() -> None:
    """Without a factory there is nothing to start."""
    arena = _arena()
    assert arena.start_new() is None


def test_close_tab_removes_battle() -> None:
    """Closing a tab drops it from both the map and the order."""
    game = _game()
    arena = _arena()
    first = arena.enqueue(_policy(0, game), _policy(1, game))
    second = arena.enqueue(_policy(2, game), _policy(3, game))
    assert arena.selected_id == first
    arena.close_tab(first)
    assert first not in arena.battles
    assert first not in arena.order
    assert arena.selected_id == second
    arena.close_tab(second)
    assert arena.selected_id is None
    assert arena.order == []


def test_close_unknown_tab_is_ignored() -> None:
    """Closing an unknown id changes nothing."""
    arena = _arena()
    arena.close_tab(999)
    assert arena.order == []


def test_next_tab_wraps_around() -> None:
    """``next_tab`` cycles through the tabs in both directions."""
    game = _game()
    arena = _arena()
    ids = [arena.enqueue(_policy(i, game), _policy(i + 10, game)) for i in range(3)]

    arena.select(ids[0])
    arena.next_tab()
    assert arena.selected_id == ids[1]
    arena.next_tab()
    assert arena.selected_id == ids[2]
    arena.next_tab()
    assert arena.selected_id == ids[0]
    arena.next_tab(-1)
    assert arena.selected_id == ids[2]
    arena.next_tab(-1)
    assert arena.selected_id == ids[1]


def test_next_tab_on_empty_arena_is_safe() -> None:
    """Cycling an empty arena leaves no selection and does not raise."""
    arena = _arena()
    arena.next_tab()
    assert arena.selected_id is None


def test_select_ignores_unknown_ids() -> None:
    """Selecting an unknown battle keeps the current selection."""
    game = _game()
    arena = _arena()
    first = arena.enqueue(_policy(0, game), _policy(1, game))
    arena.select(999)
    assert arena.selected_id == first


def test_select_index_and_first_last() -> None:
    """Number keys and HOME/END map onto the tab order."""
    game = _game()
    arena = _arena()
    ids = [arena.enqueue(_policy(i, game), _policy(i + 10, game)) for i in range(4)]
    arena.select_index(2)
    assert arena.selected_id == ids[2]
    arena.select_index(99)
    assert arena.selected_id == ids[2]
    arena.first_tab()
    assert arena.selected_id == ids[0]
    arena.last_tab()
    assert arena.selected_id == ids[3]


def test_set_speed_clamps_between_one_and_eight() -> None:
    """Playback speed is clamped to ``[1, 8]``."""
    arena = _arena()
    arena.set_speed(0)
    assert arena.steps_per_tick == 1
    arena.set_speed(-5)
    assert arena.steps_per_tick == 1
    arena.set_speed(4)
    assert arena.steps_per_tick == 4
    arena.set_speed(99)
    assert arena.steps_per_tick == 8


def test_constructor_clamps_initial_speed() -> None:
    """The constructor applies the same clamp as ``set_speed``."""
    assert _arena(steps_per_tick=0).steps_per_tick == 1
    assert _arena(steps_per_tick=100).steps_per_tick == 8


def test_stats_reports_counters() -> None:
    """``stats`` reports running/finished/total/speed plus fps information."""
    game = _game()
    arena = _arena(steps_per_tick=3)
    arena.enqueue(_policy(0, game), _policy(1, game), seed=1)
    arena.enqueue(_policy(2, game), _policy(3, game), seed=2)
    stats = arena.stats()
    assert stats["running"] == 2
    assert stats["finished"] == 0
    assert stats["total"] == 2
    assert stats["speed"] == 3
    assert stats["fps"] == 60
    assert stats["steps_per_sec"] == 180.0

    for _ in range(400):
        arena.tick()
    stats = arena.stats()
    assert stats["finished"] == 2
    assert stats["running"] == 0
    assert stats["total"] == 2


def test_ids_increase_monotonically_and_are_not_reused() -> None:
    """Ids never repeat, even after tabs are closed."""
    game = _game()
    arena = _arena()
    first = arena.enqueue(_policy(0, game), _policy(1, game))
    arena.close_tab(first)
    second = arena.enqueue(_policy(2, game), _policy(3, game))
    assert second > first


def test_finished_battles_are_trimmed_beyond_the_cap() -> None:
    """At most ``MAX_FINISHED_BATTLES`` finished battles are kept."""
    game = _game()
    arena = _arena(steps_per_tick=8)
    for index in range(MAX_FINISHED_BATTLES + 4):
        battle_id = arena.enqueue(_policy(index, game), _policy(index + 100, game), seed=index)
        arena.battles[battle_id].step_to_end()
        arena.tick()

    assert len(arena.finished()) <= MAX_FINISHED_BATTLES
    assert len(arena.order) == len(arena.battles)


def test_running_and_finished_partition_the_battles() -> None:
    """Every battle is either running or finished, never both."""
    game = _game()
    arena = _arena(steps_per_tick=8)
    for index in range(3):
        arena.enqueue(_policy(index, game), _policy(index + 10, game), seed=index)
    arena.battles[arena.order[0]].step_to_end()
    running = {b.id for b in arena.running()}
    finished = {b.id for b in arena.finished()}
    assert running.isdisjoint(finished)
    assert running | finished == set(arena.order)


def test_restart_creates_new_battle_with_same_policies() -> None:
    """Restarting copies the policies into a fresh battle."""
    game = _game()
    arena = _arena()
    original_id = arena.enqueue(_policy(0, game), _policy(1, game), seed=1, meta={"gen": 4})
    original = arena.battles[original_id]
    new_id = arena.restart(original_id)
    assert new_id is not None and new_id != original_id
    restarted = arena.battles[new_id]
    assert restarted.policies[0] is original.policies[0]
    assert restarted.policies[1] is original.policies[1]
    assert restarted.meta["gen"] == 4
    assert restarted.total_steps() == 0


def test_restart_unknown_returns_none() -> None:
    """Restarting an unknown battle returns ``None``."""
    arena = _arena()
    assert arena.restart(42) is None


def test_prefill_creates_battles_from_factory() -> None:
    """``prefill`` starts the requested number of battles."""
    game = _game()
    arena = _arena(max_concurrent=8, auto_enqueue=False)
    arena.set_factory(lambda: (_policy(0, game), _policy(1, game), 7, {"kind": "demo"}))
    created = arena.prefill(4)
    assert len(created) == 4
    assert len(arena.order) == 4
    assert all(arena.battles[i].meta["kind"] == "demo" for i in created)


def test_selected_returns_none_on_empty_arena() -> None:
    """An empty arena has no selected battle."""
    arena = _arena()
    assert arena.selected() is None



def test_set_fps_clamps_between_one_and_240() -> None:
    """The render frame rate is clamped to ``[1, 240]``."""
    arena = _arena()
    arena.set_fps(0)
    assert arena.fps == 1
    arena.set_fps(500)
    assert arena.fps == 240
    arena.set_fps(30)
    assert arena.fps == 30


def test_nudge_fps_moves_within_bounds() -> None:
    """``nudge_fps`` shifts the frame rate and keeps it in range."""
    arena = _arena()
    arena.set_fps(60)
    arena.nudge_fps(5)
    assert arena.fps == 65
    arena.nudge_fps(-10)
    assert arena.fps == 55
    arena.nudge_fps(-500)
    assert arena.fps == 1


def test_effective_steps_per_second() -> None:
    """The derived throughput multiplies fps by steps per tick."""
    arena = _arena(steps_per_tick=4)
    arena.set_fps(30)
    assert arena.effective_steps_per_second() == 120.0

"""Tests for cross-weight battle staging."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pixelwars.agents import Policy
from pixelwars.checkpoint import init_state
from pixelwars.config import GameConfig, TrainConfig
from pixelwars.ui.arena import Arena
from pixelwars.ui.roster import (
    LIVE_SOURCE,
    Roster,
    list_weight_files,
    random_live_pair,
)
from pixelwars.weights import export_policy, export_weights, load_any_policy


def _game() -> GameConfig:
    """Return a short game configuration so tests stay fast."""
    return GameConfig(max_turns=40, max_steps_per_game=40)


def _config() -> TrainConfig:
    """Return a tiny training configuration for fast tests."""
    return TrainConfig(
        population_size=8,
        elite_size=2,
        games_per_eval=2,
        hof_size=16,
        hof_opponents_per_eval=2,
        pop_opponents_per_eval=2,
    )


def _state(tmp_path: Path, seed: int = 0):
    """Create a small training state writing into ``tmp_path``."""
    return init_state(seed, _config(), _game(), history_path=str(tmp_path / "history.jsonl"))


# ---------------------------------------------------------------------------
# load_any_policy
# ---------------------------------------------------------------------------
def test_load_any_policy_from_state(tmp_path: Path) -> None:
    """A full training state yields its best genome."""
    state = _state(tmp_path)
    path = export_weights(state, str(tmp_path / "w.npz"))
    policy = load_any_policy(path, "best")
    assert np.array_equal(policy.to_vector(), state.population[0])


def test_load_any_policy_explicit_population_index(tmp_path: Path) -> None:
    """``pop:N`` selects a specific population member."""
    state = _state(tmp_path)
    path = export_weights(state, str(tmp_path / "w.npz"))
    policy = load_any_policy(path, "pop:3")
    assert np.array_equal(policy.to_vector(), state.population[3])


def test_load_any_policy_from_hof(tmp_path: Path) -> None:
    """``hof`` selects the highest-rated hall-of-fame entry."""
    state = _state(tmp_path)
    state.hof_vectors = [state.population[0].copy(), state.population[1].copy()]
    state.hof_elo = np.array([1000, 1400], dtype=np.int64)
    path = export_weights(state, str(tmp_path / "w.npz"))
    policy = load_any_policy(path, "hof")
    assert np.array_equal(policy.to_vector(), state.population[1])


def test_load_any_policy_from_single_policy_file(tmp_path: Path) -> None:
    """A single-policy export loads directly, ignoring the rule."""
    policy = Policy.from_random(np.random.default_rng(4), _game().obs_dim, _game().n_actions)
    path = export_policy(policy, str(tmp_path / "p.npz"))
    loaded = load_any_policy(path, "best")
    assert np.array_equal(loaded.to_vector(), policy.to_vector())


def test_load_any_policy_bad_rule_raises(tmp_path: Path) -> None:
    """An unknown selection rule is rejected."""
    state = _state(tmp_path)
    path = export_weights(state, str(tmp_path / "w.npz"))
    with pytest.raises(ValueError, match="unknown selection"):
        load_any_policy(path, "nonsense")


def test_load_any_policy_index_out_of_range(tmp_path: Path) -> None:
    """An out-of-range index reports a clear error."""
    state = _state(tmp_path)
    path = export_weights(state, str(tmp_path / "w.npz"))
    with pytest.raises(ValueError, match="out of range"):
        load_any_policy(path, "pop:999")


def test_load_any_policy_missing_file(tmp_path: Path) -> None:
    """A missing file raises ``FileNotFoundError``."""
    with pytest.raises(FileNotFoundError):
        load_any_policy(str(tmp_path / "nope.npz"))


# ---------------------------------------------------------------------------
# Roster
# ---------------------------------------------------------------------------
def test_roster_defaults_to_live() -> None:
    """Both corners start on live training."""
    roster = Roster(game_config=_game())
    assert roster.both_are_live()
    assert roster.corners[0].is_live
    assert roster.corners[1].is_live


def test_roster_set_corner_loads_file(tmp_path: Path) -> None:
    """Pointing a corner at a file makes it resolvable without a live factory."""
    state = _state(tmp_path)
    path = export_weights(state, str(tmp_path / "alice.npz"))
    roster = Roster(game_config=_game())
    roster.set_corner(0, path)
    assert not roster.corners[0].is_live
    policy = roster.policy_for(0)
    assert policy.obs_dim == _game().obs_dim


def test_roster_pair_uses_two_different_files(tmp_path: Path) -> None:
    """Two corners backed by different files produce two distinct policies."""
    alice = _state(tmp_path / "a", seed=1)
    bob = _state(tmp_path / "b", seed=2)
    alice_path = export_weights(alice, str(tmp_path / "alice.npz"))
    bob_path = export_weights(bob, str(tmp_path / "bob.npz"))

    roster = Roster(game_config=_game())
    roster.set_corner(0, alice_path)
    roster.set_corner(1, bob_path)
    p0, p1 = roster.pair()

    assert np.array_equal(p0.to_vector(), alice.population[0])
    assert np.array_equal(p1.to_vector(), bob.population[0])
    assert not np.array_equal(p0.to_vector(), p1.to_vector())


def test_roster_mixed_live_and_file(tmp_path: Path) -> None:
    """One corner may stay live while the other loads a file."""
    state = _state(tmp_path)
    path = export_weights(state, str(tmp_path / "alice.npz"))
    live = Policy.from_random(np.random.default_rng(7), _game().obs_dim, _game().n_actions)

    roster = Roster(game_config=_game())
    roster.set_corner(0, path)
    p0, p1 = roster.pair(lambda side: live)
    assert np.array_equal(p0.to_vector(), state.population[0])
    assert np.array_equal(p1.to_vector(), live.to_vector())


def test_roster_live_without_factory_raises() -> None:
    """A live corner needs a factory to resolve."""
    roster = Roster(game_config=_game())
    with pytest.raises(ValueError, match="live"):
        roster.policy_for(0)


def test_roster_clear_corner_back_to_live(tmp_path: Path) -> None:
    """Setting a corner to ``None`` restores live training."""
    state = _state(tmp_path)
    path = export_weights(state, str(tmp_path / "alice.npz"))
    roster = Roster(game_config=_game())
    roster.set_corner(0, path)
    roster.set_corner(0, None)
    assert roster.corners[0].is_live
    assert roster.corners[0].path == LIVE_SOURCE


def test_roster_caches_resolved_policies(tmp_path: Path) -> None:
    """Resolving the same corner twice returns the cached policy."""
    state = _state(tmp_path)
    path = export_weights(state, str(tmp_path / "alice.npz"))
    roster = Roster(game_config=_game())
    roster.set_corner(0, path)
    first = roster.policy_for(0)
    second = roster.policy_for(0)
    assert first is second


def test_roster_meta_describes_sources(tmp_path: Path) -> None:
    """Battle metadata records both corner labels."""
    state = _state(tmp_path)
    path = export_weights(state, str(tmp_path / "alice.npz"))
    roster = Roster(game_config=_game())
    roster.set_corner(0, path)
    roster.set_corner(1, None, label="bob-live")
    meta = roster.meta({"gen": 5})
    assert meta["kind"] == "cross_weights"
    assert meta["p0_source"] == "alice"
    assert meta["p1_source"] == "bob-live"
    assert meta["gen"] == 5


def test_roster_describe(tmp_path: Path) -> None:
    """``describe`` renders a compact matchup label."""
    state = _state(tmp_path)
    path = export_weights(state, str(tmp_path / "alice.npz"))
    roster = Roster(game_config=_game())
    roster.set_corner(0, path)
    assert "alice" in roster.describe()
    assert "live P1" in roster.describe()


def test_roster_rejects_bad_side(tmp_path: Path) -> None:
    """Only sides 0 and 1 exist."""
    roster = Roster(game_config=_game())
    with pytest.raises(ValueError, match="side"):
        roster.set_corner(2, None)


def test_roster_geometry_mismatch_raises(tmp_path: Path) -> None:
    """Weights from an incompatible network are rejected."""
    state = _state(tmp_path)
    path = export_weights(state, str(tmp_path / "w.npz"))
    roster = Roster(game_config=GameConfig(grid=8))
    roster.set_corner(0, path)
    with pytest.raises(ValueError, match="obs_dim"):
        roster.policy_for(0)


def test_roster_summary(tmp_path: Path) -> None:
    """``summary`` reports both corners for the UI."""
    state = _state(tmp_path)
    path = export_weights(state, str(tmp_path / "alice.npz"))
    roster = Roster(game_config=_game())
    roster.set_corner(0, path)
    summary = roster.summary()
    assert summary[0]["label"] == "alice"
    assert summary[0]["live"] is False
    assert summary[1]["live"] is True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def test_list_weight_files_finds_exports(tmp_path: Path) -> None:
    """Both the ckpt exports folder and an extra root are scanned."""
    state = _state(tmp_path / "ck")
    export_weights(state, str(tmp_path / "ck" / "exports" / "a.npz"))
    export_weights(state, str(tmp_path / "shared" / "b.npz"))

    found = list_weight_files(str(tmp_path / "ck"), [str(tmp_path / "shared")])
    names = {p.name for p in found}
    assert "a.npz" in names
    assert "b.npz" in names


def test_list_weight_files_excludes_state(tmp_path: Path) -> None:
    """``state.npz`` is never offered as a weights file."""
    from pixelwars.checkpoint import save_state

    state = _state(tmp_path)
    save_state(str(tmp_path), state)
    export_weights(state, str(tmp_path / "exports" / "a.npz"))
    names = {p.name for p in list_weight_files(str(tmp_path))}
    assert "state.npz" not in names
    assert "a.npz" in names


def test_random_live_pair_returns_two_distinct() -> None:
    """The live pair helper never returns the same policy twice."""
    game = _game()
    pool = [
        Policy.from_random(np.random.default_rng(i), game.obs_dim, game.n_actions) for i in range(4)
    ]
    rng = np.random.default_rng(0)
    for _ in range(20):
        first, second = random_live_pair(pool, rng)
        assert first is not second


def test_random_live_pair_single_item() -> None:
    """A single-element pool returns that element twice instead of raising."""
    game = _game()
    only = Policy.from_random(np.random.default_rng(0), game.obs_dim, game.n_actions)
    first, second = random_live_pair([only], np.random.default_rng(0))
    assert first is only and second is only


def test_random_live_pair_empty_raises() -> None:
    """An empty pool is an error."""
    with pytest.raises(ValueError, match="empty"):
        random_live_pair([], np.random.default_rng(0))


# ---------------------------------------------------------------------------
# Integration with the arena
# ---------------------------------------------------------------------------
def test_staged_fight_runs_in_the_arena(tmp_path: Path) -> None:
    """A cross-weight pairing can be enqueued and played to the end."""
    alice = _state(tmp_path / "a", seed=1)
    bob = _state(tmp_path / "b", seed=2)
    alice_path = export_weights(alice, str(tmp_path / "alice.npz"))
    bob_path = export_weights(bob, str(tmp_path / "bob.npz"))

    game = _game()
    roster = Roster(game_config=game)
    roster.set_corner(0, alice_path)
    roster.set_corner(1, bob_path)

    arena = Arena(auto_enqueue=False, game_config=game)
    p0, p1 = roster.pair()
    battle_id = arena.enqueue(p0, p1, seed=11, meta=roster.meta())

    battle = arena.battles[battle_id]
    assert battle.meta["kind"] == "cross_weights"
    battle.step_to_end()
    assert battle.done is True
    assert battle.winner in (-1, 0, 1)

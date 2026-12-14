"""Tests for weight export/import."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pixelwars.agents import Policy
from pixelwars.checkpoint import init_state
from pixelwars.config import GameConfig, TrainConfig
from pixelwars.weights import (
    export_policy,
    export_weights,
    import_weights,
    load_policy,
    merge_into_state,
)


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


def test_export_import_roundtrip(tmp_path: Path) -> None:
    """A full roundtrip preserves population, hall of fame and ratings."""
    state = _state(tmp_path)
    state.gen = 5
    state.mutation_sigma = 0.033
    state.hof_vectors.append(state.population[0].copy())
    state.hof_elo = np.array([1234], dtype=np.int64)
    state.hof_gen = np.array([5], dtype=np.int64)
    state.hof_games = np.array([3], dtype=np.int64)
    state.hof_wins = np.array([1], dtype=np.int64)
    state.pop_fitness = np.linspace(0.9, 0.1, len(state.population))

    path = export_weights(state, str(tmp_path / "w"))
    assert path.endswith(".npz")

    loaded = import_weights(path)
    assert loaded.gen == 5
    assert loaded.master_seed == state.master_seed
    assert loaded.mutation_sigma == pytest.approx(0.033)
    assert len(loaded.population) == len(state.population)
    for original, restored in zip(state.population, loaded.population):
        assert np.array_equal(original, restored)
    assert np.array_equal(loaded.hof_elo, state.hof_elo)
    assert np.array_equal(loaded.hof_gen, state.hof_gen)
    assert np.array_equal(loaded.pop_fitness, state.pop_fitness)
    assert loaded.train_config.population_size == 8
    assert loaded.game_config.max_turns == 40


def test_export_creates_directories(tmp_path: Path) -> None:
    """Exporting into a missing folder creates it."""
    state = _state(tmp_path)
    path = export_weights(state, str(tmp_path / "exports" / "deep" / "w.npz"))
    assert Path(path).exists()


def test_import_missing_file_raises(tmp_path: Path) -> None:
    """A missing weights file raises ``FileNotFoundError``."""
    with pytest.raises(FileNotFoundError):
        import_weights(str(tmp_path / "nope.npz"))


def test_import_rejects_garbage(tmp_path: Path) -> None:
    """A file that is not a weights document raises ``ValueError``."""
    path = tmp_path / "junk.npz"
    np.savez(path, something=np.array([1, 2, 3]))
    with pytest.raises(ValueError):
        import_weights(str(path))


def test_suffix_is_optional(tmp_path: Path) -> None:
    """The ``.npz`` suffix is added on export and accepted on import."""
    state = _state(tmp_path)
    path = export_weights(state, str(tmp_path / "weights"))
    assert path.endswith("weights.npz")
    assert import_weights(str(tmp_path / "weights")).gen == state.gen


def test_policy_roundtrip(tmp_path: Path) -> None:
    """A single policy survives export/load with identical outputs."""
    game = _game()
    policy = Policy.from_random(np.random.default_rng(3), game.obs_dim, game.n_actions)
    path = export_policy(policy, str(tmp_path / "p.npz"), {"gen": 2})
    restored = load_policy(path)

    assert restored.obs_dim == policy.obs_dim
    assert restored.n_actions == policy.n_actions
    assert np.array_equal(restored.to_vector(), policy.to_vector())

    obs = np.zeros(game.obs_dim, dtype=np.float32)
    mask = np.ones(game.n_actions, dtype=bool)
    assert restored.act(obs, mask) == policy.act(obs, mask)


def test_load_policy_missing_raises(tmp_path: Path) -> None:
    """Loading a missing policy file raises ``FileNotFoundError``."""
    with pytest.raises(FileNotFoundError):
        load_policy(str(tmp_path / "nope.npz"))


def test_load_policy_rejects_state_file(tmp_path: Path) -> None:
    """A full training state is not a single-policy document."""
    state = _state(tmp_path)
    path = export_weights(state, str(tmp_path / "w.npz"))
    with pytest.raises(ValueError):
        load_policy(path)


def test_merge_population_mode(tmp_path: Path) -> None:
    """``mode='population'`` replaces the population."""
    target = _state(tmp_path / "a")
    source = _state(tmp_path / "b", seed=9)
    source.population = [
        np.asarray(v + 0.5, dtype=np.float32) for v in source.population
    ]

    merge_into_state(target, source, mode="population")
    for got, expected in zip(target.population, source.population):
        assert np.array_equal(got, expected)


def test_merge_hof_mode_appends(tmp_path: Path) -> None:
    """``mode='hof'`` appends hall-of-fame entries and respects the cap."""
    target = _state(tmp_path / "a")
    source = _state(tmp_path / "b", seed=9)
    source.hof_vectors = [v.copy() for v in source.population[:3]]
    source.hof_elo = np.array([1200, 1100, 1000], dtype=np.int64)

    merge_into_state(target, source, mode="hof")
    assert len(target.hof_vectors) == 3
    assert target.hof_elo.max() == 1200


def test_merge_rejects_bad_mode(tmp_path: Path) -> None:
    """An unknown merge mode is rejected."""
    target = _state(tmp_path / "a")
    with pytest.raises(ValueError, match="mode"):
        merge_into_state(target, _state(tmp_path / "b"), mode="nonsense")


def test_imported_state_can_keep_training(tmp_path: Path) -> None:
    """An imported state is a valid input for the training loop."""
    from pixelwars.evolve import run_one_generation

    state = _state(tmp_path)
    state.gen = 7
    path = export_weights(state, str(tmp_path / "w.npz"))

    imported = import_weights(path)
    imported.history_path = str(tmp_path / "history.jsonl")
    run_one_generation(imported, ckpt_dir=str(tmp_path))
    assert imported.gen == 8

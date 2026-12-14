"""Tests for checkpoint persistence and training determinism."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pixelwars.checkpoint import (
    init_state,
    load_state,
    read_history,
    restore_generators,
    save_state,
)
from pixelwars.config import GameConfig, TrainConfig
from pixelwars.evolve import run_one_generation


def _game_config() -> GameConfig:
    """Return a short game configuration so tests stay fast."""
    return GameConfig(max_turns=40, max_steps_per_game=40)


def _small_config() -> TrainConfig:
    """Return a tiny training configuration for fast tests."""
    return TrainConfig(
        population_size=8,
        elite_size=2,
        games_per_eval=2,
        hof_size=16,
        hof_opponents_per_eval=2,
        pop_opponents_per_eval=2,
    )


def test_load_state_missing_returns_none(tmp_path: Path) -> None:
    """A missing checkpoint yields ``None`` instead of raising."""
    assert load_state(str(tmp_path)) is None
    assert load_state(None) is None


def test_save_load_roundtrip(tmp_path: Path) -> None:
    """Every field survives a save/load cycle bit-for-bit."""
    state = init_state(7, _small_config(), _game_config(), history_path=str(tmp_path / "history.jsonl"))
    state.gen = 3
    state.mutation_sigma = 0.031
    state.hof_vectors.append(state.population[0].copy())
    state.hof_elo = np.array([1234], dtype=np.int64)
    state.hof_gen = np.array([3], dtype=np.int64)
    state.hof_games = np.array([5], dtype=np.int64)
    state.hof_wins = np.array([2], dtype=np.int64)
    state.pop_fitness = np.linspace(0.9, 0.1, len(state.population))

    save_state(str(tmp_path), state)
    loaded = load_state(str(tmp_path))

    assert loaded is not None
    assert loaded.gen == 3
    assert loaded.master_seed == 7
    assert loaded.mutation_sigma == pytest.approx(0.031)
    assert len(loaded.population) == len(state.population)
    for original, restored in zip(state.population, loaded.population):
        assert np.array_equal(original, restored)
    assert len(loaded.hof_vectors) == 1
    assert np.array_equal(loaded.hof_vectors[0], state.hof_vectors[0])
    assert np.array_equal(loaded.hof_elo, state.hof_elo)
    assert np.array_equal(loaded.hof_gen, state.hof_gen)
    assert np.array_equal(loaded.hof_games, state.hof_games)
    assert np.array_equal(loaded.hof_wins, state.hof_wins)
    assert np.array_equal(loaded.pop_fitness, state.pop_fitness)
    assert loaded.train_config.population_size == 8
    assert loaded.game_config.grid == 12


def test_rng_state_roundtrip(tmp_path: Path) -> None:
    """The numpy generator state survives the roundtrip and resumes the stream."""
    state = init_state(11, _small_config(), _game_config(), history_path=str(tmp_path / "history.jsonl"))
    generator = np.random.default_rng(11)
    generator.random(5)
    save_state(str(tmp_path), state, generator)

    loaded = load_state(str(tmp_path))
    assert loaded is not None
    restored, _ = restore_generators(loaded)
    assert np.array_equal(restored.random(4), generator.random(4))


def test_meta_json_written(tmp_path: Path) -> None:
    """``meta.json`` is written next to the checkpoint with a generation count."""
    state = init_state(1, _small_config(), _game_config(), history_path=str(tmp_path / "history.jsonl"))
    state.gen = 4
    save_state(str(tmp_path), state)
    import json

    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["last_gen"] == 4
    assert meta["num_pop"] == 8
    assert meta["num_hof"] == 0


def test_atomic_save_leaves_no_tmp_file(tmp_path: Path) -> None:
    """The temporary file is renamed into place, not left behind."""
    state = init_state(2, _small_config(), _game_config(), history_path=str(tmp_path / "history.jsonl"))
    save_state(str(tmp_path), state)
    assert (tmp_path / "state.npz").exists()
    assert not (tmp_path / "state.npz.tmp").exists()


def test_determinism_with_and_without_reload(tmp_path: Path) -> None:
    """Saving and reloading does not change the training trajectory."""
    cfg = _small_config()

    # Run A: two generations in a row, no reload.
    direct = init_state(0, cfg, _game_config(), history_path=str(tmp_path / "a" / "history.jsonl"))
    run_one_generation(direct, ckpt_dir=str(tmp_path / "a"))
    run_one_generation(direct, ckpt_dir=str(tmp_path / "a"))

    # Run B: one generation, reload from disk, then a second one.
    saved = init_state(0, cfg, _game_config(), history_path=str(tmp_path / "b" / "history.jsonl"))
    run_one_generation(saved, ckpt_dir=str(tmp_path / "b"))
    reloaded = load_state(str(tmp_path / "b"))
    assert reloaded is not None
    reloaded.history_path = str(tmp_path / "b" / "history.jsonl")
    run_one_generation(reloaded, ckpt_dir=str(tmp_path / "b"))

    assert direct.gen == reloaded.gen == 2
    for left, right in zip(direct.population, reloaded.population):
        assert np.allclose(left, right, atol=1e-6)


def test_history_appends_one_line_per_generation(tmp_path: Path) -> None:
    """The history file grows by exactly one record per generation."""
    history = tmp_path / "history.jsonl"
    state = init_state(3, _small_config(), _game_config(), history_path=str(history))
    run_one_generation(state, ckpt_dir=str(tmp_path))
    run_one_generation(state, ckpt_dir=str(tmp_path))

    records = read_history(str(history))
    assert len(records) == 2
    assert records[0]["gen"] == 1
    assert records[1]["gen"] == 2
    for record in records:
        assert set(record) == {
            "gen",
            "best_fitness",
            "mean_fitness",
            "std_fitness",
            "best_elo",
            "hof_size",
            "population_size",
            "elapsed_sec",
            "timestamp",
            "seed_used",
        }


def test_read_history_skips_bad_lines(tmp_path: Path) -> None:
    """Malformed history lines are ignored instead of aborting the read."""
    path = tmp_path / "history.jsonl"
    path.write_text('{"gen": 1}\nnot json\n\n{"gen": 2}\n', encoding="utf-8")
    records = read_history(str(path))
    assert [r["gen"] for r in records] == [1, 2]


def test_newer_format_version_raises(tmp_path: Path) -> None:
    """A checkpoint from a newer format version is rejected with a clear error."""
    state = init_state(4, _small_config(), _game_config(), history_path=str(tmp_path / "history.jsonl"))
    save_state(str(tmp_path), state)

    path = tmp_path / "state.npz"
    with np.load(path, allow_pickle=True) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["format_version"] = np.array(99, dtype=np.int64)
    np.savez(path, **arrays)

    with pytest.raises(RuntimeError, match="newer"):
        load_state(str(tmp_path))




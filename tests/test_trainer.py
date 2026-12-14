"""Tests for the UI trainer controller."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from pixelwars.checkpoint import init_state, load_state, save_state
from pixelwars.config import GameConfig, TrainConfig
from pixelwars.ui.trainer import Trainer, TrainerSnapshot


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


def _trainer(tmp_path: Path) -> Trainer:
    """Create a trainer backed by a fresh checkpoint in ``tmp_path``."""
    state = init_state(0, _config(), _game(), history_path=str(tmp_path / "history.jsonl"))
    save_state(str(tmp_path), state)
    return Trainer(str(tmp_path))


def _wait_idle(trainer: Trainer, timeout: float = 120.0) -> None:
    """Block until the trainer has no generation in flight.

    Args:
        trainer: Trainer to watch.
        timeout: Maximum seconds to wait.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        snap = trainer.snapshot()
        if not snap.busy and not trainer.is_busy():
            return
        time.sleep(0.02)
    raise AssertionError("trainer did not become idle in time")


def test_snapshot_starts_at_checkpoint_generation(tmp_path: Path) -> None:
    """The initial snapshot reflects the loaded checkpoint."""
    trainer = _trainer(tmp_path)
    snap = trainer.snapshot()
    assert isinstance(snap, TrainerSnapshot)
    assert snap.gen == 0
    assert snap.busy is False
    assert snap.continuous is False


def test_step_runs_exactly_one_generation(tmp_path: Path) -> None:
    """``step`` advances the generation counter by one."""
    trainer = _trainer(tmp_path)
    assert trainer.step() is True
    _wait_idle(trainer)
    assert trainer.snapshot().gen == 1
    assert trainer.snapshot().best_fitness > 0.0


def test_step_is_rejected_while_busy(tmp_path: Path) -> None:
    """A second ``step`` while one is running returns ``False``."""
    trainer = _trainer(tmp_path)
    assert trainer.step() is True
    assert trainer.step() is False
    _wait_idle(trainer)


def test_two_steps_reach_generation_two(tmp_path: Path) -> None:
    """Two sequential single steps produce generation 2."""
    trainer = _trainer(tmp_path)
    for _ in range(2):
        trainer.step()
        _wait_idle(trainer)
    assert trainer.snapshot().gen == 2
    assert load_state(str(tmp_path)).gen == 2


def test_step_publishes_highlights(tmp_path: Path) -> None:
    """Each generation publishes three highlight matches for the arena."""
    trainer = _trainer(tmp_path)
    trainer.step()
    _wait_idle(trainer)
    highlights = trainer.drain_highlights()
    assert len(highlights) == 3
    assert {h.meta["kind"] for h in highlights} == {
        "best_vs_second",
        "best_vs_hof",
        "rand_vs_rand",
    }
    # Draining is destructive.
    assert trainer.drain_highlights() == []


def test_continuous_training_runs_until_stopped(tmp_path: Path) -> None:
    """``start`` keeps training and ``stop`` ends it."""
    trainer = _trainer(tmp_path)
    trainer.start()
    deadline = time.time() + 120
    while time.time() < deadline and trainer.snapshot().gen < 2:
        time.sleep(0.05)
    trainer.stop()
    trainer.join(timeout=30)
    assert trainer.snapshot().gen >= 2
    assert trainer.snapshot().continuous is False


def test_start_with_generation_limit(tmp_path: Path) -> None:
    """``start(generations=1)`` runs a bounded number of generations."""
    trainer = _trainer(tmp_path)
    trainer.start(generations=1)
    deadline = time.time() + 120
    while time.time() < deadline and trainer.is_busy():
        time.sleep(0.05)
    assert trainer.snapshot().gen == 1


def test_save_checkpoint_writes_state(tmp_path: Path) -> None:
    """``save_checkpoint`` persists the current state to disk."""
    trainer = _trainer(tmp_path)
    trainer.step()
    _wait_idle(trainer)
    path = trainer.save_checkpoint()
    assert Path(path).exists()
    assert load_state(str(tmp_path)).gen == 1


def test_set_state_replaces_the_state(tmp_path: Path) -> None:
    """Importing a state through ``set_state`` updates the snapshot."""
    trainer = _trainer(tmp_path)
    imported = init_state(9, _config(), _game(), history_path=str(tmp_path / "h.jsonl"))
    imported.gen = 12
    trainer.set_state(imported)
    assert trainer.snapshot().gen == 12
    assert trainer.state.gen == 12


def test_stop_requested_flag(tmp_path: Path) -> None:
    """``stop`` sets the flag reported by ``stop_requested``."""
    trainer = _trainer(tmp_path)
    assert trainer.stop_requested() is False
    trainer.stop()
    assert trainer.stop_requested() is True


def test_trainer_without_checkpoint_initialises(tmp_path: Path) -> None:
    """A trainer pointing at an empty directory starts from generation 0."""
    trainer = Trainer(str(tmp_path / "fresh"), seed=5)
    assert trainer.snapshot().gen == 0
    assert len(trainer.state.population) > 0


def test_snapshot_seeds_fitness_from_checkpoint(tmp_path: Path) -> None:
    """Opening a trained checkpoint shows its fitness immediately."""
    from pixelwars.evolve import run_one_generation

    state = init_state(0, _config(), _game(), history_path=str(tmp_path / "history.jsonl"))
    save_state(str(tmp_path), state)
    run_one_generation(state, ckpt_dir=str(tmp_path))

    trainer = Trainer(str(tmp_path))
    snap = trainer.snapshot()
    assert snap.gen == 1
    assert snap.best_fitness > 0.0
    assert snap.mean_fitness > 0.0


def test_set_state_seeds_fitness(tmp_path: Path) -> None:
    """Importing a trained state updates the displayed fitness."""
    trainer = _trainer(tmp_path)
    trainer.step()
    _wait_idle(trainer)
    trained = trainer.state

    other = Trainer(str(tmp_path / "other"))
    other.set_state(trained)
    assert other.snapshot().best_fitness == pytest.approx(float(trained.pop_fitness[0]))

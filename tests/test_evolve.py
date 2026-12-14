"""Tests for the evolutionary loop in :mod:`pixelwars.evolve`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pixelwars.checkpoint import init_state, read_history
from pixelwars.config import GameConfig, TrainConfig
from pixelwars.evolve import HighlightMatch, main_loop, run_one_generation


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


def _game() -> GameConfig:
    """Return a short game configuration so tests stay fast."""
    return GameConfig(max_turns=40, max_steps_per_game=40)


def _state(tmp_path: Path, seed: int = 0, config: TrainConfig | None = None):
    """Create a small training state writing into ``tmp_path``."""
    return init_state(
        seed,
        config or _config(),
        _game(),
        history_path=str(tmp_path / "history.jsonl"),
    )


def test_three_generations_run_without_errors(tmp_path: Path) -> None:
    """Three consecutive generations complete and advance the counter."""
    state = _state(tmp_path)
    for expected in (1, 2, 3):
        state = run_one_generation(state, ckpt_dir=str(tmp_path))
        assert state.gen == expected


def test_history_has_exactly_three_lines(tmp_path: Path) -> None:
    """Three generations append exactly three history records."""
    history = tmp_path / "history.jsonl"
    state = init_state(0, _config(), _game(), history_path=str(history))
    main_loop(state, 3, ckpt_dir=str(tmp_path))
    records = read_history(str(history))
    assert len(records) == 3
    assert [r["gen"] for r in records] == [1, 2, 3]


def test_hof_is_populated_after_one_generation(tmp_path: Path) -> None:
    """The hall of fame receives entries after the first generation."""
    state = _state(tmp_path)
    assert state.hof_vectors == []
    run_one_generation(state, ckpt_dir=str(tmp_path))
    assert len(state.hof_vectors) > 0
    assert state.hof_elo.shape == (len(state.hof_vectors),)


def test_population_size_is_preserved(tmp_path: Path) -> None:
    """Breeding keeps the configured population size."""
    cfg = _config()
    state = _state(tmp_path)
    for _ in range(2):
        run_one_generation(state, ckpt_dir=str(tmp_path))
        assert len(state.population) == cfg.population_size


def test_hof_respects_configured_cap(tmp_path: Path) -> None:
    """The hall of fame never exceeds ``hof_size``."""
    cfg = _config()
    cfg.hof_size = 4
    state = _state(tmp_path, config=cfg)
    for _ in range(4):
        run_one_generation(state, ckpt_dir=str(tmp_path))
    assert len(state.hof_vectors) <= 4


def test_mutation_sigma_decays(tmp_path: Path) -> None:
    """Mutation strength is multiplied by the decay factor every generation."""
    cfg = _config()
    state = _state(tmp_path)
    start = state.mutation_sigma
    run_one_generation(state, ckpt_dir=str(tmp_path))
    assert state.mutation_sigma == start * cfg.mutation_sigma_decay


def test_on_gen_end_receives_highlight_matches(tmp_path: Path) -> None:
    """``on_gen_end`` is called after each generation with three highlights."""
    state = _state(tmp_path)
    seen: list[tuple[int, list[dict]]] = []

    def callback(train_state, gen, highlights) -> None:
        seen.append((gen, [dict(h.meta) for h in highlights]))

    run_one_generation(state, on_gen_end=callback, ckpt_dir=str(tmp_path))

    assert len(seen) == 1
    gen, metas = seen[0]
    assert gen == 1
    assert len(metas) == 3
    assert [m["kind"] for m in metas] == ["best_vs_second", "best_vs_hof", "rand_vs_rand"]
    assert all(m["gen"] == 1 for m in metas)


def test_on_gen_end_runs_after_checkpoint_is_saved(tmp_path: Path) -> None:
    """The callback observes a checkpoint that already contains its generation."""
    from pixelwars.checkpoint import load_state

    state = _state(tmp_path)
    observed: dict[str, int] = {}

    def callback(train_state, gen, highlights) -> None:
        loaded = load_state(str(tmp_path))
        observed["disk_gen"] = loaded.gen if loaded else -1

    run_one_generation(state, on_gen_end=callback, ckpt_dir=str(tmp_path))
    assert observed["disk_gen"] == 1


def test_highlight_matches_have_usable_policies(tmp_path: Path) -> None:
    """Highlight matches carry policies that can actually play a game."""
    from pixelwars.evaluator import play_match

    state = _state(tmp_path)
    captured: list[HighlightMatch] = []
    run_one_generation(
        state, on_gen_end=lambda s, g, hl: captured.extend(hl), ckpt_dir=str(tmp_path)
    )

    assert len(captured) == 3
    match = captured[0]
    winner, turns, steps = play_match(match.policy_a, match.policy_b, int(match.seed))
    assert winner in (-1, 0, 1)
    assert turns > 0
    assert steps > 0


def test_main_loop_stop_flag(tmp_path: Path) -> None:
    """``stop_flag`` stops the loop before the next generation."""
    state = _state(tmp_path)
    main_loop(state, 5, stop_flag=lambda: True, ckpt_dir=str(tmp_path))
    assert state.gen == 0


def test_pop_fitness_is_sorted_descending(tmp_path: Path) -> None:
    """After a generation the stored fitness values are sorted best first."""
    state = _state(tmp_path)
    run_one_generation(state, ckpt_dir=str(tmp_path))
    assert state.pop_fitness.shape == (len(state.population),)
    assert np.all(np.diff(state.pop_fitness) <= 1e-12)


def test_elites_survive_into_next_population(tmp_path: Path) -> None:
    """The best genomes are copied unchanged into the next population."""
    state = _state(tmp_path)
    before = [vector.copy() for vector in state.population]
    run_one_generation(state, ckpt_dir=str(tmp_path))

    # The best genome of the previous population must still exist verbatim.
    survivors = [
        any(np.array_equal(old, new) for new in state.population) for old in before
    ]
    assert any(survivors)


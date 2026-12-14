"""Checkpoint persistence for the training state.

The whole training state lives in a single ``state.npz`` file that is written
atomically (``write to .tmp`` + ``os.replace``) so that an interrupted run never
corrupts the previous checkpoint. A small ``meta.json`` and an append-only
``history.jsonl`` sit next to it for humans and plotting.
"""

from __future__ import annotations

import json
import os
import pickle
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import GameConfig, TrainConfig

#: Version of the on-disk format; bumped when the layout changes incompatibly.
FORMAT_VERSION: int = 3


@dataclass
class TrainState:
    """Everything needed to continue a training run.

    Attributes:
        gen: Number of generations already completed.
        master_seed: Base seed for all per-generation generators.
        population: Parameter vectors of the current population.
        pop_elo: Elo rating per population member.
        hof_vectors: Parameter vectors stored in the hall of fame.
        hof_elo: Elo rating per hall-of-fame entry.
        hof_gen: Generation in which each hall-of-fame entry was added.
        hof_games: Number of rated games played by each hall-of-fame entry.
        hof_wins: Number of wins for each hall-of-fame entry.
        mutation_sigma: Current mutation strength.
        pop_fitness: Fitness of each population member in the last generation,
            sorted descending (empty before the first generation).
        train_config: Training hyper-parameters.
        game_config: Game rules used for this run.
        rng_state: Pickled state of the numpy generator.
        py_rng_state: Pickled state of the ``random`` module.
        history_path: Location of the append-only history file.
        config: Alias kept for convenience (same object as ``train_config``).
    """

    gen: int = 0
    master_seed: int = 42
    population: list[np.ndarray] = field(default_factory=list)
    pop_elo: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    hof_vectors: list[np.ndarray] = field(default_factory=list)
    hof_elo: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    hof_gen: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    hof_games: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    hof_wins: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    mutation_sigma: float = 0.05
    pop_fitness: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    train_config: TrainConfig = field(default_factory=TrainConfig)
    game_config: GameConfig = field(default_factory=GameConfig)
    rng_state: bytes = b""
    py_rng_state: bytes = b""
    history_path: str = ""

    @property
    def config(self) -> TrainConfig:
        """Alias of :attr:`train_config` (kept for readability at call sites)."""
        return self.train_config

    def hof_size(self) -> int:
        """Return the number of hall-of-fame entries."""
        return len(self.hof_vectors)


def _capture_rng_state(state: TrainState, rng: np.random.Generator | None) -> None:
    """Store the numpy and ``random`` generator states inside ``state``."""
    generator = rng if rng is not None else np.random.default_rng(state.master_seed)
    state.rng_state = pickle.dumps(generator.bit_generator.state)
    state.py_rng_state = pickle.dumps(random.getstate())


def init_state(
    master_seed: int = 42,
    train_config: TrainConfig | None = None,
    game_config: GameConfig | None = None,
    history_path: str = "",
) -> TrainState:
    """Create a fresh, randomly initialised training state.

    Args:
        master_seed: Base seed for the run.
        train_config: Training hyper-parameters.
        game_config: Game rules.
        history_path: Path of the history file to append to.

    Returns:
        A new :class:`TrainState` with a full population and an empty hall of fame.
    """
    cfg = train_config or TrainConfig()
    game = game_config or GameConfig()
    rng = np.random.default_rng(master_seed)
    obs_dim = game.obs_dim
    n_actions = game.n_actions

    population: list[np.ndarray] = []
    for _ in range(cfg.population_size):
        weights: list[np.ndarray] = []
        sizes = (obs_dim, *cfg.hidden_sizes, n_actions)
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            weights.append((rng.standard_normal((fan_in, fan_out)) * 0.05).astype(np.float32))
            weights.append(np.zeros(fan_out, dtype=np.float32))
        population.append(np.concatenate([w.reshape(-1) for w in weights]).astype(np.float32))

    state = TrainState(
        gen=0,
        master_seed=int(master_seed),
        population=population,
        pop_elo=np.full(cfg.population_size, 1000, dtype=np.int64),
        hof_vectors=[],
        hof_elo=np.zeros(0, dtype=np.int64),
        hof_gen=np.zeros(0, dtype=np.int64),
        hof_games=np.zeros(0, dtype=np.int64),
        hof_wins=np.zeros(0, dtype=np.int64),
        mutation_sigma=cfg.mutation_sigma,
        train_config=cfg,
        game_config=game,
        history_path=history_path,
    )
    _capture_rng_state(state, rng)
    return state


def save_state(ckpt_dir: str, state: TrainState, rng: np.random.Generator | None = None) -> None:
    """Persist ``state`` atomically into ``ckpt_dir``.

    The state is first written to ``state.npz.tmp`` and then moved into place with
    :func:`os.replace`, so a crash mid-write leaves the previous checkpoint intact.

    Args:
        ckpt_dir: Directory that receives ``state.npz`` and ``meta.json``.
        state: State to persist.
        rng: Optional live generator whose state should be captured.
    """
    directory = Path(ckpt_dir)
    directory.mkdir(parents=True, exist_ok=True)
    _capture_rng_state(state, rng)

    arrays: dict[str, Any] = {
        "format_version": np.array(FORMAT_VERSION, dtype=np.int64),
        "gen": np.array(state.gen, dtype=np.int64),
        "master_seed": np.array(state.master_seed, dtype=np.int64),
        "rng_state": np.frombuffer(state.rng_state, dtype=np.uint8),
        "py_rng_state": np.frombuffer(state.py_rng_state, dtype=np.uint8),
        "population": np.array(state.population, dtype=object),
        "pop_elo": np.asarray(state.pop_elo, dtype=np.int64),
        "hof_vectors": np.array(state.hof_vectors, dtype=object),
        "hof_elo": np.asarray(state.hof_elo, dtype=np.int64),
        "hof_gen": np.asarray(state.hof_gen, dtype=np.int64),
        "hof_games": np.asarray(state.hof_games, dtype=np.int64),
        "hof_wins": np.asarray(state.hof_wins, dtype=np.int64),
        "mutation_sigma": np.array(state.mutation_sigma, dtype=np.float64),
        "pop_fitness": np.asarray(state.pop_fitness, dtype=np.float64),
        "config_json": np.array(
            json.dumps(
                {
                    "train": state.train_config.to_dict(),
                    "game": state.game_config.to_dict(),
                }
            )
        ),
        "history_path": np.array(state.history_path),
    }

    target = directory / "state.npz"
    tmp = directory / "state.npz.tmp"
    with open(tmp, "wb") as handle:
        np.savez(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, target)

    meta = {
        "last_gen": int(state.gen),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "num_pop": len(state.population),
        "num_hof": len(state.hof_vectors),
        "best_elo": int(state.hof_elo.max()) if state.hof_elo.size else 1000,
        "history_path": state.history_path,
    }
    meta_tmp = directory / "meta.json.tmp"
    with open(meta_tmp, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(meta_tmp, directory / "meta.json")


def load_state(ckpt_dir: str | None) -> TrainState | None:
    """Load a checkpoint from ``ckpt_dir``.

    Args:
        ckpt_dir: Directory containing ``state.npz``; ``None`` is accepted and
            yields ``None`` so callers can use it as a "does it exist" probe.

    Returns:
        The restored :class:`TrainState`, or ``None`` when no checkpoint exists.

    Raises:
        RuntimeError: If the checkpoint format is newer or incompatible.
    """
    if ckpt_dir is None:
        return None
    path = Path(ckpt_dir) / "state.npz"
    if not path.exists():
        return None

    with np.load(path, allow_pickle=True) as data:
        version = int(data["format_version"]) if "format_version" in data else 0
        if version > FORMAT_VERSION:
            raise RuntimeError(
                f"checkpoint format {version} is newer than supported {FORMAT_VERSION}; "
                "upgrade pixelwars or start a fresh run"
            )
        config_json = json.loads(str(data["config_json"])) if "config_json" in data else {}
        train_config = TrainConfig.from_dict(config_json.get("train", {}))
        game_config = GameConfig.from_dict(config_json.get("game", {}))

        population = [np.asarray(v, dtype=np.float32) for v in data["population"]]
        hof_vectors = [np.asarray(v, dtype=np.float32) for v in data["hof_vectors"]]

        state = TrainState(
            gen=int(data["gen"]),
            master_seed=int(data["master_seed"]),
            population=population,
            pop_elo=np.asarray(data["pop_elo"], dtype=np.int64),
            hof_vectors=hof_vectors,
            hof_elo=np.asarray(data["hof_elo"], dtype=np.int64),
            hof_gen=np.asarray(data["hof_gen"], dtype=np.int64),
            hof_games=np.asarray(data["hof_games"], dtype=np.int64),
            hof_wins=np.asarray(data["hof_wins"], dtype=np.int64),
            mutation_sigma=float(data["mutation_sigma"]),
            pop_fitness=(
                np.asarray(data["pop_fitness"], dtype=np.float64)
                if "pop_fitness" in data
                else np.zeros(0, dtype=np.float64)
            ),
            train_config=train_config,
            game_config=game_config,
            rng_state=bytes(np.asarray(data["rng_state"], dtype=np.uint8).tobytes()),
            py_rng_state=bytes(np.asarray(data["py_rng_state"], dtype=np.uint8).tobytes()),
            history_path=str(data["history_path"]) if "history_path" in data else "",
        )
    return state


def append_history(history_path: str, record: dict[str, Any]) -> None:
    """Append one JSON line to the history file.

    Args:
        history_path: Destination file; parent directories are created.
        record: JSON-serialisable record to append.
    """
    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def read_history(history_path: str) -> list[dict[str, Any]]:
    """Read all history records, skipping malformed lines.

    Args:
        history_path: File written by :func:`append_history`.

    Returns:
        The parsed records in file order (empty when the file is missing).
    """
    path = Path(history_path)
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def restore_generators(state: TrainState) -> tuple[np.random.Generator, None]:
    """Restore the numpy generator saved in ``state``.

    Args:
        state: State previously produced by :func:`save_state`.

    Returns:
        ``(generator, None)``; the second element exists so callers can mirror
        the tuple form used elsewhere in the project.
    """
    if not state.rng_state:
        return np.random.default_rng(state.master_seed), None
    generator = np.random.default_rng()
    generator.bit_generator.state = pickle.loads(state.rng_state)
    return generator, None


def restore_py_random(state: TrainState) -> None:
    """Restore the global ``random`` module state saved in ``state``."""
    if state.py_rng_state:
        random.setstate(pickle.loads(state.py_rng_state))

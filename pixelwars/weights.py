"""Weight import/export for checkpoints and single policies.

Two workflows are supported:

* **Continue training** — :func:`export_weights` writes a portable ``.npz`` with
  the population, the hall of fame, the Elo ratings and both configurations;
  :func:`import_weights` rebuilds a :class:`~pixelwars.checkpoint.TrainState`
  that :func:`pixelwars.evolve.run_one_generation` can keep training.
* **Grab one genome** — :func:`export_policy` / :func:`load_policy` move a single
  :class:`~pixelwars.agents.Policy` in and out of a battle or a script.

The on-disk format is a plain ``.npz`` so files stay small (a 64-member
population is a few megabytes) and load with nothing but numpy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .agents import Policy
from .checkpoint import TrainState
from .config import GameConfig, TrainConfig

#: Version of the weights document layout.
WEIGHTS_VERSION: int = 1


def _config_json(state: TrainState) -> np.ndarray:
    """Serialise both configurations of ``state`` into a numpy string array."""
    return np.array(
        json.dumps(
            {"train": state.train_config.to_dict(), "game": state.game_config.to_dict()}
        )
    )


def export_weights(state: TrainState, path: str) -> str:
    """Write the full training state as a portable weights file.

    Args:
        state: State whose population, hall of fame and ratings are exported.
        path: Destination file; a ``.npz`` suffix is appended when missing.

    Returns:
        The path that was written.
    """
    target = Path(path)
    if target.suffix.lower() != ".npz":
        target = target.with_suffix(".npz")
    target.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, Any] = {
        "weights_version": np.array(WEIGHTS_VERSION, dtype=np.int64),
        "gen": np.array(state.gen, dtype=np.int64),
        "master_seed": np.array(state.master_seed, dtype=np.int64),
        "population": np.array([np.asarray(v, dtype=np.float32) for v in state.population], dtype=object),
        "pop_elo": np.asarray(state.pop_elo, dtype=np.int64),
        "pop_fitness": np.asarray(state.pop_fitness, dtype=np.float64),
        "hof_vectors": np.array([np.asarray(v, dtype=np.float32) for v in state.hof_vectors], dtype=object),
        "hof_elo": np.asarray(state.hof_elo, dtype=np.int64),
        "hof_gen": np.asarray(state.hof_gen, dtype=np.int64),
        "hof_games": np.asarray(state.hof_games, dtype=np.int64),
        "hof_wins": np.asarray(state.hof_wins, dtype=np.int64),
        "mutation_sigma": np.array(state.mutation_sigma, dtype=np.float64),
        "config_json": _config_json(state),
    }
    with open(target, "wb") as handle:
        np.savez(handle, **arrays)
    return str(target)


def import_weights(path: str) -> TrainState:
    """Load a weights file into a fresh training state.

    Args:
        path: File written by :func:`export_weights` (``.npz`` suffix optional).

    Returns:
        A :class:`~pixelwars.checkpoint.TrainState` ready to be trained further.

    Raises:
        FileNotFoundError: If neither ``path`` nor ``path.npz`` exists.
        ValueError: If the file is not a valid weights document.
    """
    target = Path(path)
    if not target.exists():
        candidate = target.with_suffix(".npz")
        if candidate.exists():
            target = candidate
        else:
            raise FileNotFoundError(f"weights not found: {path}")

    try:
        with np.load(target, allow_pickle=True) as data:
            version = int(data["weights_version"]) if "weights_version" in data else 0
            if version > WEIGHTS_VERSION:
                raise ValueError(
                    f"weights version {version} is newer than supported {WEIGHTS_VERSION}"
                )
            config_json = json.loads(str(data["config_json"])) if "config_json" in data else {}
            state = TrainState(
                gen=int(data["gen"]) if "gen" in data else 0,
                master_seed=int(data["master_seed"]) if "master_seed" in data else 42,
                population=[np.asarray(v, dtype=np.float32) for v in data["population"]],
                pop_elo=np.asarray(data["pop_elo"], dtype=np.int64)
                if "pop_elo" in data
                else np.zeros(0, dtype=np.int64),
                pop_fitness=np.asarray(data["pop_fitness"], dtype=np.float64)
                if "pop_fitness" in data
                else np.zeros(0, dtype=np.float64),
                hof_vectors=[np.asarray(v, dtype=np.float32) for v in data["hof_vectors"]]
                if "hof_vectors" in data
                else [],
                hof_elo=np.asarray(data["hof_elo"], dtype=np.int64)
                if "hof_elo" in data
                else np.zeros(0, dtype=np.int64),
                hof_gen=np.asarray(data["hof_gen"], dtype=np.int64)
                if "hof_gen" in data
                else np.zeros(0, dtype=np.int64),
                hof_games=np.asarray(data["hof_games"], dtype=np.int64)
                if "hof_games" in data
                else np.zeros(0, dtype=np.int64),
                hof_wins=np.asarray(data["hof_wins"], dtype=np.int64)
                if "hof_wins" in data
                else np.zeros(0, dtype=np.int64),
                mutation_sigma=float(data["mutation_sigma"])
                if "mutation_sigma" in data
                else 0.05,
                train_config=TrainConfig.from_dict(config_json.get("train", {})),
                game_config=GameConfig.from_dict(config_json.get("game", {})),
            )
    except (KeyError, OSError) as error:
        raise ValueError(f"not a valid weights file: {path} ({error})") from error

    if not state.population:
        raise ValueError(f"weights file contains no population: {path}")
    return state


def export_policy(policy: Policy, path: str, meta: dict[str, Any] | None = None) -> str:
    """Export a single policy as a small ``.npz`` file.

    Args:
        policy: Policy to export.
        path: Destination file; a ``.npz`` suffix is appended when missing.
        meta: Optional metadata stored alongside the weights.

    Returns:
        The path that was written.
    """
    target = Path(path)
    if target.suffix.lower() != ".npz":
        target = target.with_suffix(".npz")
    target.parent.mkdir(parents=True, exist_ok=True)

    with open(target, "wb") as handle:
        np.savez(
            handle,
            weights_version=np.array(WEIGHTS_VERSION, dtype=np.int64),
            kind=np.array("policy"),
            vector=np.asarray(policy.to_vector(), dtype=np.float32),
            obs_dim=np.array(policy.obs_dim, dtype=np.int64),
            n_actions=np.array(policy.n_actions, dtype=np.int64),
            hidden_sizes=np.array(list(policy.hidden_sizes), dtype=np.int64),
            meta=np.array(json.dumps(dict(meta or {}))),
        )
    return str(target)


def load_policy(path: str) -> Policy:
    """Load a policy written by :func:`export_policy`.

    Args:
        path: File to read (``.npz`` suffix optional).

    Returns:
        The decoded :class:`~pixelwars.agents.Policy`.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a single-policy document.
    """
    target = Path(path)
    if not target.exists():
        candidate = target.with_suffix(".npz")
        if candidate.exists():
            target = candidate
        else:
            raise FileNotFoundError(f"policy not found: {path}")

    with np.load(target, allow_pickle=True) as data:
        if "vector" not in data:
            raise ValueError(f"not a single-policy file: {path}")
        hidden = tuple(int(x) for x in data["hidden_sizes"]) if "hidden_sizes" in data else (128, 64)
        return Policy.from_vector(
            np.asarray(data["vector"], dtype=np.float32),
            int(data["obs_dim"]),
            int(data["n_actions"]),
            hidden,
        )


def load_any_policy(path: str, which: str = "best") -> Policy:
    """Load a single playable policy from *any* weights document.

    This is the entry point used to stage fights between genomes produced by
    different people: the file may be either a single-policy export
    (:func:`export_policy`) or a full training state (:func:`export_weights`),
    in which case one genome is selected out of it.

    Args:
        path: Weights file to read (``.npz`` suffix optional).
        which: Selection rule for full states: ``"best"`` takes the strongest
            current genome, ``"hof"`` the highest-rated hall-of-fame entry, and
            ``"hof:N"`` / ``"pop:N"`` an explicit index.

    Returns:
        The decoded :class:`~pixelwars.agents.Policy`.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a weights document or the selection rule
            does not match its contents.
    """
    target = Path(path)
    if not target.exists():
        candidate = target.with_suffix(".npz")
        if candidate.exists():
            target = candidate
        else:
            raise FileNotFoundError(f"weights not found: {path}")

    with np.load(target, allow_pickle=True) as data:
        keys = set(data.files)
        if "vector" in keys:
            hidden = tuple(int(x) for x in data["hidden_sizes"]) if "hidden_sizes" in keys else (128, 64)
            return Policy.from_vector(
                np.asarray(data["vector"], dtype=np.float32),
                int(data["obs_dim"]),
                int(data["n_actions"]),
                hidden,
            )
        if "population" not in keys:
            raise ValueError(f"not a weights file: {path}")

        config_json = json.loads(str(data["config_json"])) if "config_json" in keys else {}
        train_config = TrainConfig.from_dict(config_json.get("train", {}))
        game_config = GameConfig.from_dict(config_json.get("game", {}))
        hidden = tuple(train_config.hidden_sizes)
        population = [np.asarray(v, dtype=np.float32) for v in data["population"]]
        hof = [np.asarray(v, dtype=np.float32) for v in data["hof_vectors"]] if "hof_vectors" in keys else []
        # Read the ratings while the archive is still open.
        hof_elo = np.asarray(data["hof_elo"], dtype=np.int64) if "hof_elo" in keys else np.zeros(0, dtype=np.int64)

    if not population:
        raise ValueError(f"weights file contains no population: {path}")

    if which == "best":
        vector = population[0]
    elif which == "hof":
        if not hof:
            raise ValueError(f"weights file has no hall of fame: {path}")
        vector = hof[int(np.argmax(hof_elo))] if hof_elo.size else hof[0]
    elif which.startswith("hof:"):
        index = int(which.split(":", 1)[1])
        if not 0 <= index < len(hof):
            raise ValueError(f"hall-of-fame index {index} out of range (size {len(hof)})")
        vector = hof[index]
    elif which.startswith("pop:"):
        index = int(which.split(":", 1)[1])
        if not 0 <= index < len(population):
            raise ValueError(f"population index {index} out of range (size {len(population)})")
        vector = population[index]
    else:
        raise ValueError(f"unknown selection rule: {which}")

    return Policy.from_vector(vector, game_config.obs_dim, game_config.n_actions, hidden)


def describe_weights(path: str) -> dict[str, Any]:
    """Return a small summary of a weights file without decoding every genome.

    Used by the UI to label the picker rows with something more useful than a
    bare filename.

    Args:
        path: Weights file to inspect.

    Returns:
        ``{'kind': 'policy'|'state', 'gen': int, 'population': int,
        'hof': int, 'hidden': list[int], 'error': str}``; on failure ``kind`` is
        ``"invalid"`` and ``error`` explains why.
    """
    target = Path(path)
    summary: dict[str, Any] = {
        "kind": "invalid",
        "gen": 0,
        "population": 0,
        "hof": 0,
        "hidden": [],
        "error": "",
    }
    try:
        with np.load(target, allow_pickle=True) as data:
            keys = set(data.files)
            if "vector" in keys:
                summary.update(
                    kind="policy",
                    hidden=[int(x) for x in data["hidden_sizes"]]
                    if "hidden_sizes" in keys
                    else [],
                )
                return summary
            if "population" not in keys:
                summary["error"] = "no population"
                return summary
            config_json = json.loads(str(data["config_json"])) if "config_json" in keys else {}
            hidden = TrainConfig.from_dict(config_json.get("train", {})).hidden_sizes
            summary.update(
                kind="state",
                gen=int(data["gen"]) if "gen" in keys else 0,
                population=len(data["population"]),
                hof=len(data["hof_vectors"]) if "hof_vectors" in keys else 0,
                hidden=[int(x) for x in hidden],
            )
            return summary
    except Exception as error:  # noqa: BLE001 - surfaced as text in the UI
        summary["error"] = str(error)[:60]
        return summary


def merge_into_state(
    state: TrainState,
    imported: TrainState,
    mode: str = "hof",
) -> TrainState:
    """Fold imported weights into an existing training state.

    Args:
        state: State that receives the imported genomes (mutated in place).
        imported: State produced by :func:`import_weights`.
        mode: ``"hof"`` appends the imported hall of fame, ``"population"``
            replaces the population, ``"both"`` does both.

    Returns:
        The same ``state`` object.

    Raises:
        ValueError: If ``mode`` is unknown or the geometries do not match.
    """
    if mode not in ("hof", "population", "both"):
        raise ValueError("mode must be 'hof', 'population' or 'both'")
    if imported.game_config.obs_dim != state.game_config.obs_dim:
        raise ValueError("imported weights use a different observation size")
    if imported.train_config.hidden_sizes != state.train_config.hidden_sizes:
        raise ValueError("imported weights use a different network geometry")

    if mode in ("population", "both"):
        state.population = [np.asarray(v, dtype=np.float32).copy() for v in imported.population]
        state.pop_elo = np.asarray(imported.pop_elo, dtype=np.int64).copy()
        state.pop_fitness = np.asarray(imported.pop_fitness, dtype=np.float64).copy()

    if mode in ("hof", "both"):
        for vector, elo in zip(imported.hof_vectors, imported.hof_elo):
            state.hof_vectors.append(np.asarray(vector, dtype=np.float32).copy())
            state.hof_elo = np.append(state.hof_elo, int(elo))
            state.hof_gen = np.append(state.hof_gen, int(imported.gen))
            state.hof_games = np.append(state.hof_games, 0)
            state.hof_wins = np.append(state.hof_wins, 0)
        cap = state.train_config.hof_size
        while len(state.hof_vectors) > cap:
            worst = int(np.argmin(state.hof_elo))
            del state.hof_vectors[worst]
            state.hof_elo = np.delete(state.hof_elo, worst)
            state.hof_gen = np.delete(state.hof_gen, worst)
            state.hof_games = np.delete(state.hof_games, worst)
            state.hof_wins = np.delete(state.hof_wins, worst)

    state.gen = max(state.gen, imported.gen)
    return state

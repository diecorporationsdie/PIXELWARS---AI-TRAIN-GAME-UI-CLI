"""Replay persistence for watched battles.

A replay stores the complete snapshot history of a :class:`~pixelwars.ui.battle.Battle`
so it can be replayed without the policies that produced it. The format is a
compact single-line JSON document so replays stay small and diff-friendly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..env import PixelWars
from .battle import Battle

#: Version of the replay document layout.
REPLAY_VERSION: int = 1


def save_replay(battle: Battle, path: str) -> str:
    """Write ``battle`` to ``path`` as a compact JSON replay.

    Parent directories are created automatically, which makes saving into
    ``checkpoints/replays/`` work on a fresh checkout.

    Args:
        battle: Battle whose history should be stored.
        path: Destination file.

    Returns:
        The path that was written.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "version": REPLAY_VERSION,
        "meta": dict(battle.meta),
        "seed": battle.seed,
        "initial": battle.initial,
        "history": battle.history,
        "winner": battle.winner,
        "done": bool(battle.done),
    }
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    return str(target)


def load_replay(path: str) -> dict[str, Any]:
    """Read a replay written by :func:`save_replay`.

    Args:
        path: Replay file to read.

    Returns:
        The replay document with the keys ``version``, ``meta``, ``seed``,
        ``initial``, ``history``, ``winner`` and ``done``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file is not a valid replay document.
    """
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"replay not found: {path}")
    try:
        with open(target, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as error:
        raise ValueError(f"replay is not valid JSON: {path} ({error})") from error

    if not isinstance(payload, dict):
        raise ValueError(f"replay must be a JSON object: {path}")
    if "history" not in payload or "initial" not in payload:
        raise ValueError(f"replay is missing 'initial'/'history': {path}")

    version = int(payload.get("version", REPLAY_VERSION))
    if version > REPLAY_VERSION:
        raise ValueError(f"replay version {version} is newer than supported {REPLAY_VERSION}")

    payload.setdefault("meta", {})
    payload.setdefault("seed", 0)
    payload.setdefault("winner", None)
    # Replays describe finished matches; a history-less file is still "done" so
    # the viewer never tries to simulate it.
    payload.setdefault("done", True)
    return payload


def battle_from_replay(replay: dict[str, Any], battle_id: int = 1) -> Battle:
    """Rebuild a :class:`Battle` from a loaded replay document.

    The policies are replaced by inert stand-ins because the battle is already
    finished: only :attr:`Battle.current` and :attr:`Battle.history` are used for
    drawing.

    Args:
        replay: Document returned by :func:`load_replay`.
        battle_id: Id to give the reconstructed battle.

    Returns:
        A battle whose history matches the replay.
    """
    from ..agents import Policy

    history: list[dict[str, Any]] = list(replay["history"])
    initial: dict[str, Any] = dict(replay["initial"])
    grid = len(initial["owner"])

    env = PixelWars(seed=int(replay.get("seed") or 0))
    if env.config.grid != grid:  # pragma: no cover - only for hand-made replays
        raise ValueError(f"replay grid {grid} does not match the configured grid")

    dummy = Policy.from_random(
        __import__("numpy").random.default_rng(0), env.config.obs_dim, env.config.n_actions
    )
    battle = Battle(battle_id, env, {0: dummy, 1: dummy}, dict(replay.get("meta") or {}), seed=replay.get("seed"))
    battle.initial = initial
    battle.history = history
    # A replay is a static artefact: marking it done stops the arena from
    # advancing it while the user scrubs through the tabs.
    battle.done = True
    winner = replay.get("winner")
    battle.winner = int(winner) if winner is not None else None
    battle.turns = int(history[-1]["turn"]) if history else 0
    return battle


def replay_arena(replay: dict[str, Any], game_config: Any | None = None) -> Any:
    """Wrap a replay document in an :class:`~pixelwars.ui.arena.Arena` for viewing.

    The returned arena has auto-enqueue disabled and no factory, so the viewer
    only ever shows the single replayed battle.

    Args:
        replay: Document returned by :func:`load_replay`.
        game_config: Optional rules for the reconstructed environment.

    Returns:
        An :class:`~pixelwars.ui.arena.Arena` holding one finished battle.
    """
    from .arena import Arena

    arena = Arena(max_concurrent=1, auto_enqueue=False, game_config=game_config)
    battle = battle_from_replay(replay, battle_id=1)
    arena.battles[battle.id] = battle
    arena.order.append(battle.id)
    arena._next_id = battle.id + 1
    arena.selected_id = battle.id
    return arena

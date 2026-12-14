"""A single, self-contained battle that the spectator UI can render.

A :class:`Battle` owns its own environment, the two policies and the full history
of snapshots. Keeping the whole history is what makes tab switching (draw the
current frame instantly), restarting and replay saving possible without keeping
any game logic in the viewer.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..agents import Policy
from ..env import PixelWars


class Battle:
    """One match between two policies, advanced one half-move at a time.

    Attributes:
        id: Monotonically increasing identifier assigned by the arena.
        env: Environment the battle is played on.
        policies: ``{0: p0, 1: p1}`` mapping the player index to its policy.
        meta: Free-form metadata for the UI (generation, highlight kind, ...).
        history: Snapshot taken after every half-move.
        initial: Snapshot of the starting position.
        done: Whether the match has finished.
        winner: ``0``/``1`` for a player, ``-1`` for a draw, ``None`` while running.
        rng: Dedicated generator used only for tie-breaking inside ``act``.
        seed: Seed the environment was created with.
    """

    def __init__(
        self,
        id: int,
        env: PixelWars,
        policies: Mapping[int, Policy],
        meta: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> None:
        """Create a battle.

        Args:
            id: Identifier assigned by the arena.
            env: A *fresh* environment; the battle takes ownership of it.
            policies: Mapping ``{0: policy_for_p0, 1: policy_for_p1}``.
            meta: Optional metadata surfaced in the UI and in saved replays.
            seed: Seed used for the environment and the tie-break generator.
        """
        if set(policies) != {0, 1}:
            raise ValueError("policies must map both players, i.e. keys 0 and 1")
        self.id: int = int(id)
        self.env: PixelWars = env
        self.policies: dict[int, Policy] = {0: policies[0], 1: policies[1]}
        self.meta: dict[str, Any] = dict(meta or {})
        self.seed: int | None = seed if seed is not None else getattr(env, "seed", None)
        self.rng: np.random.Generator = np.random.default_rng(
            (self.seed if self.seed is not None else 0) + 104729
        )
        self.initial: dict[str, Any] = env.snapshot()
        self.history: list[dict[str, Any]] = []
        self.done: bool = False
        self.winner: int | None = None
        self.turns: int = 0

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------
    def step(self) -> None:
        """Advance the battle by exactly one half-move.

        The current player observes the board, asks its policy for an action and
        applies it. The resulting snapshot is appended to :attr:`history`. When
        the game finishes, :attr:`done` and :attr:`winner` are updated. Calling
        this on a finished battle is a no-op.
        """
        if self.done:
            return
        me: int = self.env.cur
        mask = self.env.valid_mask(me)
        obs = self.env.observe(me, mask)
        action = self.policies[me].act(obs, mask, self.rng)
        _, _, done, info = self.env.step(action)
        self.history.append(self.env.snapshot())
        self.turns = int(info.get("turns", self.env.turn))
        if done:
            self.done = True
            winner = info.get("winner")
            self.winner = int(winner) if winner is not None else -1

    def step_to_end(self, max_steps: int = 400) -> None:
        """Play until the battle finishes or ``max_steps`` moves were made.

        Args:
            max_steps: Safety cap so a pathological game cannot hang the UI.
        """
        steps = 0
        while not self.done and steps < max_steps:
            self.step()
            steps += 1
        if not self.done:
            # Step cap reached: decide by the same tie-breaks as the game rules.
            tiles0, tiles1 = self.env.tiles_pair()
            if tiles0 != tiles1:
                self.winner = 0 if tiles0 > tiles1 else 1
            elif self.env.money[0] != self.env.money[1]:
                self.winner = 0 if self.env.money[0] > self.env.money[1] else 1
            else:
                self.winner = -1
            self.done = True

    # ------------------------------------------------------------------
    # Rendering helpers
    # ------------------------------------------------------------------
    def current(self) -> dict[str, Any]:
        """Return the frame to draw: the last snapshot, or the initial position."""
        return self.history[-1] if self.history else self.initial

    def total_steps(self) -> int:
        """Return the number of half-moves already played."""
        return len(self.history)

    def progress(self) -> float:
        """Return completion in ``[0, 1]`` based on the turn limit."""
        limit = max(1, self.env.config.max_turns)
        return min(1.0, self.current()["turn"] / float(limit))

    def label(self) -> str:
        """Return a short tab label such as ``#3 gen=7 P0vP1``."""
        gen = self.meta.get("gen")
        kind = self.meta.get("kind")
        parts = [f"#{self.id}"]
        if gen is not None:
            parts.append(f"gen={gen}")
        elif kind:
            parts.append(str(kind))
        return " ".join(parts)

    def __repr__(self) -> str:
        """Return a compact debug representation."""
        return (
            f"Battle(id={self.id}, turn={self.current()['turn']}, "
            f"done={self.done}, winner={self.winner}, steps={len(self.history)})"
        )

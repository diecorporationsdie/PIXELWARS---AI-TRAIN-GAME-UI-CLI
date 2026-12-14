"""Cross-weight battle staging for the spectator UI.

The roster holds two independent "corners" — P0 and P1 — each backed by a weights
file plus a selection rule. It turns those into policies on demand, so a fight
between two genomes produced by different people is just:

    roster.set_corner(0, "alice_weights.npz", "best")
    roster.set_corner(1, "bob_weights.npz", "hof")
    arena.enqueue(*roster.pair(), seed=7, meta=roster.meta())

Each corner may also fall back to the live training state ("Live" source), which
is what the auto-enqueue factory keeps using when no file is chosen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..agents import Policy
from ..config import GameConfig
from ..weights import load_any_policy

#: Sentinel meaning "use the live training population instead of a file".
LIVE_SOURCE: str = ""


@dataclass
class Corner:
    """One side of a staged fight.

    Attributes:
        path: Weights file backing this corner; empty means "live training".
        rule: Selection rule passed to :func:`pixelwars.weights.load_any_policy`.
        label: Short human-readable name shown in the UI.
        error: Message of the last load failure, if any.
    """

    path: str = LIVE_SOURCE
    rule: str = "best"
    label: str = "live"
    error: str = ""

    @property
    def is_live(self) -> bool:
        """Whether this corner uses the live training state."""
        return not self.path


@dataclass
class Roster:
    """Two corners plus the cache that turns them into policies.

    Attributes:
        game_config: Rules used to validate decoded genomes.
        corners: ``{0: Corner, 1: Corner}``.
    """

    game_config: GameConfig = field(default_factory=GameConfig)
    corners: dict[int, Corner] = field(
        default_factory=lambda: {0: Corner(label="live P0"), 1: Corner(label="live P1")}
    )
    _cache: dict[tuple[str, str], Policy] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------
    def set_corner(
        self,
        side: int,
        path: str | Path | None,
        rule: str = "best",
        label: str | None = None,
    ) -> Corner:
        """Point one corner at a weights file (or back at the live state).

        Args:
            side: ``0`` or ``1``.
            path: Weights file, or ``None``/``""`` to use the live training state.
            rule: Selection rule inside a full training state: ``"best"``,
                ``"hof"``, ``"pop:N"`` or ``"hof:N"``.
            label: Optional display name; defaults to the file stem.

        Returns:
            The updated :class:`Corner`.

        Raises:
            ValueError: If ``side`` is not 0 or 1.
        """
        if side not in (0, 1):
            raise ValueError("side must be 0 or 1")
        target = str(path) if path else LIVE_SOURCE
        corner = Corner(
            path=target,
            rule=rule,
            label=label or (Path(target).stem if target else f"live P{side}"),
        )
        self.corners[side] = corner
        self._cache.clear()
        return corner

    def corner(self, side: int) -> Corner:
        """Return the corner for ``side``.

        Args:
            side: ``0`` or ``1``.
        """
        return self.corners[side]

    def both_are_live(self) -> bool:
        """Whether neither corner points at a file."""
        return all(corner.is_live for corner in self.corners.values())

    def describe(self) -> str:
        """Return a compact ``P0 vs P1`` label for the status bar."""
        return f"P0 {self.corners[0].label} vs P1 {self.corners[1].label}"

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------
    def policy_for(
        self,
        side: int,
        live_factory: Callable[[int], Policy] | None = None,
    ) -> Policy:
        """Return the policy that should play ``side``.

        Args:
            side: ``0`` or ``1``.
            live_factory: Callable returning a policy for a side when that corner
                is live; required in that case.

        Returns:
            The resolved :class:`~pixelwars.agents.Policy`.

        Raises:
            ValueError: If a corner is live and no ``live_factory`` was supplied,
                or if the weights file cannot provide a genome.
        """
        corner = self.corners[side]
        if corner.is_live:
            if live_factory is None:
                raise ValueError(f"corner P{side} is live but no live factory was supplied")
            return live_factory(side)

        key = (corner.path, corner.rule)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        try:
            policy = load_any_policy(corner.path, corner.rule)
        except (FileNotFoundError, ValueError) as error:
            corner.error = str(error)
            raise
        corner.error = ""

        if policy.obs_dim != self.game_config.obs_dim:
            raise ValueError(
                f"P{side} weights expect obs_dim {policy.obs_dim}, "
                f"this game uses {self.game_config.obs_dim}"
            )
        self._cache[key] = policy
        return policy

    def pair(
        self,
        live_factory: Callable[[int], Policy] | None = None,
    ) -> tuple[Policy, Policy]:
        """Resolve both corners into a ``(p0, p1)`` pair.

        Args:
            live_factory: Callable for corners that still point at live training.

        Returns:
            The two policies.
        """
        return (
            self.policy_for(0, live_factory),
            self.policy_for(1, live_factory),
        )

    def meta(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return battle metadata describing the staged pairing.

        Args:
            extra: Additional keys to merge into the result.
        """
        meta: dict[str, Any] = {
            "kind": "cross_weights",
            "p0_source": self.corners[0].label,
            "p1_source": self.corners[1].label,
        }
        if extra:
            meta.update(extra)
        return meta

    def summary(self) -> dict[str, Any]:
        """Return a UI-friendly description of both corners."""
        return {
            side: {
                "label": corner.label,
                "path": corner.path,
                "rule": corner.rule,
                "live": corner.is_live,
                "error": corner.error,
            }
            for side, corner in self.corners.items()
        }


def list_weight_files(ckpt_dir: str, extra_roots: list[str] | None = None) -> list[Path]:
    """Collect every weights file the picker should offer.

    Args:
        ckpt_dir: Checkpoint directory whose ``exports/`` folder is scanned first.
        extra_roots: Additional directories to scan (for weights from other people).

    Returns:
        Unique ``.npz`` paths, sorted by name, with ``state.npz`` excluded.
    """
    roots = [Path(ckpt_dir) / "exports", Path(ckpt_dir), Path(".")]
    for root in extra_roots or []:
        roots.append(Path(root))

    found: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.glob("*.npz")):
            resolved = path.resolve()
            if path.name == "state.npz" or resolved in seen:
                continue
            seen.add(resolved)
            found.append(path)
    return found


def random_live_pair(
    population: list[Policy],
    rng: np.random.Generator,
) -> tuple[Policy, Policy]:
    """Pick two distinct policies out of ``population`` at random.

    Args:
        population: Candidate policies.
        rng: Generator used for the draw.

    Returns:
        A pair of policies; the same object twice only when the pool has one item.
    """
    if not population:
        raise ValueError("population is empty")
    if len(population) == 1:
        return population[0], population[0]
    first = int(rng.integers(len(population)))
    second = int(rng.integers(len(population)))
    while second == first:
        second = int(rng.integers(len(population)))
    return population[first], population[second]

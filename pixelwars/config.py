"""Configuration objects for the ``pixelwars`` project.

The module intentionally has no dependencies on the rest of the package so that
it can be imported from anywhere (environment, agents, UI) without cycles.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

# ---------------------------------------------------------------------------
# Fixed board geometry (kept as module constants: the rules are frozen).
# ---------------------------------------------------------------------------
GRID: int = 12
CELLS: int = GRID * GRID
#: Five buildable types: farm, crystal, soldier, raider, turret.
ACTIONS_PER_TYPE: int = CELLS
N_ACTIONS: int = 5 * CELLS + 1
OBS_CHANNELS: int = 14
OBS_SCALARS: int = 9
OBS_DIM: int = GRID * GRID * OBS_CHANNELS + OBS_SCALARS

#: The buildable types, in action-block order. Kept in sync with ``env``.
BUILDABLE_TYPES: tuple[int, ...] = (1, 2, 3, 4, 5)

WAIT_ACTION: int = len(BUILDABLE_TYPES) * CELLS


@dataclass
class GameConfig:
    """Rules of a single PixelWars match.

    The defaults are the canonical, frozen ruleset; changing them is not
    supported by the balance of the project but the fields exist so tests and
    tools can use a smaller board or shorter games.
    """

    grid: int = GRID
    max_turns: int = 200
    start_money: int = 5
    farm_income: int = 1
    farm_timer_period: int = 3
    spawn_attempts: int = 3
    spawn_radius: int = 2
    cost_farm: int = 1
    cost_crystal: int = 2
    cost_soldier: int = 3
    cost_raider: int = 4
    cost_turret: int = 3
    #: Turns a newly placed building spends under construction. A building is
    #: inert (no income, no crystal aura, no movement, no attack) until its
    #: ``build_timer`` reaches zero.
    build_farm: int = 1
    build_crystal: int = 2
    build_soldier: int = 1
    build_raider: int = 2
    build_turret: int = 2
    hp_farm: int = 1
    hp_crystal: int = 2
    hp_soldier: int = 1
    hp_raider: int = 2
    hp_turret: int = 3
    #: The home base every player must defend. Losing it ends the game.
    hp_base: int = 8
    #: Damage a soldier deals per attack, and how far it can strike.
    soldier_damage: int = 1
    soldier_range: int = 1
    #: Raiders are the siege unit: they hit buildings hard but cannot fight back.
    raider_damage: int = 2
    raider_range: int = 1
    #: Turrets are the counter to raiders: they shoot the closest enemy in range
    #: during the owning player's soldier phase, without moving.
    turret_damage: int = 1
    turret_range: int = 3
    max_steps_per_game: int = 400
    #: When true each side's two starting farms are drawn at random inside that
    #: player's own half of the board instead of the fixed corner layout.
    random_start: bool = False

    # -- derived helpers ---------------------------------------------------
    @property
    def cells(self) -> int:
        """Number of board cells (``grid * grid``)."""
        return self.grid * self.grid

    @property
    def n_actions(self) -> int:
        """Size of the discrete action space (5 * cells + WAIT)."""
        return len(BUILDABLE_TYPES) * self.cells + 1

    @property
    def wait_action(self) -> int:
        """Index of the WAIT action."""
        return len(BUILDABLE_TYPES) * self.cells

    @property
    def costs(self) -> dict[int, int]:
        """Mapping ``type -> money cost`` for every buildable type."""
        return {
            1: self.cost_farm,
            2: self.cost_crystal,
            3: self.cost_soldier,
            4: self.cost_raider,
            5: self.cost_turret,
        }

    @property
    def hp_max(self) -> dict[int, int]:
        """Mapping ``type -> maximum hit points``."""
        return {
            1: self.hp_farm,
            2: self.hp_crystal,
            3: self.hp_soldier,
            4: self.hp_raider,
            5: self.hp_turret,
            6: self.hp_base,
        }

    @property
    def build_time(self) -> dict[int, int]:
        """Mapping ``type -> turns spent under construction``."""
        return {
            1: self.build_farm,
            2: self.build_crystal,
            3: self.build_soldier,
            4: self.build_raider,
            5: self.build_turret,
            6: 0,
        }

    @property
    def unit_damage(self) -> dict[int, int]:
        """Mapping ``type -> damage per attack`` for the combat units."""
        return {3: self.soldier_damage, 4: self.raider_damage, 5: self.turret_damage}

    @property
    def unit_range(self) -> dict[int, int]:
        """Mapping ``type -> attack range in Manhattan distance``."""
        return {3: self.soldier_range, 4: self.raider_range, 5: self.turret_range}

    @property
    def obs_dim(self) -> int:
        """Flattened observation size expected by :class:`pixelwars.agents.Policy`."""
        return self.grid * self.grid * OBS_CHANNELS + OBS_SCALARS

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as a plain JSON-serialisable dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GameConfig":
        """Build a configuration from a dict, ignoring unknown keys."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class TrainConfig:
    """Hyper-parameters of the evolutionary training loop."""

    population_size: int = 64
    elite_size: int = 6
    games_per_eval: int = 20
    hof_size: int = 64
    hof_opponents_per_eval: int = 8
    pop_opponents_per_eval: int = 16
    mutation_sigma: float = 0.05
    mutation_sigma_decay: float = 0.999
    crossover_prob: float = 0.5
    elo_k: int = 32
    hof_dedup_distance: float = 0.1
    eval_seed_base: int = 10000
    hidden_sizes: tuple[int, ...] = (128, 64)

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as a plain JSON-serialisable dict."""
        data = asdict(self)
        data["hidden_sizes"] = list(self.hidden_sizes)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        """Build a configuration from a dict, ignoring unknown keys."""
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in data.items() if k in known}
        if "hidden_sizes" in clean:
            clean["hidden_sizes"] = tuple(int(x) for x in clean["hidden_sizes"])
        return cls(**clean)

    def apply_overrides(self, overrides: dict[str, Any]) -> "TrainConfig":
        """Return a copy with the given fields overridden."""
        merged = self.to_dict()
        merged.update(overrides)
        return TrainConfig.from_dict(merged)

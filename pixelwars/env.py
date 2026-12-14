"""PixelWars game environment.

A two-player, turn-based board game on a 12x12 grid. Every cell holds an
``(owner, type, hp, build_timer)`` tuple.

Unit and building roles
-----------------------
``FARM``     economy: pays income every half-move.
``CRYSTAL``  area denial: blocks farms/soldiers around itself.
``SOLDIER``  line infantry: attacks adjacent enemies, otherwise advances.
``RAIDER``   siege: high damage, may only strike *buildings*, cannot defend.
``TURRET``   static defence: shoots the nearest enemy unit in range, never moves.
``BASE``     home objective: losing it loses the game.

Victory
-------
**The only way to win is to destroy the enemy base.** The turn limit no longer
awards a win on tile count; if time runs out the match is a draw, which makes
every game a genuine siege rather than a land-grab race.

Newly placed buildings spend a few turns under construction and are inert until
the timer runs out: a farm pays no income, a crystal projects no aura, a soldier
neither attacks nor moves.

The rules are deterministic for a given ``seed``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import GameConfig

#: Cell owners.
EMPTY: int = 0
P0: int = 1
P1: int = 2

#: Cell types.
NONE: int = 0
FARM: int = 1
CRYSTAL: int = 2
SOLDIER: int = 3
RAIDER: int = 4
TURRET: int = 5
BASE: int = 6

#: Types a player may place (the base is pre-placed and never buildable).
BUILDABLE: tuple[int, ...] = (FARM, CRYSTAL, SOLDIER, RAIDER, TURRET)
#: Types that occupy a cell as a mobile combat unit.
UNITS: tuple[int, ...] = (SOLDIER, RAIDER)
#: Types that are buildings (targets a raider may strike).
STRUCTURES: tuple[int, ...] = (FARM, CRYSTAL, TURRET, BASE)

#: Stride used to encode ``owner * _TYPE_STRIDE + type`` into a lookup table.
#: Must be larger than the biggest type id (``BASE == 6``).
_TYPE_STRIDE: int = 8
#: Number of codes covering the three owners.
_CODE_COUNT: int = 3 * _TYPE_STRIDE

_NEIGHBOURS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


class PixelWars:
    """Turn-based board game used for self-play training.

    Attributes:
        owner: ``int8`` array ``(grid, grid)`` with ``0`` empty, ``1`` P0, ``2`` P1.
        type: ``int8`` array ``(grid, grid)`` with the building type per cell.
        hp: ``int8`` array ``(grid, grid)`` with the current hit points.
        build: ``int8`` array ``(grid, grid)`` with remaining construction turns.
        money: ``[P0, P1]`` money balances.
        turn: Number of half-moves played so far.
        cur: Index of the player that has to move next.
        farm_timer: Counter driving the periodic free-farm spawn.
        done: Whether the game is over.
        winner: ``0``/``1`` for a player, ``-1`` for a draw, ``None`` while running.
        bases: ``{0: (r, c), 1: (r, c)}`` home-base coordinates.
    """

    def __init__(self, seed: int = 0, config: GameConfig | None = None) -> None:
        """Create a fresh game.

        Args:
            seed: Seed of the internal ``numpy`` generator; makes the game
                reproducible.
            config: Optional rule overrides, defaults to :class:`GameConfig`.
        """
        self.config: GameConfig = config or GameConfig()
        self.seed: int = int(seed)
        self.rng: np.random.Generator = np.random.default_rng(self.seed)

        n: int = self.config.grid
        self.owner: np.ndarray = np.zeros((n, n), dtype=np.int8)
        self.type: np.ndarray = np.zeros((n, n), dtype=np.int8)
        self.hp: np.ndarray = np.zeros((n, n), dtype=np.int8)
        self.build: np.ndarray = np.zeros((n, n), dtype=np.int8)
        self.money: list[int] = [self.config.start_money, self.config.start_money]
        self.turn: int = 0
        self.cur: int = 0
        self.farm_timer: int = 0
        self.done: bool = False
        self.winner: int | None = None
        self.bases: dict[int, tuple[int, int]] = {0: (0, 0), 1: (n - 1, n - 1)}

        #: Cached crystal exclusion zone; invalidated whenever a cell changes.
        self._zone_cache: np.ndarray | None = None
        self._zone_dirty: bool = True
        #: Cached observation lookup tables (one per player).
        self._onehot_cache: list[np.ndarray | None] = [None, None]
        self._hp_cache: np.ndarray | None = None

        self._start()

    # ------------------------------------------------------------------
    # Setup and bookkeeping
    # ------------------------------------------------------------------
    def _start(self) -> None:
        """Place bases and starting farms, then reset all scalar state.

        With ``config.random_start`` each player gets its two starting farms at a
        random spot inside *its own* half of the board, so neither side is ever
        handed the other's territory. The base stays anchored in the player's
        corner, which keeps the "defend your home" objective symmetric.
        """
        n: int = self.config.grid
        self.bases = {0: (0, 0), 1: (n - 1, n - 1)}
        self._put(0, 0, P0, BASE)
        self._put(n - 1, n - 1, P1, BASE)

        if self.config.random_start:
            for player, (r0, r1) in ((0, (0, n // 2)), (1, (n // 2, n))):
                self._place_start_pair(player + 1, r0, r1)
        else:
            self._put(0, 1, P0, FARM)
            self._put(n - 1, n - 2, P1, FARM)

        self.money = [self.config.start_money, self.config.start_money]
        self.turn = 0
        self.cur = 0
        self.farm_timer = 0
        self.done = False
        self.winner = None

    def _place_start_pair(self, owner: int, row_lo: int, row_hi: int) -> None:
        """Place two adjacent farms for ``owner`` inside rows ``[row_lo, row_hi)``.

        Args:
            owner: ``P0`` or ``P1``.
            row_lo: Inclusive first row of the player's own half.
            row_hi: Exclusive last row of the player's own half.
        """
        n: int = self.config.grid
        rows = np.arange(row_lo, row_hi)
        anchor_r = int(rows[int(self.rng.integers(rows.size))])
        anchor_c = int(self.rng.integers(n))
        if int(self.owner[anchor_r, anchor_c]) != EMPTY:
            free = [
                (r, c)
                for r in range(row_lo, row_hi)
                for c in range(n)
                if int(self.owner[r, c]) == EMPTY
            ]
            if not free:
                return
            anchor_r, anchor_c = free[int(self.rng.integers(len(free)))]
        self._put(anchor_r, anchor_c, owner, FARM)

        neighbours: list[tuple[int, int]] = []
        for dr, dc in _NEIGHBOURS:
            rr, cc = anchor_r + dr, anchor_c + dc
            if row_lo <= rr < row_hi and 0 <= cc < n and int(self.owner[rr, cc]) == EMPTY:
                neighbours.append((rr, cc))
        if neighbours:
            second = neighbours[int(self.rng.integers(len(neighbours)))]
            self._put(second[0], second[1], owner, FARM)
            return

        free = [
            (r, c)
            for r in range(row_lo, row_hi)
            for c in range(n)
            if int(self.owner[r, c]) == EMPTY
        ]
        if free:
            second = free[int(self.rng.integers(len(free)))]
            self._put(second[0], second[1], owner, FARM)

    def reset(self, seed: int | None = None) -> None:
        """Reset the board to the starting position.

        Args:
            seed: When given, replace the internal RNG with a fresh one seeded
                with this value.
        """
        if seed is not None:
            self.seed = int(seed)
            self.rng = np.random.default_rng(self.seed)
        n: int = self.config.grid
        self.owner = np.zeros((n, n), dtype=np.int8)
        self.type = np.zeros((n, n), dtype=np.int8)
        self.hp = np.zeros((n, n), dtype=np.int8)
        self.build = np.zeros((n, n), dtype=np.int8)
        self._zone_cache = None
        self._zone_dirty = True
        self._start()

    def _put(self, r: int, c: int, owner: int, type_: int, build_timer: int = 0) -> None:
        """Write a fresh cell at ``(r, c)``.

        Args:
            r: Row.
            c: Column.
            owner: ``P0`` or ``P1``.
            type_: Building type.
            build_timer: Remaining construction turns; ``0`` means ready.
        """
        self.owner[r, c] = owner
        self.type[r, c] = type_
        self.hp[r, c] = self.config.hp_max[type_]
        self.build[r, c] = build_timer
        self._zone_dirty = True

    def tiles(self, me: int) -> int:
        """Return how many cells player ``me`` owns."""
        return int(np.count_nonzero(self.owner == me + 1))

    def tiles_pair(self) -> tuple[int, int]:
        """Return ``(tiles_p0, tiles_p1)`` in a single pass over the board."""
        flat = self.owner.reshape(-1)
        return int(np.count_nonzero(flat == P0)), int(np.count_nonzero(flat == P1))

    def base_of(self, me: int) -> tuple[int, int]:
        """Return the home-base coordinates of player ``me``."""
        return self.bases[me]

    def base_hp(self, me: int) -> int:
        """Return the current hit points of player ``me``'s base (0 if destroyed)."""
        r, c = self.bases[me]
        if int(self.type[r, c]) != BASE or int(self.owner[r, c]) != me + 1:
            return 0
        return int(self.hp[r, c])

    def base_alive(self, me: int) -> bool:
        """Whether player ``me``'s base is still standing."""
        return self.base_hp(me) > 0

    def is_ready(self, r: int, c: int) -> bool:
        """Whether the building at ``(r, c)`` has finished construction.

        Args:
            r: Row.
            c: Column.
        """
        return int(self.build[r, c]) <= 0

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------
    def _neighbour_mask(self, mask: np.ndarray) -> np.ndarray:
        """Return cells that have at least one 4-neighbour where ``mask`` is true."""
        n: int = self.config.grid
        padded = np.zeros((n + 2, n + 2), dtype=bool)
        padded[1:-1, 1:-1] = mask
        return (
            padded[0:n, 1 : n + 1]
            | padded[2 : n + 2, 1 : n + 1]
            | padded[1 : n + 1, 0:n]
            | padded[1 : n + 1, 2 : n + 2]
        )

    def _crystal_zone(self) -> np.ndarray:
        """Return cells in Chebyshev radius 1 of any *completed* crystal.

        Crystals still under construction project no aura, so the result is
        cached and recomputed only after the board changed.

        Returns:
            A boolean grid; the caller must not mutate it.
        """
        if not self._zone_dirty and self._zone_cache is not None:
            return self._zone_cache
        n: int = self.config.grid
        crystals = (self.type == CRYSTAL) & (self.build <= 0)
        if not crystals.any():
            zone = np.zeros((n, n), dtype=bool)
        else:
            padded = np.zeros((n + 2, n + 2), dtype=bool)
            padded[1:-1, 1:-1] = crystals
            zone = np.zeros((n, n), dtype=bool)
            for dr in (0, 1, 2):
                for dc in (0, 1, 2):
                    zone |= padded[dr : dr + n, dc : dc + n]
        self._zone_cache = zone
        self._zone_dirty = False
        return zone

    def _has_own_neighbour(self, r: int, c: int, me: int) -> bool:
        """Whether ``(r, c)`` touches a cell owned by ``me``."""
        n: int = self.config.grid
        mine: int = me + 1
        for dr, dc in _NEIGHBOURS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < n and 0 <= cc < n and int(self.owner[rr, cc]) == mine:
                return True
        return False

    def can_place(self, me: int, r: int, c: int, type_: int) -> bool:
        """Check whether ``me`` may place ``type_`` at ``(r, c)`` right now.

        Args:
            me: Player index (0 or 1).
            r: Row of the target cell.
            c: Column of the target cell.
            type_: One of the entries of :data:`BUILDABLE`.

        Returns:
            ``True`` when the placement is legal.
        """
        n: int = self.config.grid
        if type_ not in BUILDABLE:
            return False
        if not (0 <= r < n and 0 <= c < n):
            return False
        if int(self.owner[r, c]) != EMPTY:
            return False
        if self.money[me] < self.config.costs[type_]:
            return False
        if not self._has_own_neighbour(r, c, me):
            return False
        if type_ != CRYSTAL and self._crystal_zone()[r, c]:
            return False
        return True

    # ------------------------------------------------------------------
    # Action space
    # ------------------------------------------------------------------
    def action_type(self, action: int) -> int:
        """Return the building type encoded by ``action`` (``NONE`` for WAIT)."""
        if action >= self.config.wait_action:
            return NONE
        return action // self.config.cells + FARM

    def action_cell(self, action: int) -> tuple[int, int]:
        """Return ``(row, col)`` targeted by ``action`` (``(-1, -1)`` for WAIT)."""
        if action >= self.config.wait_action:
            return (-1, -1)
        idx: int = action % self.config.cells
        return (idx // self.config.grid, idx % self.config.grid)

    def action_of(self, r: int, c: int, type_: int) -> int:
        """Return the action index placing ``type_`` at ``(r, c)``."""
        return (type_ - FARM) * self.config.cells + r * self.config.grid + c

    def valid_mask(self, me: int) -> np.ndarray:
        """Return the boolean legality mask of all actions for ``me``.

        Args:
            me: Player index (0 or 1).

        Returns:
            A fresh ``bool`` array of length ``5*cells + 1``. WAIT is always legal.
        """
        cells: int = self.config.cells
        mask = np.empty(self.config.n_actions, dtype=bool)
        mask[self.config.wait_action] = True

        free = (self.owner == EMPTY) & self._neighbour_mask(self.owner == me + 1)
        money: int = self.money[me]
        flat = free.reshape(-1)
        blocked_flat = (free & ~self._crystal_zone()).reshape(-1)

        for type_ in BUILDABLE:
            lo = (type_ - FARM) * cells
            if money < self.config.costs[type_]:
                mask[lo : lo + cells] = False
            elif type_ == CRYSTAL:
                mask[lo : lo + cells] = flat
            else:
                mask[lo : lo + cells] = blocked_flat
        return mask

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def observe(self, me: int, mask: np.ndarray | None = None) -> np.ndarray:
        """Return the self-centric observation for player ``me``.

        The observation is always expressed from ``me``'s point of view, so a
        single network can play both sides. Channels per cell:

        ``0..2``  owner one-hot ``{empty, me, opponent}``
        ``3..7``  type one-hot ``{farm, crystal, soldier, raider, turret}``
        ``8``     hp normalised by the type maximum
        ``9``     1.0 when the cell accepts at least one building for ``me``
        ``10``    my base marker
        ``11``    enemy base marker
        ``12``    normalised construction progress (1.0 = finished)
        ``13``    1.0 while the cell is still under construction

        Args:
            me: Player index (0 or 1) observing the board.
            mask: Optional pre-computed :meth:`valid_mask` result; passing it
                avoids recomputing the legality mask.

        Returns:
            ``float32`` array of length ``grid*grid*14 + 9``.
        """
        n: int = self.config.grid
        mine: int = me + 1
        theirs: int = (1 - me) + 1

        grid = np.zeros((n, n, 14), dtype=np.float32)
        # ``owner * 8 + type`` keeps the 7 type values from colliding with the
        # next owner (BASE == 6 would alias owner 1 / type 0 under a *4 stride).
        codes = (self.owner.astype(np.int16) * _TYPE_STRIDE + self.type).reshape(-1)
        grid[:, :, :8] = self._onehot_table(me)[codes].reshape(n, n, 8)

        hp_scale = self._hp_scale_table()[codes]
        grid[:, :, 8] = (self.hp.reshape(-1).astype(np.float32) * hp_scale).reshape(n, n)

        if mask is None:
            mask = self.valid_mask(me)
        placeable = mask[: self.config.wait_action].reshape(len(BUILDABLE), n, n).any(axis=0)
        grid[:, :, 9] = placeable

        my_base = self.bases[me]
        enemy_base = self.bases[1 - me]
        grid[my_base[0], my_base[1], 10] = 1.0
        grid[enemy_base[0], enemy_base[1], 11] = 1.0

        busy = (self.build > 0) & (self.owner != EMPTY)
        grid[:, :, 12] = 1.0
        if busy.any():
            total = np.zeros((n, n), dtype=np.float32)
            for type_, turns in self.config.build_time.items():
                if turns <= 0:
                    continue
                sel = self.type == type_
                if sel.any():
                    total[sel] = float(turns)
            elapsed = np.clip(total - self.build.astype(np.float32), 0.0, None)
            progress = np.where(total > 0, elapsed / np.maximum(total, 1.0), 1.0)
            grid[:, :, 12] = np.where(busy, progress, 1.0)
            grid[:, :, 13] = busy.astype(np.float32)

        my_tiles = int(np.count_nonzero(self.owner == mine))
        opp_tiles = int(np.count_nonzero(self.owner == theirs))
        scalars = np.array(
            [
                self.money[me] / 20.0,
                self.money[1 - me] / 20.0,
                self.turn / float(self.config.max_turns),
                my_tiles / float(self.config.cells),
                opp_tiles / float(self.config.cells),
                self.farm_timer / float(self.config.farm_timer_period),
                self.base_hp(me) / float(max(1, self.config.hp_base)),
                self.base_hp(1 - me) / float(max(1, self.config.hp_base)),
                1.0 if self.base_alive(me) else 0.0,
            ],
            dtype=np.float32,
        )
        flat = np.concatenate([grid.reshape(-1), scalars])
        return flat.astype(np.float32, copy=False)

    def _onehot_table(self, me: int) -> np.ndarray:
        """Return the cached owner/type one-hot table for ``me``.

        Row ``owner * _TYPE_STRIDE + type`` holds
        ``[empty, me, opponent, farm, crystal, soldier, raider, turret]`` flags,
        so a single fancy-index builds eight channels at once. The base shares
        the "no building" row of the type block; it is marked by channels 10/11.
        """
        table = self._onehot_cache[me]
        if table is not None:
            return table
        table = np.zeros((_CODE_COUNT, 8), dtype=np.float32)
        for owner in (EMPTY, P0, P1):
            owner_slot = 0 if owner == EMPTY else (1 if owner == me + 1 else 2)
            for type_ in (NONE, FARM, CRYSTAL, SOLDIER, RAIDER, TURRET, BASE):
                code = owner * _TYPE_STRIDE + type_
                table[code, owner_slot] = 1.0
                if FARM <= type_ <= TURRET:
                    table[code, 2 + type_] = 1.0
        self._onehot_cache[me] = table
        return table

    def _hp_scale_table(self) -> np.ndarray:
        """Return the cached ``1/hp_max`` scale per ``owner*_TYPE_STRIDE+type`` code."""
        table = self._hp_cache
        if table is not None:
            return table
        table = np.zeros(_CODE_COUNT, dtype=np.float32)
        for type_, hp_max in self.config.hp_max.items():
            for owner in (EMPTY, P0, P1):
                table[owner * _TYPE_STRIDE + type_] = 1.0 / float(hp_max)
        self._hp_cache = table
        return table

    # ------------------------------------------------------------------
    # Stepping
    # ------------------------------------------------------------------
    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """Apply ``action`` for the current player and advance the game.

        Args:
            action: Action index in ``[0, 5*cells]``.

        Returns:
            ``(obs_next, reward, done, info)``. ``obs_next`` is the observation
            of the player that moves next; ``reward`` is from the point of view
            of the player that just acted (+1 win, -1 loss, 0 otherwise).

        Raises:
            RuntimeError: If the game is already finished.
            ValueError: If ``action`` is out of range.
        """
        if self.done:
            raise RuntimeError("step() called on a finished game; call reset() first")
        action = int(action)
        if not 0 <= action < self.config.n_actions:
            raise ValueError(f"action {action} out of range [0, {self.config.n_actions})")

        mover: int = self.cur
        placed: tuple[int, int] | None = None

        # 1. Apply the action (illegal placements degrade to WAIT).
        if action != self.config.wait_action:
            type_ = self.action_type(action)
            r, c = self.action_cell(action)
            if self.can_place(mover, r, c, type_):
                self.money[mover] -= self.config.costs[type_]
                self._put(r, c, mover + 1, type_, self.config.build_time[type_])
                placed = (r, c)

        # 2. Farms pay income (only finished ones).
        self._pay_income()

        # 3. Free farms every ``farm_timer_period`` turns.
        self.farm_timer += 1
        if self.farm_timer >= self.config.farm_timer_period:
            self.farm_timer = 0
            self._spawn_farms()

        # 4. Units act, turrets fire.
        self._combat_phase()

        # 5. Construction progresses (the cell just placed keeps its full timer
        #    this turn), then destroyed cells are cleared.
        self._advance_construction(placed)
        dead = self.hp <= 0
        if dead.any():
            self.owner[dead] = EMPTY
            self.type[dead] = NONE
            self.hp[dead] = 0
            self.build[dead] = 0
            self._zone_dirty = True

        # 6. Hand over the turn.
        self.turn += 1
        self.cur = 1 - self.cur

        # 7. Check for termination.
        self._check_done()

        reward: float = 0.0
        if self.done:
            if self.winner == mover:
                reward = 1.0
            elif self.winner == -1 or self.winner is None:
                reward = 0.0
            else:
                reward = -1.0

        tiles0, tiles1 = self.tiles_pair()
        info: dict[str, Any] = {
            "winner": self.winner,
            "turns": self.turn,
            "tiles0": tiles0,
            "tiles1": tiles1,
            "base0": self.base_hp(0),
            "base1": self.base_hp(1),
        }
        mask = self.valid_mask(self.cur)
        return self.observe(self.cur, mask), reward, self.done, info

    def _pay_income(self) -> None:
        """Add farm income to both players' balances (ready farms only)."""
        income: int = self.config.farm_income
        ready = self.build <= 0
        for player in (0, 1):
            farms = int(
                np.count_nonzero((self.owner == player + 1) & (self.type == FARM) & ready)
            )
            self.money[player] += farms * income

    def _advance_construction(self, just_placed: tuple[int, int] | None = None) -> None:
        """Decrement construction timers on every owned cell.

        Args:
            just_placed: Cell created by this very move; it keeps its full timer
                so a ``build_*`` of ``N`` means the building is ready after ``N``
                subsequent half-moves.
        """
        active = (self.build > 0) & (self.owner != EMPTY)
        if just_placed is not None:
            active[just_placed[0], just_placed[1]] = False
        if not active.any():
            return
        self.build[active] -= 1
        if (self.type[active] == CRYSTAL).any():
            self._zone_dirty = True

    def _spawn_farms(self) -> None:
        """Give each side up to ``spawn_attempts`` free farms, P0 first."""
        n: int = self.config.grid
        radius: int = self.config.spawn_radius
        for player in (0, 1):
            for _ in range(self.config.spawn_attempts):
                farms = np.argwhere((self.owner == player + 1) & (self.type == FARM))
                if farms.size == 0:
                    break
                base = farms[int(self.rng.integers(len(farms)))]
                dr = int(self.rng.integers(-radius, radius + 1))
                dc = int(self.rng.integers(-radius, radius + 1))
                r, c = int(base[0]) + dr, int(base[1]) + dc
                if 0 <= r < n and 0 <= c < n and int(self.owner[r, c]) == EMPTY:
                    # Free farms arrive ready: they are a growth bonus, not a build.
                    self._put(r, c, player + 1, FARM)

    # -- combat --------------------------------------------------------
    def _combat_phase(self) -> None:
        """Run every ready unit and turret once, in ascending cell-index order.

        Soldiers and raiders act in index order; turrets fire afterwards, so a
        raider that walks into range during its move can be shot in the same
        turn. This keeps turrets a real counter to raiders without letting them
        pre-empt infantry.
        """
        self._unit_phase()
        self._turret_phase()

    def _unit_phase(self) -> None:
        """Move and attack with every ready soldier/raider."""
        n: int = self.config.grid
        positions = np.argwhere(
            ((self.type == SOLDIER) | (self.type == RAIDER)) & (self.build <= 0)
        )
        if positions.size == 0:
            return

        for pos in positions:
            r, c = int(pos[0]), int(pos[1])
            kind = int(self.type[r, c])
            if kind not in UNITS:
                continue
            owner = int(self.owner[r, c])
            if owner == EMPTY:
                continue

            damage = self.config.unit_damage[kind]
            reach = self.config.unit_range[kind]
            target = self._pick_target(r, c, owner, kind, reach)
            if target is not None:
                self.hp[target[0], target[1]] -= damage
                continue

            moved = False
            for nr, nc in self._candidate_steps(r, c, owner, kind):
                if not (0 <= nr < n and 0 <= nc < n):
                    continue
                if int(self.owner[nr, nc]) != EMPTY:
                    continue
                self.owner[nr, nc] = owner
                self.type[nr, nc] = kind
                self.hp[nr, nc] = self.hp[r, c]
                self.build[nr, nc] = 0
                self.owner[r, c] = EMPTY
                self.type[r, c] = NONE
                self.hp[r, c] = 0
                self.build[r, c] = 0
                moved = True
                break
            if moved:
                continue

    def _turret_phase(self) -> None:
        """Fire every ready turret at the closest enemy unit in range."""
        positions = np.argwhere((self.type == TURRET) & (self.build <= 0))
        if positions.size == 0:
            return
        damage = self.config.turret_damage
        reach = self.config.turret_range
        for pos in positions:
            r, c = int(pos[0]), int(pos[1])
            owner = int(self.owner[r, c])
            if owner == EMPTY:
                continue
            target = self._closest_enemy(r, c, owner, reach, units_only=True)
            if target is not None:
                self.hp[target[0], target[1]] -= damage

    def _pick_target(
        self, r: int, c: int, owner: int, kind: int, reach: int
    ) -> tuple[int, int] | None:
        """Return the enemy cell a unit should attack, or ``None``.

        Soldiers engage any enemy within range, preferring adjacent units so they
        keep behaving as line infantry. Raiders only ever strike *structures*,
        which is what makes them siege units.

        Args:
            r: Attacker row.
            c: Attacker column.
            owner: Attacker owner id.
            kind: Attacker type.
            reach: Attack range in Manhattan distance.
        """
        if kind == RAIDER:
            return self._closest_enemy(r, c, owner, reach, structures_only=True)
        return self._closest_enemy(r, c, owner, reach)

    def _closest_enemy(
        self,
        r: int,
        c: int,
        owner: int,
        reach: int,
        *,
        units_only: bool = False,
        structures_only: bool = False,
    ) -> tuple[int, int] | None:
        """Return the closest enemy cell in range, ties broken by lowest index.

        Args:
            r: Origin row.
            c: Origin column.
            owner: Owner performing the attack.
            reach: Maximum Manhattan distance.
            units_only: Restrict targets to mobile units.
            structures_only: Restrict targets to buildings (and the base).
        """
        n: int = self.config.grid
        r_lo, r_hi = max(0, r - reach), min(n, r + reach + 1)
        best: tuple[int, int] | None = None
        best_dist = 1 << 30
        for rr in range(r_lo, r_hi):
            for cc in range(max(0, c - (reach - abs(rr - r))), min(n, c + (reach - abs(rr - r)) + 1)):
                other = int(self.owner[rr, cc])
                if other == EMPTY or other == owner:
                    continue
                kind = int(self.type[rr, cc])
                if units_only and kind not in UNITS:
                    continue
                if structures_only and kind not in STRUCTURES:
                    continue
                dist = abs(rr - r) + abs(cc - c)
                if dist < best_dist:
                    best_dist = dist
                    best = (rr, cc)
        return best

    def _candidate_steps(
        self, r: int, c: int, owner: int, kind: int
    ) -> list[tuple[int, int]]:
        """Return the cells this unit may step into, best first.

        The dominant axis is tried first, then the perpendicular one. Without
        that fallback a unit boxed in by its own buildings would freeze forever
        and no siege could ever reach the enemy base.

        Args:
            r: Unit row.
            c: Unit column.
            owner: Unit owner id.
            kind: Unit type.

        Returns:
            Candidate cells ordered nearest-to-target first, with perpendicular
            fallbacks last.
        """
        target = self._nearest_target(r, c, owner, kind)
        if target is None:
            return []
        er, ec = target
        dr, dc = er - r, ec - c

        # Primary step along the dominant axis, secondary along the other one,
        # then both perpendicular directions as a last resort. The fallbacks are
        # what let a unit slide past its own buildings instead of freezing.
        vertical = (r + (1 if dr > 0 else -1), c) if dr else None
        horizontal = (r, c + (1 if dc > 0 else -1)) if dc else None
        up = (r - 1, c)
        down = (r + 1, c)
        left = (r, c - 1)
        right = (r, c + 1)

        if abs(dr) >= abs(dc):
            ordered = [vertical, horizontal, up, down, left, right]
        else:
            ordered = [horizontal, vertical, left, right, up, down]

        seen: set[tuple[int, int]] = set()
        out: list[tuple[int, int]] = []
        for cell in ordered:
            if cell is None or cell in seen:
                continue
            seen.add(cell)
            out.append(cell)
        return out

    def _nearest_target(self, r: int, c: int, owner: int, kind: int) -> tuple[int, int] | None:
        """Return the nearest cell this unit is trying to reach.

        Raiders path towards buildings, soldiers towards any enemy.

        Args:
            r: Unit row.
            c: Unit column.
            owner: Unit owner id.
            kind: Unit type.
        """
        structures_only = kind == RAIDER
        enemies = np.argwhere(self.owner != EMPTY)
        if enemies.size == 0:
            return None
        rows = enemies[:, 0]
        cols = enemies[:, 1]
        keep = self.owner[rows, cols] != owner
        if structures_only:
            kinds = self.type[rows, cols]
            keep &= np.isin(kinds, STRUCTURES)
        if not keep.any():
            return None
        rows = rows[keep]
        cols = cols[keep]
        dist = np.abs(rows - r) + np.abs(cols - c)
        best = int(np.argmin(dist))
        return (int(rows[best]), int(cols[best]))

    def _check_done(self) -> None:
        """Update :attr:`done` / :attr:`winner` after a move.

        Destroying a base is the *only* way to win. Running out of turns or
        losing every other building is a draw, so the match is always a siege.
        """
        base0 = self.base_alive(0)
        base1 = self.base_alive(1)
        if not base0 and not base1:
            self.done, self.winner = True, -1
            return
        if not base0:
            self.done, self.winner = True, 1
            return
        if not base1:
            self.done, self.winner = True, 0
            return
        if self.turn >= self.config.max_turns:
            self.done, self.winner = True, -1

    # ------------------------------------------------------------------
    # Snapshot for the UI and replays
    # ------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        """Return a detached, JSON-serialisable snapshot of the state.

        Returns:
            ``{'owner': [[int]], 'type': [[int]], 'hp': [[int]],
            'build': [[int]], 'money': [int, int], 'turn': int, 'cur': int,
            'bases': [[r, c], [r, c]]}``
        """
        return {
            "owner": self.owner.tolist(),
            "type": self.type.tolist(),
            "hp": self.hp.tolist(),
            "build": self.build.tolist(),
            "money": [int(self.money[0]), int(self.money[1])],
            "turn": int(self.turn),
            "cur": int(self.cur),
            "bases": [
                [int(self.bases[0][0]), int(self.bases[0][1])],
                [int(self.bases[1][0]), int(self.bases[1][1])],
            ],
        }

    def __repr__(self) -> str:
        """Return a compact debug representation."""
        tiles0, tiles1 = self.tiles_pair()
        return (
            f"PixelWars(turn={self.turn}, cur=P{self.cur}, money={self.money}, "
            f"tiles=({tiles0},{tiles1}), base=({self.base_hp(0)},{self.base_hp(1)}), "
            f"done={self.done}, winner={self.winner})"
        )

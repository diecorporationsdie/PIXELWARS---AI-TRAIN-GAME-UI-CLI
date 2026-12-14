"""Battle scheduling for the spectator UI.

The arena owns every :class:`~pixelwars.ui.battle.Battle`, decides which battles
run in parallel and advances them by a fixed number of half-moves per UI frame.
It contains no rendering code and never blocks: everything the training thread
wants to add arrives through :attr:`Arena.inbox`.
"""

from __future__ import annotations

import queue
from typing import Any, Callable

import numpy as np

from ..agents import Policy
from ..config import GameConfig
from ..env import PixelWars
from .battle import Battle

#: How many finished battles are kept before the oldest ones are dropped.
MAX_FINISHED_BATTLES: int = 32
#: Bounds for :meth:`Arena.set_speed`.
MIN_SPEED: int = 1
MAX_SPEED: int = 8
#: Bounds for :meth:`Arena.set_fps`.
MIN_FPS: int = 1
MAX_FPS: int = 240
#: Default render frame rate.
DEFAULT_FPS: int = 60
#: Default seed used when a battle is enqueued without one.
DEFAULT_SEED: int = 0

#: A factory produces ``(p0, p1, seed, meta)``; ``seed``/``meta`` are optional.
BattleFactory = Callable[[], "tuple[Policy, Policy, Any] | tuple[Policy, Policy, Any, Any]"]


class Arena:
    """Holds, schedules and advances battles for the spectator UI.

    All methods except :meth:`post_from_thread` must be called from the UI thread.

    Attributes:
        max_concurrent: Upper bound on simultaneously running battles.
        steps_per_tick: Global playback speed in half-moves per frame.
        auto_enqueue: Whether :meth:`tick` should start new battles automatically.
        battles: ``id -> Battle`` including finished ones.
        order: Battle ids in tab order (insertion order).
        selected_id: Currently displayed battle id, or ``None``.
        inbox: Thread-safe queue fed by the training thread.
        game_config: Rules used when the arena creates environments itself.
    """

    def __init__(
        self,
        max_concurrent: int = 8,
        steps_per_tick: int = 2,
        auto_enqueue: bool = True,
        factory: BattleFactory | None = None,
        game_config: GameConfig | None = None,
    ) -> None:
        """Create an empty arena.

        Args:
            max_concurrent: How many battles may run at the same time.
            steps_per_tick: Initial playback speed, clamped to ``[1, 8]``.
            auto_enqueue: Start new battles automatically once a slot frees up.
            factory: Optional callable producing new battles on demand.
            game_config: Rules for environments the arena creates; defaults to
                :class:`GameConfig`.
        """
        self.max_concurrent: int = int(max_concurrent)
        self.steps_per_tick: int = int(np.clip(steps_per_tick, MIN_SPEED, MAX_SPEED))
        self.fps: int = int(np.clip(DEFAULT_FPS, MIN_FPS, MAX_FPS))
        self.auto_enqueue: bool = bool(auto_enqueue)
        self.battles: dict[int, Battle] = {}
        self.order: list[int] = []
        self.selected_id: int | None = None
        self.inbox: queue.Queue = queue.Queue()
        self.game_config: GameConfig = game_config or GameConfig()
        self._next_id: int = 1
        self._factory: BattleFactory | None = factory

    # ------------------------------------------------------------------
    # Creating battles
    # ------------------------------------------------------------------
    def enqueue(
        self,
        p0: Policy,
        p1: Policy,
        seed: int | None = None,
        meta: dict[str, Any] | None = None,
    ) -> int:
        """Create a battle, register it and select it when nothing is selected.

        Args:
            p0: Policy controlling player 0.
            p1: Policy controlling player 1.
            seed: Environment seed; ``None`` draws a fresh random seed.
            meta: Free-form metadata for the UI and replays.

        Returns:
            The id of the new battle.
        """
        battle_seed = int(seed) if seed is not None else int(np.random.default_rng().integers(1 << 30))
        env = PixelWars(seed=battle_seed, config=self.game_config)
        battle = Battle(self._next_id, env, {0: p0, 1: p1}, dict(meta or {}), seed=battle_seed)
        self.battles[battle.id] = battle
        self.order.append(battle.id)
        self._next_id += 1
        if self.selected_id is None:
            self.selected_id = battle.id
        return battle.id

    def post_from_thread(
        self,
        p0: Policy,
        p1: Policy,
        seed: int | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        """Queue a battle for creation from a non-UI thread.

        This is the only thread-safe method. Calls made before the UI starts are
        simply buffered in :attr:`inbox` and processed on the first tick.

        Args:
            p0: Policy controlling player 0.
            p1: Policy controlling player 1.
            seed: Environment seed, or ``None``.
            meta: Free-form metadata for the UI and replays.
        """
        self.inbox.put((p0, p1, seed, dict(meta or {})))

    def drain_inbox(self) -> None:
        """Move every message from :attr:`inbox` into a real battle."""
        while True:
            try:
                p0, p1, seed, meta = self.inbox.get_nowait()
            except queue.Empty:
                return
            self.enqueue(p0, p1, seed, meta)

    def set_factory(self, factory: BattleFactory | None) -> None:
        """Install (or clear) the callable used to spawn automatic battles.

        Args:
            factory: Callable returning ``(p0, p1, seed, meta)``; ``None`` clears it.
        """
        self._factory = factory

    def start_new(self) -> int | None:
        """Spawn one battle from the factory if a slot is free.

        Returns:
            The new battle id, or ``None`` when no battle was created.
        """
        if self._factory is None:
            return None
        if len(self.running()) >= self.max_concurrent:
            return None
        produced = self._factory()
        if produced is None:
            return None
        parts = tuple(produced)
        if len(parts) == 2:
            p0, p1 = parts
            return self.enqueue(p0, p1)
        if len(parts) == 3:
            p0, p1, seed = parts
            return self.enqueue(p0, p1, seed)
        if len(parts) == 4:
            p0, p1, seed, meta = parts
            return self.enqueue(p0, p1, seed, meta)
        raise ValueError("factory must return (p0, p1), (p0, p1, seed) or (p0, p1, seed, meta)")

    # ------------------------------------------------------------------
    # Advancing
    # ------------------------------------------------------------------
    def tick(self) -> None:
        """Advance the simulation by one UI frame.

        Steps, in order: drain the inbox, top up the running battles from the
        factory, then advance every running battle by :attr:`steps_per_tick`
        half-moves without going past the end of a battle.
        """
        self.drain_inbox()
        if self.auto_enqueue:
            while len(self.running()) < self.max_concurrent:
                if self.start_new() is None:
                    break
        for battle in self.running():
            for _ in range(self.steps_per_tick):
                if battle.done:
                    break
                battle.step()
        self._trim_finished()

    def _trim_finished(self) -> None:
        """Drop the oldest finished battles once the cap is exceeded."""
        finished = self.finished()
        excess = len(finished) - MAX_FINISHED_BATTLES
        if excess <= 0:
            return
        for battle in sorted(finished, key=lambda b: b.id)[:excess]:
            self.close_tab(battle.id)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def running(self) -> list[Battle]:
        """Return the battles that have not finished yet, in tab order."""
        return [self.battles[i] for i in self.order if i in self.battles and not self.battles[i].done]

    def finished(self) -> list[Battle]:
        """Return the finished battles, in tab order."""
        return [self.battles[i] for i in self.order if i in self.battles and self.battles[i].done]

    def selected(self) -> Battle | None:
        """Return the currently selected battle, or ``None``."""
        if self.selected_id is None:
            return None
        return self.battles.get(self.selected_id)

    def select(self, battle_id: int) -> None:
        """Select a battle by id, ignoring unknown ids.

        Args:
            battle_id: Id of the battle to display.
        """
        if battle_id in self.battles:
            self.selected_id = int(battle_id)

    def next_tab(self, direction: int = 1) -> None:
        """Select the next (or previous) tab, wrapping around.

        Args:
            direction: ``+1`` for the next tab, ``-1`` for the previous one.
        """
        if not self.order:
            self.selected_id = None
            return
        if self.selected_id not in self.order:
            self.selected_id = self.order[0]
            return
        index = self.order.index(self.selected_id)
        self.selected_id = self.order[(index + direction) % len(self.order)]

    def first_tab(self) -> None:
        """Select the first tab, if any."""
        if self.order:
            self.selected_id = self.order[0]

    def last_tab(self) -> None:
        """Select the last tab, if any."""
        if self.order:
            self.selected_id = self.order[-1]

    def select_index(self, index: int) -> None:
        """Select the tab at ``index`` in :attr:`order`, if it exists.

        Args:
            index: Zero-based tab index, as produced by the ``1..9`` keys.
        """
        if 0 <= index < len(self.order):
            self.selected_id = self.order[index]

    def close_tab(self, battle_id: int) -> None:
        """Remove a battle from the arena and from the tab order.

        Args:
            battle_id: Id of the battle to remove; unknown ids are ignored.
        """
        if battle_id not in self.battles:
            return
        del self.battles[battle_id]
        if battle_id in self.order:
            position = self.order.index(battle_id)
            self.order.remove(battle_id)
            if self.selected_id == battle_id:
                if self.order:
                    self.selected_id = self.order[min(position, len(self.order) - 1)]
                else:
                    self.selected_id = None

    def set_speed(self, steps_per_tick: int) -> None:
        """Set the playback speed, clamped to ``[1, 8]``.

        Args:
            steps_per_tick: Requested half-moves per frame.
        """
        self.steps_per_tick = int(np.clip(int(steps_per_tick), MIN_SPEED, MAX_SPEED))

    def set_fps(self, fps: int) -> None:
        """Set the render frame rate, clamped to ``[1, 240]``.

        Args:
            fps: Requested frames per second for the viewer's clock.
        """
        self.fps = int(np.clip(int(fps), MIN_FPS, MAX_FPS))

    def nudge_fps(self, delta: int) -> None:
        """Add ``delta`` to the frame rate, keeping it inside the allowed range.

        Args:
            delta: Signed change in frames per second.
        """
        self.set_fps(self.fps + int(delta))

    def effective_steps_per_second(self) -> float:
        """Return the simulated half-moves per second at the current settings."""
        return float(self.fps * self.steps_per_tick)

    def stats(self) -> dict[str, Any]:
        """Return counters for the status bar.

        Returns:
            ``{'running': int, 'finished': int, 'total': int, 'speed': int,
            'fps': int, 'steps_per_sec': float}``
        """
        running = len(self.running())
        return {
            "running": running,
            "finished": len(self.finished()),
            "total": len(self.order),
            "speed": self.steps_per_tick,
            "fps": self.fps,
            "steps_per_sec": self.effective_steps_per_second(),
        }

    def restart(self, battle_id: int) -> int | None:
        """Create a fresh battle with the same policies and metadata.

        Args:
            battle_id: Id of the battle to restart.

        Returns:
            The id of the new battle, or ``None`` when ``battle_id`` is unknown.
        """
        battle = self.battles.get(battle_id)
        if battle is None:
            return None
        seed = int(np.random.default_rng().integers(1 << 30))
        return self.enqueue(battle.policies[0], battle.policies[1], seed, dict(battle.meta))

    def prefill(self, count: int) -> list[int]:
        """Spawn up to ``count`` battles from the factory.

        Args:
            count: Number of battles to try to create.

        Returns:
            The ids of the battles that were created.
        """
        created: list[int] = []
        for _ in range(max(0, int(count))):
            new_id = self.start_new()
            if new_id is None:
                break
            created.append(new_id)
        return created

    def __len__(self) -> int:
        """Return the number of battles in the arena."""
        return len(self.order)

    def __repr__(self) -> str:
        """Return a compact debug representation."""
        stats = self.stats()
        return (
            f"Arena(total={stats['total']}, running={stats['running']}, "
            f"finished={stats['finished']}, speed=x{stats['speed']})"
        )


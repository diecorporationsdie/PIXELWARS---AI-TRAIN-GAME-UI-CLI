"""Training control for the spectator UI.

The UI must never block, so the trainer runs in a worker thread and the UI polls
:meth:`Trainer.poll` once per frame. Two modes are supported:

* :meth:`Trainer.step` вЂ” one generation per call, driven by a UI button/key.
* :meth:`Trainer.start` / :meth:`Trainer.stop` вЂ” continuous background training.

Only the worker thread touches the training state; the UI reads small immutable
snapshots through :meth:`Trainer.snapshot`, which is guarded by a lock.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

from ..checkpoint import TrainState, load_state, save_state
from ..evolve import HighlightMatch, run_one_generation

#: How many generations of best/mean fitness the snapshot keeps for the graph.
HISTORY_LEN: int = 64


@dataclass
class TrainerSnapshot:
    """Immutable view of the trainer for the UI to render.

    Attributes:
        gen: Last completed generation.
        hof_size: Number of hall-of-fame entries.
        best_elo: Highest Elo in the hall of fame.
        best_fitness: Best fitness of the last generation.
        mean_fitness: Mean fitness of the last generation.
        busy: Whether a generation is currently being evaluated.
        continuous: Whether continuous training is enabled.
        last_error: Message of the last failure, if any.
        elapsed: Seconds the last generation took.
        progress: Evaluation progress of the running generation in ``[0, 1]``.
        done_count: Genomes evaluated so far in the running generation.
        total_count: Genomes to evaluate in the running generation.
        eta: Estimated seconds left in the running generation.
        history: Best/mean fitness of the last ``HISTORY_LEN`` generations.
    """

    gen: int = 0
    hof_size: int = 0
    best_elo: int = 1000
    best_fitness: float = 0.0
    mean_fitness: float = 0.0
    busy: bool = False
    continuous: bool = False
    last_error: str = ""
    elapsed: float = 0.0
    progress: float = 0.0
    done_count: int = 0
    total_count: int = 0
    eta: float = 0.0
    history: tuple[tuple[float, float], ...] = ()


class Trainer:
    """Drive :func:`pixelwars.evolve.run_one_generation` from the UI thread.

    The trainer owns the authoritative :class:`~pixelwars.checkpoint.TrainState`.
    Generation work happens in a worker thread; the UI may poll freely.

    Attributes:
        ckpt_dir: Directory that receives checkpoints and history.
        state: Current training state (guarded by ``_lock``).
    """

    def __init__(self, ckpt_dir: str, state: TrainState | None = None, seed: int = 42) -> None:
        """Create a trainer.

        Args:
            ckpt_dir: Checkpoint directory to read from and write to.
            state: Optional starting state; loaded from ``ckpt_dir`` when omitted.
            seed: Master seed used when no checkpoint exists.
        """
        self.ckpt_dir: str = ckpt_dir
        self._lock = threading.RLock()
        self._state: TrainState | None = state or load_state(ckpt_dir)
        if self._state is None:
            from ..checkpoint import init_state
            from ..config import GameConfig, TrainConfig

            self._state = init_state(
                seed,
                TrainConfig(),
                GameConfig(),
                history_path=str(Path(ckpt_dir) / "history.jsonl"),
            )
        self._history: list[tuple[float, float]] = self._seed_history(ckpt_dir)
        self._snapshot = self._snapshot_of(self._state, history=tuple(self._history))
        self._worker: threading.Thread | None = None
        self._stop = threading.Event()
        self._highlights: list[HighlightMatch] = []
        self._pending: list[HighlightMatch] = []
        self._gen_started: float = 0.0
        self._done_count: int = 0

    @staticmethod
    def _seed_history(ckpt_dir: str) -> list[tuple[float, float]]:
        """Load the recent best/mean fitness pairs from ``history.jsonl``.

        Seeding the sparkline from disk means the training panel shows a real
        trend immediately instead of waiting for two fresh generations.

        Args:
            ckpt_dir: Checkpoint directory holding ``history.jsonl``.

        Returns:
            Up to :data:`HISTORY_LEN` ``(best, mean)`` pairs, oldest first.
        """
        from ..checkpoint import read_history

        records = read_history(str(Path(ckpt_dir) / "history.jsonl"))
        pairs = [
            (float(r.get("best_fitness", 0.0)), float(r.get("mean_fitness", 0.0)))
            for r in records
            if "best_fitness" in r and "mean_fitness" in r
        ]
        return pairs[-HISTORY_LEN:]

    @staticmethod
    def _snapshot_of(
        state: TrainState,
        elapsed: float = 0.0,
        continuous: bool = False,
        history: tuple[tuple[float, float], ...] = (),
    ) -> TrainerSnapshot:
        """Build a snapshot from ``state``, carrying over its last fitness values.

        Seeding the snapshot from the checkpoint means the panel shows the real
        numbers as soon as the window opens, instead of zeros until the first
        generation finishes.

        Args:
            state: Training state to read.
            elapsed: Duration of the last generation, in seconds.
            continuous: Whether continuous training is enabled.
            history: Best/mean fitness pairs to attach to the snapshot.

        Returns:
            A filled :class:`TrainerSnapshot`.
        """
        fitness = state.pop_fitness
        return TrainerSnapshot(
            gen=state.gen,
            hof_size=len(state.hof_vectors),
            best_elo=int(state.hof_elo.max()) if state.hof_elo.size else 1000,
            best_fitness=float(fitness[0]) if fitness.size else 0.0,
            mean_fitness=float(fitness.mean()) if fitness.size else 0.0,
            busy=False,
            continuous=continuous,
            elapsed=elapsed,
            total_count=len(state.population),
            history=history,
        )

    # ------------------------------------------------------------------
    # State access
    # ------------------------------------------------------------------
    @property
    def state(self) -> TrainState:
        """Return the current training state."""
        with self._lock:
            assert self._state is not None
            return self._state

    def set_state(self, state: TrainState) -> None:
        """Replace the training state (used after importing weights).

        Args:
            state: New authoritative state.
        """
        with self._lock:
            self._state = state
            self._snapshot = self._snapshot_of(state)

    def snapshot(self) -> TrainerSnapshot:
        """Return the latest immutable snapshot for rendering."""
        with self._lock:
            return self._snapshot

    def drain_highlights(self) -> list[HighlightMatch]:
        """Return and clear the highlight matches produced since the last call."""
        with self._lock:
            out = self._pending
            self._pending = []
            return out

    def stop_requested(self) -> bool:
        """Return ``True`` once :meth:`stop` has been called."""
        return self._stop.is_set()

    def _on_progress(self, done: int, total: int) -> None:
        """Publish evaluation progress for the running generation.

        Called by :func:`pixelwars.evolve.run_one_generation` from the worker
        thread once per genome.

        Args:
            done: Genomes evaluated so far.
            total: Genomes in the population.
        """
        elapsed = time.time() - self._gen_started if self._gen_started else 0.0
        ratio = (done / total) if total else 0.0
        eta = (elapsed / ratio - elapsed) if ratio > 0 else 0.0
        with self._lock:
            self._done_count = done
            self._snapshot = TrainerSnapshot(
                **{
                    **self._snapshot.__dict__,
                    "busy": True,
                    "progress": min(1.0, ratio),
                    "done_count": done,
                    "total_count": total,
                    "eta": max(0.0, eta),
                }
            )

    def _on_partial(self, scores: list[float]) -> None:
        """Publish best/mean fitness of the genomes scored so far.

        Without this the panel's numbers would only move once per generation,
        which looks frozen when a generation takes minutes.

        Args:
            scores: Fitness values computed so far in the running generation.
        """
        if not scores:
            return
        best = float(max(scores))
        mean = float(sum(scores) / len(scores))
        with self._lock:
            self._snapshot = TrainerSnapshot(
                **{
                    **self._snapshot.__dict__,
                    "best_fitness": best,
                    "mean_fitness": mean,
                }
            )

    def _record_history(self) -> None:
        """Append the latest best/mean fitness to the rolling history buffer."""
        with self._lock:
            state = self._state
            assert state is not None
            fitness = state.pop_fitness
            if fitness.size:
                self._history.append((float(fitness[0]), float(fitness.mean())))
                del self._history[:-HISTORY_LEN]

    # ------------------------------------------------------------------
    # One generation
    # ------------------------------------------------------------------
    def step(self) -> bool:
        """Start exactly one generation in the worker thread.

        Returns:
            ``True`` when a generation was started, ``False`` when the trainer is
            already busy.
        """
        with self._lock:
            if self._snapshot.busy:
                return False
            self._snapshot = TrainerSnapshot(
                **{
                    **self._snapshot.__dict__,
                    "busy": True,
                    "progress": 0.0,
                    "done_count": 0,
                    "eta": 0.0,
                }
            )
        self._stop.clear()
        self._worker = threading.Thread(target=self._run_one, name="pixelwars-step", daemon=True)
        self._worker.start()
        return True

    def _run_one(self) -> None:
        """Run a single generation and publish the results."""
        started = time.time()
        self._gen_started = started
        try:
            with self._lock:
                state = self._state
            assert state is not None
            captured: list[HighlightMatch] = []

            def on_gen_end(train_state: TrainState, gen: int, highlights: list[HighlightMatch]) -> None:
                captured.extend(highlights)

            run_one_generation(
                state,
                on_gen_end=on_gen_end,
                progress=self._on_progress,
                ckpt_dir=self.ckpt_dir,
                on_partial=self._on_partial,
            )
            self._record_history()
            with self._lock:
                self._pending.extend(captured)
                self._snapshot = self._snapshot_of(
                    state,
                    elapsed=time.time() - started,
                    continuous=self._snapshot.continuous,
                    history=tuple(self._history),
                )
        except BaseException as error:  # pragma: no cover - surfaced in the UI
            with self._lock:
                self._snapshot = TrainerSnapshot(
                    **{**self._snapshot.__dict__, "busy": False, "last_error": str(error)}
                )

    # ------------------------------------------------------------------
    # Continuous training
    # ------------------------------------------------------------------
    def start(self, generations: int = 0) -> None:
        """Start continuous training in the background.

        Args:
            generations: Generations to run before stopping; ``0`` means "until
                :meth:`stop` is called".
        """
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop.clear()
        with self._lock:
            self._snapshot = TrainerSnapshot(
                **{
                    **self._snapshot.__dict__,
                    "continuous": True,
                    "busy": True,
                    "progress": 0.0,
                    "done_count": 0,
                }
            )
        self._worker = threading.Thread(
            target=self._run_loop, args=(generations,), name="pixelwars-train", daemon=True
        )
        self._worker.start()

    def _run_loop(self, generations: int) -> None:
        """Run generations until stopped or the requested count is reached."""
        done = 0
        while not self._stop.is_set():
            if generations and done >= generations:
                break
            started = time.time()
            self._gen_started = started
            try:
                with self._lock:
                    state = self._state
                assert state is not None
                captured: list[HighlightMatch] = []

                def on_gen_end(train_state: TrainState, gen: int, highlights: list[HighlightMatch]) -> None:
                    captured.extend(highlights)

                run_one_generation(
                    state,
                    on_gen_end=on_gen_end,
                    progress=self._on_progress,
                    ckpt_dir=self.ckpt_dir,
                    on_partial=self._on_partial,
                )
                done += 1
                self._record_history()
                with self._lock:
                    self._pending.extend(captured)
                    self._snapshot = self._snapshot_of(
                        state,
                        elapsed=time.time() - started,
                        continuous=True,
                        history=tuple(self._history),
                    )
            except BaseException as error:  # pragma: no cover - surfaced in the UI
                with self._lock:
                    self._snapshot = TrainerSnapshot(
                        **{**self._snapshot.__dict__, "continuous": False, "last_error": str(error)}
                    )
                return
        with self._lock:
            self._snapshot = TrainerSnapshot(**{**self._snapshot.__dict__, "continuous": False})

    def stop(self) -> None:
        """Ask the worker to stop after the current generation."""
        self._stop.set()
        with self._lock:
            self._snapshot = TrainerSnapshot(**{**self._snapshot.__dict__, "continuous": False})

    def join(self, timeout: float = 2.0) -> None:
        """Wait for the worker thread to finish.

        Args:
            timeout: Maximum seconds to wait.
        """
        worker = self._worker
        if worker is not None:
            worker.join(timeout=timeout)

    def is_busy(self) -> bool:
        """Return ``True`` while a worker thread is alive."""
        return self._worker is not None and self._worker.is_alive()

    # ------------------------------------------------------------------
    # Persistence helpers used by the UI buttons
    # ------------------------------------------------------------------
    def save_checkpoint(self) -> str:
        """Write the current state into :attr:`ckpt_dir`.

        Returns:
            The path of the written ``state.npz``.
        """
        with self._lock:
            state = self._state
        assert state is not None
        save_state(self.ckpt_dir, state)
        return str(Path(self.ckpt_dir) / "state.npz")



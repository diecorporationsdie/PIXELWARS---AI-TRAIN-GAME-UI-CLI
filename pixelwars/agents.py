"""Policy network used by every player.

The policy is a plain numpy MLP with ``tanh`` activations. It is intentionally
small so that thousands of matches per second remain feasible on a CPU.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import TrainConfig

#: Default network geometry (input dim is derived from the environment).
HIDDEN_SIZES: tuple[int, ...] = (128, 64)


class Policy:
    """A numpy MLP mapping observations to action logits.

    The weights are stored as a flat list of arrays, which makes mutation,
    crossover and serialisation cheap and deterministic.

    Attributes:
        weights: ``[W1, b1, W2, b2, ..., Wn, bn]`` arrays.
        obs_dim: Flattened observation size expected by :meth:`act`.
        n_actions: Number of output logits.
        hidden_sizes: Hidden layer widths.
    """

    def __init__(
        self,
        weights: list[np.ndarray],
        obs_dim: int,
        n_actions: int,
        hidden_sizes: tuple[int, ...] = HIDDEN_SIZES,
    ) -> None:
        """Wrap an existing weight list.

        Args:
            weights: Alternating weight matrices and bias vectors.
            obs_dim: Flattened observation dimension.
            n_actions: Number of discrete actions.
            hidden_sizes: Hidden layer widths, used for validation only.
        """
        self.weights: list[np.ndarray] = weights
        self.obs_dim: int = int(obs_dim)
        self.n_actions: int = int(n_actions)
        self.hidden_sizes: tuple[int, ...] = tuple(hidden_sizes)
        self._validate()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_random(
        cls,
        rng: np.random.Generator,
        obs_dim: int,
        n_actions: int,
        hidden_sizes: tuple[int, ...] = HIDDEN_SIZES,
        scale: float = 0.05,
    ) -> "Policy":
        """Create a randomly initialised policy.

        Args:
            rng: Generator used for the initial weights.
            obs_dim: Flattened observation dimension.
            n_actions: Number of discrete actions.
            hidden_sizes: Hidden layer widths.
            scale: Standard deviation of the Gaussian initialiser.

        Returns:
            A new :class:`Policy` with small random weights.
        """
        sizes = (obs_dim, *hidden_sizes, n_actions)
        weights: list[np.ndarray] = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            weights.append((rng.standard_normal((fan_in, fan_out)) * scale).astype(np.float32))
            weights.append(np.zeros(fan_out, dtype=np.float32))
        return cls(weights, obs_dim, n_actions, hidden_sizes)

    @classmethod
    def from_config(
        cls, rng: np.random.Generator, config: TrainConfig, obs_dim: int, n_actions: int
    ) -> "Policy":
        """Create a random policy using the geometry from ``config``."""
        return cls.from_random(rng, obs_dim, n_actions, tuple(config.hidden_sizes))

    @classmethod
    def from_vector(
        cls,
        vector: np.ndarray,
        obs_dim: int,
        n_actions: int,
        hidden_sizes: tuple[int, ...] = HIDDEN_SIZES,
    ) -> "Policy":
        """Rebuild a policy from a flat parameter vector.

        Args:
            vector: Concatenation of every weight matrix and bias vector.
            obs_dim: Flattened observation dimension.
            n_actions: Number of discrete actions.
            hidden_sizes: Hidden layer widths.

        Returns:
            The decoded policy.
        """
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        sizes = (obs_dim, *hidden_sizes, n_actions)
        weights: list[np.ndarray] = []
        offset: int = 0
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            count = fan_in * fan_out
            weights.append(vector[offset : offset + count].reshape(fan_in, fan_out).copy())
            offset += count
            weights.append(vector[offset : offset + fan_out].copy())
            offset += fan_out
        if offset != vector.size:
            raise ValueError(f"vector has {vector.size} values, expected {offset}")
        return cls(weights, obs_dim, n_actions, hidden_sizes)

    def _validate(self) -> None:
        """Assert that the weight list is consistent with the declared shapes."""
        sizes = (self.obs_dim, *self.hidden_sizes, self.n_actions)
        if len(self.weights) != 2 * (len(sizes) - 1):
            raise ValueError("weights must alternate matrices and biases for every layer")
        for layer, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            matrix = self.weights[2 * layer]
            bias = self.weights[2 * layer + 1]
            if matrix.shape != (fan_in, fan_out):
                raise ValueError(f"layer {layer} matrix shape {matrix.shape} != {(fan_in, fan_out)}")
            if bias.shape != (fan_out,):
                raise ValueError(f"layer {layer} bias shape {bias.shape} != {(fan_out,)}")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def logits(self, obs: np.ndarray) -> np.ndarray:
        """Return the raw action logits for a single observation.

        Args:
            obs: Flattened observation, or an array with that many elements.

        Returns:
            ``float32`` vector of length :attr:`n_actions`.
        """
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        if x.size != self.obs_dim:
            raise ValueError(f"observation has {x.size} values, expected {self.obs_dim}")
        for layer in range(0, len(self.weights) - 2, 2):
            x = np.tanh(x @ self.weights[layer] + self.weights[layer + 1])
        return x @ self.weights[-2] + self.weights[-1]

    def act(self, obs: np.ndarray, mask: np.ndarray | None = None, rng: np.random.Generator | None = None) -> int:
        """Pick an action by argmax over the masked logits.

        Illegal actions are pushed to ``-inf``. Exact ties are broken uniformly
        at random when ``rng`` is supplied, otherwise the lowest index wins.

        Args:
            obs: Flattened observation.
            mask: Optional boolean legality mask; ``None`` means "all legal".
            rng: Optional generator used only for tie-breaking.

        Returns:
            The selected action index.
        """
        scores = self.logits(obs)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.size != scores.size:
                raise ValueError(f"mask has {mask.size} entries, expected {scores.size}")
            if not mask.any():
                return int(self.n_actions - 1)
            scores = np.where(mask, scores, -np.inf)
        best = float(np.max(scores))
        candidates = np.flatnonzero(scores == best)
        if candidates.size == 1:
            return int(candidates[0])
        if rng is None:
            return int(candidates[0])
        return int(candidates[int(rng.integers(candidates.size))])

    # ------------------------------------------------------------------
    # Genetic operators
    # ------------------------------------------------------------------
    def mutate(self, sigma: float, rng: np.random.Generator | None = None) -> "Policy":
        """Return a mutated copy with Gaussian noise added to every parameter.

        Args:
            sigma: Standard deviation of the noise.
            rng: Generator to draw from; a fresh default generator is used when
                omitted (callers that need determinism must pass one).

        Returns:
            A new :class:`Policy`.
        """
        generator = rng if rng is not None else np.random.default_rng()
        weights = [
            (w + generator.standard_normal(w.shape) * sigma).astype(np.float32) for w in self.weights
        ]
        return Policy(weights, self.obs_dim, self.n_actions, self.hidden_sizes)

    def crossover(self, other: "Policy", rng: np.random.Generator) -> "Policy":
        """Return a child taking each parameter from a uniformly random parent.

        Args:
            other: The second parent; must share this policy's geometry.
            rng: Generator used for the per-parameter coin flips.

        Returns:
            A new :class:`Policy`.
        """
        if (other.obs_dim, other.n_actions, other.hidden_sizes) != (
            self.obs_dim,
            self.n_actions,
            self.hidden_sizes,
        ):
            raise ValueError("cannot crossover policies with different geometries")
        child: list[np.ndarray] = []
        for mine, theirs in zip(self.weights, other.weights):
            pick = rng.random(mine.shape) < 0.5
            child.append(np.where(pick, mine, theirs).astype(np.float32))
        return Policy(child, self.obs_dim, self.n_actions, self.hidden_sizes)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------
    def to_vector(self) -> np.ndarray:
        """Return the parameters as a single flat ``float32`` vector."""
        return np.concatenate([w.reshape(-1) for w in self.weights]).astype(np.float32, copy=False)

    def distance(self, other: "Policy") -> float:
        """Return the L2 distance between the parameter vectors."""
        return float(np.linalg.norm(self.to_vector() - other.to_vector()))

    def copy(self) -> "Policy":
        """Return a deep copy of this policy."""
        return Policy([w.copy() for w in self.weights], self.obs_dim, self.n_actions, self.hidden_sizes)

    def __repr__(self) -> str:
        """Return a compact debug representation."""
        return f"Policy(params={self.to_vector().size}, hidden={self.hidden_sizes})"


def policy_from_state(
    state: Any, index: int, obs_dim: int, n_actions: int, hidden_sizes: tuple[int, ...]
) -> Policy:
    """Build a policy from ``state.population[index]``.

    Args:
        state: Training state holding the population vectors.
        index: Index of the genome inside the population.
        obs_dim: Flattened observation dimension.
        n_actions: Number of discrete actions.
        hidden_sizes: Hidden layer widths.

    Returns:
        The decoded :class:`Policy`.
    """
    return Policy.from_vector(state.population[index], obs_dim, n_actions, hidden_sizes)

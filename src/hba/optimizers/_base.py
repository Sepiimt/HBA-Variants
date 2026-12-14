# --- Impoerts ---
from abc import ABC, abstractmethod
from typing import Callable, Tuple
import numpy as np

# --- Base Optimizer Class ---
class BaseOptimizer(ABC):
    """Common interface for all continuous, minimizing population optimizers.

    :param objective: Callable taking a 1D np.ndarray of shape (dim,), returning a float.
    :param lb: Scalar or array of shape (dim,).
    :param ub: Scalar or array of shape (dim,).
    """

    def __init__(
            self,
            objective: Callable[[np.ndarray], float], 
            dim: int,
            lb, ub, #> Lower and upper bounds
            *,
            pop_size: int = 30, 
            max_iter: int = 100,
            seed: int | None = None):
        # --- Setting Parameters ---
        self.objective = objective
        self.dim = int(dim)
        self.lb = np.broadcast_to(np.asarray(lb, dtype=float), (self.dim,)).copy()
        self.ub = np.broadcast_to(np.asarray(ub, dtype=float), (self.dim,)).copy()
        if np.any(self.lb >= self.ub):
            raise ValueError("Every lower bound must be strictly below its upper bound.")
        self.pop_size = int(pop_size)
        self.max_iter = int(max_iter)
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.n_evals = 0
        self.best_position: np.ndarray | None = None
        self.best_fitness: float = np.inf
        self.convergence_curve: np.ndarray = np.zeros(self.max_iter)

    # -- helpers shared by all variants ---------------------------------
    def _evaluate(self, x: np.ndarray) -> float:
        self.n_evals += 1
        return float(self.objective(x))

    def _evaluate_population(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._evaluate(x) for x in X])

    def _clip(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X, self.lb, self.ub)

    def _init_population(self) -> np.ndarray:
        return self.lb + self.rng.random((self.pop_size, self.dim)) * (self.ub - self.lb)

    def _update_best(self, X: np.ndarray, fit: np.ndarray) -> None:
        i = int(np.argmin(fit))
        if fit[i] < self.best_fitness:
            self.best_fitness = float(fit[i])
            self.best_position = X[i].copy()

    @abstractmethod
    def optimize(self) -> Tuple[np.ndarray, float, np.ndarray]:
        """Returns (best_position, best_fitness, convergence_curve)."""
# --- Imports ---
from typing import Tuple, Callable
from typeguard import typechecked
import numpy as np
from ._base import BaseOptimizer

# --- Classes ---
class HBA(BaseOptimizer):
    # --- Documentation ---
    """
    # Original HBA
    **Original Honey Badger Algorithm (Hashim et al., 2022)**

    :param beta: ability of the badger to get food (paper default 6)
    :param C: constant in the density factor alpha = `C * exp(-t / t_max)` (paper default 2)
    """

    @typechecked
    def __init__(
        self,
        /,
        objective: Callable[[np.ndarray], float], 
        dim: int, 
        lb, ub,
        *,
        pop_size: int = 30, 
        max_iter: int = 100,
        seed: int | None = None, 
        beta: float = 6.0, 
        C: float = 2.0
        ):
        # --- Super Class Init ---
        super().__init__(
            objective, dim, lb, ub, 
            pop_size = pop_size, 
            max_iter = max_iter, 
            seed = seed
            )
        # --- Setting Parameters ---
        self.beta = beta
        self.C = C
        self._eps = np.finfo(float).eps

    def _intensity(self, X: np.ndarray, prey: np.ndarray) -> np.ndarray:
        # --- Documentation ---
        """I_i = r2 * S_i / (4*pi*d_i^2), one scalar per individual.
        S_i uses the next individual (circular), d_i the distance to the prey."""
        # --- Value Computation ---
        nxt = np.roll(X, -1, axis=0)
        S = np.sum((X - nxt) ** 2, axis=1)
        d = np.sum((X - prey) ** 2, axis=1) + self._eps
        # --- Return ---
        return self.rng.random(self.pop_size) * S / (4.0 * np.pi * d)

    def optimize(self) -> Tuple[np.ndarray, float, np.ndarray]:
        N, D = self.pop_size, self.dim
        X = self._init_population()
        fit = self._evaluate_population(X)
        self._update_best(X, fit)
        # --- Iteration ---
        for t in range(self.max_iter):
            alpha = self.C * np.exp(-(t + 1) / self.max_iter)   # density factor
            prey = self.best_position
            I = self._intensity(X, prey)[:, None]               # (N, 1)
            F = np.where(self.rng.random((N, 1)) <= 0.5, 1.0, -1.0)  # search direction flag
            r = self.rng.random((N, 1))                              # phase selector
            d = prey - X                                             # (N, D)
            r3, r4, r5, r7 = (self.rng.random((N, D)) for _ in range(4))
            # digging phase (cardioid motion)
            dig = (prey + F * self.beta * I * prey
                   + F * r3 * alpha * d
                   * np.abs(np.cos(2 * np.pi * r4) * (1 - np.cos(2 * np.pi * r5))))
            # honey phase
            honey = prey + F * r7 * alpha * d
            X_new = self._clip(np.where(r < 0.5, dig, honey))
            fit_new = self._evaluate_population(X_new)
            improved = fit_new < fit                                  # greedy replacement
            X[improved], fit[improved] = X_new[improved], fit_new[improved]
            self._update_best(X, fit)
            self.convergence_curve[t] = self.best_fitness
        # --- Return ---
        return self.best_position, self.best_fitness, self.convergence_curve
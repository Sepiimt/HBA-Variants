# --- Imports ---
from typing import Tuple, Callable
from typeguard import typechecked
import numpy as np
from ._base import BaseOptimizer

# --- Classes ---
class DMHBA(BaseOptimizer):
    # --- Documentation ---
    """
    # DMHBA
    
    **Dynamic mean-based Honey Badger Algorithm.**

    **Source: Yasear, J. Comput. Des. Eng. 2026, 13(1), 395-461 (doi:10.1093/jcde/qwaf135).
    Behaviour cross-checked against the authors' MATLAB reference (MIT licence).**

    Digging (r < 0.5): attractor is the population mean x_m (Eq. 11)
        x_new = x_m + F*beta(t)*I*x_m + F*r3*alpha*d_i*|cos(2*pi*r4)*(1-cos(2*pi*r5))|
    Honey   (r >= 0.5): x_new = x_prey + F*r7*alpha*d_i                (Eq. 8, unchanged)
    beta(t) = beta_max * (1 - exp(-lam * t / T))                       (Eq. 9)
    alpha   = C * exp(-t / T)                                          (Eq. 7)

    C, lam, beta_max : 2, 0.2, 6 (paper Table 4 and Eq. 9)
    Cost: N evaluations per iteration, like the baseline HBA.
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
            C: float = 2.0, 
            lam: float = 0.2, 
            beta_max: float = 6.0
            ):
        # --- Super Class Init ---
        super().__init__(
            objective, dim, lb, ub, 
            pop_size = pop_size, 
            max_iter = max_iter, 
            seed = seed)
        # --- Input Validation ---
        if lam <= 0:
            raise ValueError("lam must be positive.")
        # --- Setting Parameters ---
        self.C, self.lam, self.beta_max = C, lam, beta_max
        self._eps = np.finfo(float).eps

    def _beta(self, t: int) -> float:
        return self.beta_max * (1.0 - np.exp(-self.lam * t / self.max_iter))

    def _intensity(self, X: np.ndarray, prey: np.ndarray) -> np.ndarray:
        # --- Documentation ---
        """I_i = r2 * S_i / (4*pi*d_i^2), with squared norms and eps added inside,
        and the next badger taken circularly (as in the reference code)."""
        # --- Implementation ---
        nxt = np.roll(X, -1, axis=0)
        d2 = np.sum((X - prey + self._eps) ** 2, axis=1)
        S = np.sum((X - nxt + self._eps) ** 2, axis=1)
        return self.rng.random(self.pop_size) * S / (4.0 * np.pi * d2)

    def optimize(self) -> Tuple[np.ndarray, float, np.ndarray]:
        N, D, T = self.pop_size, self.dim, self.max_iter
        X = self._init_population()
        fit = self._evaluate_population(X)
        self._update_best(X, fit)
        # --- Iterating ---
        for t in range(1, T + 1):
            alpha = self.C * np.exp(-t / T)
            beta = self._beta(t)
            prey = self.best_position.copy()           # fixed for the whole iteration
            I = self._intensity(X, prey)               # snapshot, once per iteration

            for i in range(N):
                x_m = X.mean(axis=0)                   # Eq. 10, over the live population
                d = prey - X[i]
                r = self.rng.random()
                F = 1.0 if self.rng.random() < 0.5 else -1.0

                if r < 0.5:                            # mean-guided digging
                    r3, r4, r5 = (self.rng.random(D) for _ in range(3))
                    x_new = (x_m + F * beta * I[i] * x_m
                             + F * r3 * alpha * d
                             * np.abs(np.cos(2 * np.pi * r4) * (1 - np.cos(2 * np.pi * r5))))
                else:                                  # honey phase
                    x_new = prey + F * self.rng.random(D) * alpha * d

                x_new = self._clip(x_new)
                f_new = self._evaluate(x_new)
                if f_new < fit[i]:                     # greedy, strict
                    X[i], fit[i] = x_new, f_new
            # --- Updating Values ---
            self._update_best(X, fit)                  # best updated after the sweep
            self.convergence_curve[t - 1] = self.best_fitness
        # --- Return ---
        return self.best_position, self.best_fitness, self.convergence_curve
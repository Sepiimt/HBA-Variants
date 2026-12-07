# --- Imports ---
from typing import Tuple, Callable, Literal
from typeguard import typechecked
import numpy as np
from .hba import HBA


class Alpha4CycRhoHBA(HBA):
    """ 
    # HBA
    **HBA with the logarithmic density factor alpha4
     and a cycloid polar-diameter (rho) digging trajectory.**

    **Source: Zhang, Wang, Li, Zhang, Wang & Wang, Artif. Intell. Rev. 57:55 (2024).**

    Digging  : x_new = x_prey + F*beta*I*x_prey + F*alpha4*d_i*s(t)       (Table 2)
               s(t) = sqrt(x4^2 + y4^2)/2.65 * 5,  l = 0.05*pi*t
               x4 = 10*(l - sin l)/160,  y4 = 10*(1 - cos l)/10
    Honey    : x_new = x_prey + F*r7*alpha4*d_i
    alpha4   : (2/9) * log(t/T) / log(1/C)                                (Eq. 11)

    beta, C    : 6, 2 (original HBA)
    alpha_mode : "paper"      -> Eq. 11 literally (constant 2/9, tuned for T~512)
                 "normalized" -> C*ln(T/t)/ln(T): starts at C, ends at 0 for any T
    Same cost as the baseline: N evaluations per iteration.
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
            C: float = 2.0, 
            alpha_mode: Literal["paper", "normalized"] = "paper"
            ):
        # --- Super Class init ---
        super().__init__(
            objective, dim, lb, ub, 
            pop_size = pop_size, 
            max_iter = max_iter, 
            seed = seed, 
            beta = beta, 
            C = C)
        # --- Input Validation ---
        if alpha_mode == "paper" and self.C <= 1.0:
            raise ValueError('`alpha_mode = "paper"` needs `C > 1`; (`log(1/C)` must be non-zero)!')
        # --- Setting Parameters ---
        self.alpha_mode = alpha_mode

    def _alpha4(self, t: int) -> float:
        T = self.max_iter
        if self.alpha_mode == "paper":
            return (2.0 / 9.0) * np.log(t / T) / np.log(1.0 / self.C)
        return self.C if T == 1 else self.C * np.log(T / t) / np.log(T)

    @staticmethod
    def _cycloid_scale(t: int) -> float:
        l = 0.05 * np.pi * t
        x4 = 10.0 * (l - np.sin(l)) / 160.0
        y4 = 10.0 * (1.0 - np.cos(l)) / 10.0
        return np.sqrt(x4 ** 2 + y4 ** 2) / 2.65 * 5.0

    def optimize(self) -> Tuple[np.ndarray, float, np.ndarray]:
        N, D, T = self.pop_size, self.dim, self.max_iter
        X = self._init_population()
        fit = self._evaluate_population(X)
        self._update_best(X, fit)
        # --- Iterations ---
        for t in range(1, T + 1):
            alpha4 = self._alpha4(t)
            s = self._cycloid_scale(t)
            prey = self.best_position
            I = self._intensity(X, prey)[:, None]                         # Eq. 3
            F = np.where(self.rng.random((N, 1)) <= 0.5, 1.0, -1.0)       # Eq. 6
            r = self.rng.random((N, 1))
            d = prey - X
            dig = prey + F * self.beta * I * prey + F * alpha4 * d * s    # Table 2
            honey = prey + F * self.rng.random((N, D)) * alpha4 * d       # Eq. 7 with alpha4
            X_new = self._clip(np.where(r < 0.5, dig, honey))
            fit_new = self._evaluate_population(X_new)
            improved = fit_new < fit                                      # greedy retention
            X[improved], fit[improved] = X_new[improved], fit_new[improved]
            # --- Updating ---
            self._update_best(X, fit)
            self.convergence_curve[t - 1] = self.best_fitness
        # --- Return ---
        return self.best_position, self.best_fitness, self.convergence_curve
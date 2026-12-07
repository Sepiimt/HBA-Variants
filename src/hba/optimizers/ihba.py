# --- Imports ---
from typing import Tuple, Callable
from typeguard import typechecked
import numpy as np
from ._base import BaseOptimizer

# --- Classes ---
class IHBA(BaseOptimizer):
    """
    # IHBA
    **Improved HBA with cubic-chaos init, random-value perturbation, and a
    stagnation-triggered elite tangent search + differential mutation pass.**

    **Source: He, Chang & Chen, Processes 2025, 13(1), 256.**

    :param `beta`: Original HBA constants (`6`)
    :param `C`: Original HBA constants (`2`)
    :param `rho`: Cubic map parameter (paper: `3.0`; standard map uses `2.59`)
    :param `F0`: Differential mutation factor (paper: `0.4`)
    :param `stagnation_limit`: iterations of unchanged best before the hybrid pass (paper: `3`)
    :param `accept_equal`: greedy replacement uses `<=` (as in the paper's pseudocode)

    ## Notes 
    - n_evals exceeds pop_size * max_iter (init costs 2N evaluations and each
    hybrid pass costs N more). eval_curve records cumulative evaluations per
    iteration so you can compare variants at equal budget.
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
            rho: float = 3.0, 
            F0: float = 0.4,
            stagnation_limit: int = 3, 
            accept_equal: bool = True
            ):
        # --- Super CLass init ---
        super().__init__(
            objective, dim, lb, ub, 
            pop_size = pop_size, 
            max_iter = max_iter, 
            seed = seed)
        # --- Input Validation ---
        if self.pop_size < 4:
            raise ValueError("IHBA needs `pop_size >= 4` (three distinct random individuals)!")
        # --- Setting Parameters ---
        self.beta, self.C, self.rho, self.F0 = beta, C, rho, F0
        self.stagnation_limit = stagnation_limit
        self.accept_equal = accept_equal
        self._eps = np.finfo(float).eps
        self._X = None
        self._fit = None
        self.eval_curve = np.zeros(self.max_iter, dtype=int)

    # ---- initialization: cubic chaos + population filtering (Eq. 9, Alg. 1) ----
    def _cubic_init(self, n: int) -> np.ndarray:
        z = np.empty((n, self.dim))
        z_prev = self.rng.uniform(0.01, 0.99, self.dim)
        for k in range(n):
            z_prev = self.rho * z_prev * (1.0 - z_prev ** 2)
            z[k] = z_prev
        z = np.clip(np.abs(z), 0.0, 1.0)   # rho=3 can leave [0, 1]; see notes
        return self.lb + z * (self.ub - self.lb)

    # ---- helpers ----
    def _intensity(self, i: int, prey: np.ndarray) -> float:
        nxt = self._X[(i + 1) % self.pop_size]
        S = np.sum((self._X[i] - nxt) ** 2)
        d2 = np.sum((prey - self._X[i]) ** 2) + self._eps
        return self.rng.random() * S / (4.0 * np.pi * d2)

    def _try_accept(self, i: int, x_new: np.ndarray) -> None:
        x_new = self._clip(x_new)
        f_new = self._evaluate(x_new)
        accept = f_new <= self._fit[i] if self.accept_equal else f_new < self._fit[i]
        if accept:
            self._X[i], self._fit[i] = x_new, f_new
        if f_new <= self.best_fitness:
            self.best_fitness = float(f_new)
            self.best_position = x_new.copy()

    # ---- elite tangent search + differential mutation (Eqs. 13-15) ----
    def _hybrid_pass(self, t: int) -> None:
        N, D = self.pop_size, self.dim
        order = np.argsort(self._fit)
        elite, explore = order[: N // 2], order[N // 2:]
        optS = self.best_position.copy()
        norm_opt = np.linalg.norm(optS)

        for i in elite:
            theta = self.rng.random() * np.pi / 2.1
            step = (10.0 * np.sign(self.rng.random() - 0.5)
                    * norm_opt * np.log(1.0 + 10.0 * D / t))
            xi = self._X[i].copy()
            if np.array_equal(xi, optS):                       # Eq. 13(a)
                x_new = xi + step * np.tan(theta) * (self.rng.random() * xi - optS)
            else:                                              # Eq. 13(b)
                x_new = xi + step * np.tan(theta) * (xi - optS)
            self._try_accept(i, x_new)

        for i in explore:
            a, b, c = self.rng.choice(N, size=3, replace=False)  # Eq. 15 (DE/rand/1)
            x_new = self._X[a] + self.F0 * (self._X[b] - self._X[c])
            self._try_accept(i, x_new)

    def optimize(self) -> Tuple[np.ndarray, float, np.ndarray]:
        N, D, T = self.pop_size, self.dim, self.max_iter

        # Algorithm 1: generate 2N chaotic candidates, keep the best N
        X0 = self._cubic_init(2 * N)
        f0 = self._evaluate_population(X0)
        keep = np.argsort(f0)[:N]
        self._X, self._fit = X0[keep].copy(), f0[keep].copy()
        self._update_best(self._X, self._fit)

        stagnation = 0
        for t in range(1, T + 1):
            prev_best = self.best_fitness
            alpha = self.C * np.exp(-t / T)          # Eq. 5
            m = 2.0 - 2.0 * t / T                    # 2 -> 0 linearly

            for i in range(N):
                prey = self.best_position
                I = self._intensity(i, prey)
                A = 2.0 * m * self.rng.random() - m  # Eq. 10
                F = 1.0 if self.rng.random() < 0.5 else -1.0
                r = self.rng.random()

                if abs(A) >= 1.0:                    # random-individual guidance (Eqs. 11-12)
                    base = self._X[self.rng.integers(N)].copy()
                else:                                # standard best-guided (Eqs. 6, 8)
                    base = prey.copy()
                d = base - self._X[i]

                if r < 0.5:                          # digging phase
                    r3, r4, r5 = (self.rng.random(D) for _ in range(3))
                    x_new = (base + F * self.beta * I * base
                             + F * r3 * alpha * d
                             * np.abs(np.cos(2 * np.pi * r4) * (1 - np.cos(2 * np.pi * r5))))
                else:                                # honey phase
                    x_new = base + F * self.rng.random(D) * alpha * d

                self._try_accept(i, x_new)

            # conditional hybrid search
            stagnation = 0 if self.best_fitness < prev_best else stagnation + 1
            if stagnation >= self.stagnation_limit:
                before = self.best_fitness
                self._hybrid_pass(t)
                if self.best_fitness < before:
                    stagnation = 0

            self.convergence_curve[t - 1] = self.best_fitness
            self.eval_curve[t - 1] = self.n_evals

        return self.best_position, self.best_fitness, self.convergence_curve
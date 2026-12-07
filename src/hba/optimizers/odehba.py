# --- Imports ---
from typing import Tuple, Callable
from typeguard import typechecked
import numpy as np
import math
from ._base import BaseOptimizer

_TINY = np.finfo(float).tiny


class ODEHBA(BaseOptimizer):
    """
    # ODEHBA
    **Orthogonal opposition-based learning HBA with differential evolution and
    an equilibrium pool.**

    **Source: Huang, Zhou, Deng, Zhao, Luo & Wei, Alexandria Eng. J. 91 (2024) 348-367.**

    Per iteration: (1) HBA candidates guided by a random member of the
    equilibrium pool (Eqs. 18-20); (2) DE on those candidates, each trial
    compared with the previous individual (Eqs. 16-17); (3) OOBL: per badger,
    the better of an orthogonal-crossover point and a Levy-opposite point
    replaces it if better (Eqs. 13, 15).

    :param `beta`: Original HBA constants (`6`) 
    :param `C`: Original HBA constants (`6`)
    :param `F0`: 0.3 (paper Table `3`)
    :param `C`R: 0.3 (paper Table `3`)
    :param `oed_factor_analysis`: Run orthogonal factor analysis in the OED step
    :param `d_from_guide`: `False` -> `d_i = x_prey - x_i` (paper Eq. 3, literal) / `True`  -> `d_i = C_eq - x_i`
    :param `accept_equal`: `False` -> strict "better" retention
    :param `levy_beta`: Mantegna exponent (paper: `1.5`)

    ## Notes
    - Cost per iteration is about N * (M + 3) evaluations, where `M = 2**ceil(log2(D + 1))` is the orthogonal array size (see notes).
    - `eval_curve` records cumulative evaluations per iteration.
    """

    @typechecked
    def __init__(
            self,
            /,
            objective: Callable[[np.ndarray], float], 
            dim, 
            lb, ub,
            *,
            pop_size: int = 30, 
            max_iter: int = 100, 
            seed: int | None = None,
            beta: float = 6.0, 
            C: float = 2.0, 
            F0: float = 0.3, 
            CR: float = 0.3,
            oed_factor_analysis: bool = True, 
            d_from_guide: bool = False,
            accept_equal: bool = False, 
            levy_beta: float = 1.5):
        # --- Super Class Init ---
        super().__init__(
            objective, dim, lb, ub, 
            pop_size = pop_size, 
            max_iter = max_iter, 
            seed = seed)
        # --- Input Validation ---
        if self.pop_size < 4:
            raise ValueError("ODEHBA needs `pop_size >= 4` (pool of 4, DE needs 3 others)!")
        # --- Setting Parameter ---
        self.beta, self.C, self.F0, self.CR = beta, C, F0, CR
        self.oed_factor_analysis = oed_factor_analysis
        self.d_from_guide = d_from_guide
        self.accept_equal = accept_equal
        self.levy_beta = levy_beta
        self._eps = np.finfo(float).eps
        b = levy_beta
        self._sigma_x = (math.gamma(1 + b) * math.sin(math.pi * b / 2)
                         / (math.gamma((1 + b) / 2) * b * 2 ** ((b - 1) / 2))) ** (1 / b)
        self._oa = self._build_oa(self.dim)
        self._X = None
        self._fit = None
        self.eval_curve = np.zeros(self.max_iter, dtype=int)

    # ---- Orthogonal Array L_M(2^D), M = 2**ceil(log2(D+1)) (Eq. 14, Table 1) ----
    @staticmethod
    def _build_oa(D: int) -> np.ndarray:
        M = 1
        while M < D + 1:
            M *= 2
        bits = np.arange(M)[:, None] & np.arange(1, D + 1)[None, :]
        parity = np.zeros_like(bits)
        while bits.any():
            parity ^= bits & 1
            bits >>= 1
        return parity.astype(int)            # (M, D) of {0, 1}

    # ---- Helpers ----
    def _levy(self, size: int) -> np.ndarray:  # Eqs. 9-12
        x = self.rng.normal(0.0, self._sigma_x, size)
        y = np.maximum(np.abs(self.rng.normal(0.0, 1.0, size)), _TINY)
        return 0.05 * x / y ** (1.0 / self.levy_beta)

    def _accept(self, i: int, x: np.ndarray, f: float) -> None:
        better = f <= self._fit[i] if self.accept_equal else f < self._fit[i]
        if better:
            self._X[i], self._fit[i] = x, f
        if f < self.best_fitness:
            self.best_fitness = float(f)
            self.best_position = x.copy()

    # ---- Equilibrium-pool HBA Step (Eqs. 18-20) ----
    def _hba_candidates(self, alpha: float) -> np.ndarray:
        N, D = self.pop_size, self.dim
        top4 = self._X[np.argsort(self._fit)[:4]]
        pool = np.vstack([top4, top4.mean(axis=0)])                      # Eq. 18
        Ceq = pool[self.rng.integers(5, size=N)]
        prey = self.best_position

        nxt = np.roll(self._X, -1, axis=0)
        S = np.sum((self._X - nxt) ** 2, axis=1)
        d2 = np.sum((prey - self._X) ** 2, axis=1) + self._eps
        I = (self.rng.random(N) * S / (4.0 * np.pi * d2))[:, None]       # Eq. 3

        F = np.where(self.rng.random((N, 1)) < 0.5, 1.0, -1.0)           # Eq. 5
        r = self.rng.random((N, 1))
        d = (Ceq if self.d_from_guide else prey) - self._X
        r3, r4, r5, r7 = (self.rng.random((N, D)) for _ in range(4))

        dig = (Ceq + F * self.beta * I * Ceq                              # Eq. 19
               + F * r3 * alpha * d
               * np.abs(np.cos(2 * np.pi * r4)) * np.abs(1 - np.cos(2 * np.pi * r5)))
        honey = Ceq + F * r7 * alpha * d                                  # Eq. 20
        return self._clip(np.where(r < 0.5, dig, honey))

    # ---- Differential Evolution on the HBA Candidates (Eqs. 16-17) ----
    def _de_pass(self, X_h: np.ndarray) -> None:
        N, D = self.pop_size, self.dim
        U = np.empty((N, D))
        for i in range(N):
            idx = self.rng.choice(N - 1, size=3, replace=False)
            idx = idx + (idx >= i)                                        # exclude i
            r1, r2, r3 = idx
            v = X_h[r1] + self.F0 * (X_h[r2] - X_h[r3])                   # Eq. 16
            mask = self.rng.random(D) < self.CR                           # Eq. 17
            U[i] = np.where(mask, v, X_h[i])
        U = self._clip(U)
        fU = self._evaluate_population(U)
        for i in range(N):
            self._accept(i, U[i], fU[i])

    # ---- Orthogonal Experimental Design: x_best (+) x_i (Eq. 15) ----
    def _oed_crossover(self, x_best: np.ndarray, x_i: np.ndarray):
        A = self._oa
        trials = np.where(A == 0, x_best[None, :], x_i[None, :])  # level 0 -> best, 1 -> x_i
        f = self._evaluate_population(trials)
        m = int(np.argmin(f))
        cand, f_cand = trials[m].copy(), float(f[m])
        if self.oed_factor_analysis:                              # predict best level per factor
            n1 = A.sum(axis=0)
            mean1 = (A.T @ f) / n1
            mean0 = ((1 - A).T @ f) / (A.shape[0] - n1)
            pred = np.where(mean1 < mean0, x_i, x_best)
            f_pred = self._evaluate(pred)
            if f_pred < f_cand:
                cand, f_cand = pred.copy(), float(f_pred)
        return cand, f_cand

    # ---- Orthogonal Opposition-Based Learning (Sec. 3.1.3, Fig. 2) ----
    def _oobl_pass(self) -> None:
        for i in range(self.pop_size):
            x_i = self._X[i].copy()
            x_obl = self._clip(self.lb + self.ub - x_i * self._levy(self.dim))   # Eq. 13
            f_obl = self._evaluate(x_obl)
            if np.array_equal(x_i, self.best_position):   # all OA rows identical: skip
                x_oed, f_oed = self.best_position.copy(), self.best_fitness
            else:
                x_oed, f_oed = self._oed_crossover(self.best_position.copy(), x_i)
            x, f = (x_oed, f_oed) if f_oed < f_obl else (x_obl, f_obl)
            self._accept(i, x, f)

    def optimize(self) -> Tuple[np.ndarray, float, np.ndarray]:
        T = self.max_iter
        self._X = self._init_population()
        self._fit = self._evaluate_population(self._X)
        self._update_best(self._X, self._fit)
        # --- Iteration ---
        for t in range(1, T + 1):
            alpha = self.C * np.exp(-t / T)                               # Eq. 4
            X_h = self._hba_candidates(alpha)
            self._de_pass(X_h)
            self._oobl_pass()
            self.convergence_curve[t - 1] = self.best_fitness
            self.eval_curve[t - 1] = self.n_evals
        # --- Return ---
        return self.best_position, self.best_fitness, self.convergence_curve
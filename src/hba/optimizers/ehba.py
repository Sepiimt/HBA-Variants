# --- Imports ---
from typing import Tuple, Callable
from typeguard import typechecked
import numpy as np
from ._base import BaseOptimizer

_TINY = np.finfo(float).tiny

# --- Classes ---
class EHBA(BaseOptimizer):
    # --- Documentation ---
    """
    # EHBA
    **Enhanced HBA: dynamic opposite learning init + DE pass + quantum local search / dynamic Laplace crossover in the honey stage.**
    > Source: Huang & Hu, Biomimetics 2024, 9(1), 21.
    
    :param beta: original HBA constants (`6`)
    :param  C: original HBA constants (`2`)
    :param F_s: DE mutation factor. NOT given in the sections of the paper I could read; defaults are mine.
    :param CR: Crossover rate. NOT given in the sections of the paper I could read; defaults are mine.                         
    :param q_beta_max: Quantum expansion coefficient bounds (1.0, 0.5; Eq. 14)
    :param q_beta_min: Quantum expansion coefficient bounds (1.0, 0.5; Eq. 14)
    :param laplace_offspring: Which Laplace-crossover offspring becomes the move (`1` = centred on the random badger, `2` = centred on the best)
    :param accept_equal: Greedy replacement uses <= (paper's pseudocode)

    ## Notes
    - Cost: 2N evaluations at init and 2N per iteration (DE pass + HBA pass).
    - `eval_curve` records cumulative evaluations per iteration.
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
            F_s: float = 0.5, 
            CR: float = 0.9,
            q_beta_max: float = 1.0, 
            q_beta_min: float = 0.5,
            laplace_offspring: int = 1, 
            accept_equal: bool = True
            ):
        # --- Super CLass Init ---
        super().__init__(
            objective, dim, lb, ub, 
            pop_size = pop_size, 
            max_iter = max_iter, 
            seed = seed
            )
        # --- Input Validation ---
        self._init_input_validation(
            pop_size = pop_size,
            laplace_offspring = laplace_offspring
            )
        # --- Setting Parameters ---
        self.beta, self.C, self.F_s, self.CR = beta, C, F_s, CR
        self.q_beta_max, self.q_beta_min = q_beta_max, q_beta_min
        self.laplace_offspring = laplace_offspring
        self.accept_equal = accept_equal
        self._eps = np.finfo(float).eps
        self._X = None
        self._fit = None
        self.eval_curve = np.zeros(self.max_iter, dtype=int)

    # --- Init Input Validation ---
    @staticmethod
    def _init_input_validation(*args, **kawargs):
        if kawargs['pop_size'] < 4:
            raise ValueError("EHBA2024 needs `pop_size >= 4`!")
        if kawargs['laplace_offspring'] not in (1, 2):
            raise ValueError("`laplace_offspring` must be `1` or `2`!")
        
    # ---- initialization: dynamic opposite learning (Eq. 10, Alg. 1) ----                      |
    # def _dol_population(self, P_init: np.ndarray) -> np.ndarray:                              |
    #     n = P_init.shape[0]                                                                   |
    #     r8 = self.rng.random((n, 1))                                                          |---|Obsolete
    #     r9 = self.rng.random((n, 1))                                                          |
    #     P_dobl = P_init * r8 * (r9 * (self.ub + self.lb - P_init)) - P_init  # as printed     |
    #     return self._clip(P_dobl)                                                             |

    def _dol_population(self, P_init):
        n = P_init.shape[0]
        r8, r9 = self.rng.random((n, 1)), self.rng.random((n, 1))
        P_opp = self.ub + self.lb - P_init
        return self._clip(P_init + r8 * (r9 * P_opp - P_init))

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

    # ---- differential mutation pass (Eqs. 11-13), synchronous ----
    def _de_pass(self) -> None:
        N, D = self.pop_size, self.dim
        trials = np.empty((N, D))
        for i in range(N):
            r1, r2, r3 = self.rng.choice(N, size=3, replace=False)
            v = self._X[r1] + self.F_s * (self._X[r2] - self._X[r3])     #> Eq. 11 (r2 - r3)
            mask = self.rng.random(D) < self.CR                           #> Eq. 12
            mask[self.rng.integers(D)] = True
            trials[i] = np.where(mask, v, self._X[i])
        trials = self._clip(trials)
        f_trials = self._evaluate_population(trials)
        better = f_trials < self._fit                                     #> Eq. 13
        self._X[better], self._fit[better] = trials[better], f_trials[better]
        self._update_best(self._X, self._fit)

    # ---- honey-stage moves ----
    def _quantum_move(self, i: int, prey: np.ndarray, q_beta: float) -> np.ndarray:
        D = self.dim
        P_bar = self._X.mean(axis=0)
        phi = self.rng.random(D)
        u = np.maximum(self.rng.random(D), _TINY)
        Q = phi * P_bar + (1.0 - phi) * prey                              #> Eq. 15
        sign = np.where(self.rng.random(D) < 0.5, 1.0, -1.0)
        return Q + sign * q_beta * np.abs(P_bar - self._X[i]) * np.log(1.0 / u)  #> Eq. 16

    def _laplace_move(self, prey: np.ndarray, b: float) -> np.ndarray:
        D = self.dim
        o1 = self._X[self.rng.integers(self.pop_size)]                    #> random badger
        o2 = prey                                                         #> current best
        eps = np.maximum(self.rng.random(D), _TINY)
        lam = np.where(eps <= 0.5, -b * np.log(eps), b * np.log(eps))     #> a=0; Eqs. 18/21/22
        spread = np.abs(o1 - o2)
        centre = o1 if self.laplace_offspring == 1 else o2                #> Eqs. 19/20
        # --- Return ---
        return centre + lam * spread

    def optimize(self) -> Tuple[np.ndarray, float, np.ndarray]:
        N, D, T = self.pop_size, self.dim, self.max_iter
        #> Initialization: random + opposite population, keep the best N of 2N
        P_init = self._init_population()
        P_all = np.vstack([P_init, self._dol_population(P_init)])
        f_all = self._evaluate_population(P_all)
        keep = np.argsort(f_all)[:N]
        self._X, self._fit = P_all[keep].copy(), f_all[keep].copy()
        self._update_best(self._X, self._fit)
        # --- Main Loop ---
        for t in range(1, T + 1):
            alpha = self.C * np.exp(-t / T)                               #> Eq. 6
            q_beta = (self.q_beta_max - self.q_beta_min) * (T - t) / T + self.q_beta_min
            w = 1.0 - t / T
            # --- DE Pass ---
            self._de_pass()
            # --- Honey-Stage Moves ---
            for i in range(N):
                prey = self.best_position
                if self.rng.random() < 0.5:                               #> digging, Eq. 8
                    I = self._intensity(i, prey)
                    F = 1.0 if self.rng.random() <= 0.5 else -1.0
                    d = prey - self._X[i]
                    r3, r4, r5 = (self.rng.random(D) for _ in range(3))
                    x_new = (prey + F * self.beta * I * prey
                             + F * r3 * alpha * d
                             * np.abs(np.cos(2 * np.pi * r4) * (1 - np.cos(2 * np.pi * r5))))
                elif self.rng.random() > w:                               #> r1 > 1 - t/T
                    x_new = self._quantum_move(i, prey, q_beta)
                else:                                                     #> r2 <= 1 - t/T -> b=1
                    b = 1.0 if self.rng.random() <= w else 0.5
                    x_new = self._laplace_move(prey, b)
                self._try_accept(i, x_new)
            # --- Update Convergence Curve ---
            self.convergence_curve[t - 1] = self.best_fitness
            self.eval_curve[t - 1] = self.n_evals
        # --- Return ---
        return self.best_position, self.best_fitness, self.convergence_curve
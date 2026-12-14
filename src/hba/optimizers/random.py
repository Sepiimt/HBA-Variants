# --- Imports ---
from typing import Callable, Literal, Tuple
import numpy as np
from typeguard import typechecked
from ._base import BaseOptimizer

# --- Classes ---
class RandomSearch(BaseOptimizer):
    """
    # Random Search (baseline)
    No search strategy at all: random masks scored with the same objective, budget and seeds as every other variant.
    Answers the question "does the metaheuristic beat random sampling at equal cost?".

    :param sampler: \nHow a random mask is drawn.\n
    \t- `"stratified"` (default): draw the subset size k uniformly from 1..D, then a random subset of that size. \
        Covers small subsets properly.
    \t- `"uniform"`: every feature is kept with probability 0.5 (matches how the other variants decode a random position; \
        subset sizes concentrate around D/2).

    ## Notes
    - Cost follows the HBA convention: one initial batch + `max_iter` batches of `pop_size` masks = `pop_size * (max_iter + 1)` evaluations. \
        With the shared defaults (30, 100) this equals HBA's budget.
    - Positions are exactly `lb` / `ub` (stratified) or uniform in [lb, ub] (uniform), so they decode to the intended mask.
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
            sampler: Literal["stratified", "uniform"] = "stratified",
            ):
        # --- Setting Parameters ---
        super().__init__(objective, dim, lb, ub, pop_size=pop_size, max_iter=max_iter, seed=seed)
        self.sampler = sampler
        self.eval_curve = np.zeros(self.max_iter, dtype=int)
        self._init_input_validation()

    def _init_input_validation(self) -> None:
        # --- Input Validation ---
        if self.pop_size < 1:
            raise ValueError("`pop_size` must be at least 1.")
        if self.max_iter < 1:
            raise ValueError("`max_iter` must be at least 1.")

    def _sample(self, n: int) -> np.ndarray:
        # --- Uniform: Each Coordinate Independent, P(selected) = 0.5 ---
        if self.sampler == "uniform":
            return self._init_population() if n == self.pop_size else (
                self.lb + self.rng.random((n, self.dim)) * (self.ub - self.lb))
        # --- Stratified: Subset Size First, Then Which Features ---
        X = np.tile(self.lb, (n, 1))
        for i in range(n):
            k = int(self.rng.integers(1, self.dim + 1))
            chosen = self.rng.permutation(self.dim)[:k]
            X[i, chosen] = self.ub[chosen]
        return X

    def optimize(self) -> Tuple[np.ndarray, float, np.ndarray]:
        # --- Initial Batch ---
        X = self._sample(self.pop_size)
        self._update_best(X, self._evaluate_population(X))
        # --- Main Loop (batches of independent random masks) ---
        for t in range(1, self.max_iter + 1):
            X = self._sample(self.pop_size)
            self._update_best(X, self._evaluate_population(X))
            self.convergence_curve[t - 1] = self.best_fitness
            self.eval_curve[t - 1] = self.n_evals
        # --- Return ---
        return self.best_position, self.best_fitness, self.convergence_curve

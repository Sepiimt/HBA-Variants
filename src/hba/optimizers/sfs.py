# --- Imports ---
from typing import Callable, Literal, Tuple
import numpy as np
from typeguard import typechecked
from ._base import BaseOptimizer

# --- Classes ---
class SequentialForwardSelection(BaseOptimizer):
    """
    # Sequential Forward Selection (SFS, baseline)
    The classic greedy wrapper: start from no features, repeatedly add the single feature that gives the best fitness.
    It uses the exact same objective (KNN balanced accuracy + feature-ratio penalty, same CV folds) as every other variant.

    :param stop: Stopping condition.\n
    \t- `"no_improvement"` (default): stop as soon as the best candidate of a step fails to lower the best fitness \
        found so far by more than `min_delta`; that feature is NOT added. 
    \t- `"full_path"`: always continue until all D features are in, then return the best subset along the path.
    :param min_delta: Minimum fitness decrease that counts as an improvement (`"no_improvement"` only).

    ## Notes
    - Deterministic: `seed`, `pop_size` and `max_iter` are accepted (they come from the shared config) but unused, so one run is enough.
    - Tie-break: among equal candidates the lowest feature index wins.
    - Evaluation budget: step s tries every remaining feature, so a run costs at most `D + (D-1) + ... + 1 = D(D+1)/2` evaluations \
        (465 for D=30, 595 for D=34, 55 for D=10), fewer when `"no_improvement"` stops early. It is not meant to use a larger budget.
    - `convergence_curve` / `eval_curve` have one entry per completed step (best fitness / cumulative evaluations).
    """

    # --- Marker: cost does not depend on `max_iter` (used by the multi-seed runner) ---
    fixed_cost = True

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
            stop: Literal["no_improvement", "full_path"] = "no_improvement",
            min_delta: float = 0.0,
            ):
        # --- Setting Parameters ---
        super().__init__(objective, dim, lb, ub, pop_size=pop_size, max_iter=max_iter, seed=seed)
        self.stop = stop
        self.min_delta = float(min_delta)
        if self.min_delta < 0:
            raise ValueError("`min_delta` must be >= 0.")
        # --- One Entry Per Step (a path has at most `dim` steps), instead of per iteration ---
        self.convergence_curve = np.zeros(self.dim)
        self.eval_curve = np.zeros(self.dim, dtype=int)
        self.n_steps = 0

    def _position(self, mask: np.ndarray) -> np.ndarray:
        # --- Mask -> Position That Decodes Back To The Same Mask ---
        return np.where(mask, self.ub, self.lb)

    def optimize(self) -> Tuple[np.ndarray, float, np.ndarray]:
        selected = np.zeros(self.dim, dtype=bool)
        # --- Forward Steps ---
        for step in range(self.dim):
            step_fit, step_j = np.inf, -1
            # --- Try Adding Each Remaining Feature (ascending index => deterministic tie-break) ---
            for j in np.flatnonzero(~selected):
                candidate = selected.copy()
                candidate[j] = True
                f = self._evaluate(self._position(candidate))
                if f < step_fit:
                    step_fit, step_j = f, int(j)
            # --- Stopping Condition ---
            improved = step_fit < self.best_fitness - self.min_delta
            if self.stop == "no_improvement" and not improved:
                break
            # --- Add The Best Feature ---
            selected[step_j] = True
            # --- Best Subset Along The Path (strict `<`: earliest minimum wins in "full_path") ---
            if step_fit < self.best_fitness:
                self.best_fitness = float(step_fit)
                self.best_position = self._position(selected)
            # --- Bookkeeping ---
            self.convergence_curve[step] = self.best_fitness
            self.eval_curve[step] = self.n_evals
            self.n_steps = step + 1
        # --- Trim To Completed Steps ---
        self.convergence_curve = self.convergence_curve[:self.n_steps]
        self.eval_curve = self.eval_curve[:self.n_steps]
        # --- Return ---
        return self.best_position, self.best_fitness, self.convergence_curve

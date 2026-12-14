# --- Imports ---
from typing import Literal
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from typeguard import typechecked
from ...models import knn_pipeline

# --- Exceptions ---
class BudgetExhausted(Exception):
    # --- Documentation ---
    """
    Raised by `KnnFeatureSelectionProblem.evaluate` once the `max_evals` budget is spent.

    The optimizers need no changes: the exception simply unwinds out of `optimize()` and the
    runner (`scripts/knn/run_optimization.py`) catches it and reads the best-so-far from the problem
    The objective-call budget (`max_evals`) has been used up.
    """

# --- Classes ---
class KnnFeatureSelectionProblem:

    @typechecked
    def __init__(
        self,
        /,
        X,
        Y,
        *,
        # --- Optimization Parameters ---
        alpha: float = 0.99,
        max_evals: int | None = None,                        #> Budget for equal-cost comparisons (None = unlimited)
        budget_unit: Literal["calls", "unique"] = "calls",   #> What `max_evals` counts: every objective call, or only distinct masks
        cache: bool = True,                                  #> Memoizes fitness by decoded mask (results are identical, only faster)
        # --- KNN Parameters ---
        knn_n_neighbors: int = 5,
        knn_weights: Literal['uniform', 'distance'] = "uniform",
        knn_algorithm: Literal['auto', 'ball_tree', 'kd_tree', 'brute'] = "auto",
        knn_leaf_size: int = 30,
        knn_p: int = 2,
        knn_metric: str = "minkowski",
        knn_n_jobs: int | None = 4,
        # --- Cross-Validation Parameters ---
        cv_n_splits: int = 5,
        cv_shuffle: bool = True,
        cv_random_state: int = 42,
        cv_n_jobs: int | None = None,
        ) -> None:
        # --- Input Validation ---
        self._input_validation(
            max_evals = max_evals,
            budget_unit = budget_unit,
            cache = cache,
        )
        # --- Data ---
        self.X = np.asarray(X)
        self.Y = np.asarray(Y)
        # --- Problem Parameters ---
        self.n_jobs = cv_n_jobs if cv_n_jobs is not None else knn_n_jobs
        self.dim = self.X.shape[1]
        self.lb = 0.0
        self.ub = 1.0
        self.alpha = alpha
        # --- Budget, Cache and Tracking State ---
        self.max_evals = max_evals
        self.budget_unit = budget_unit
        self.cache = cache
        self._cache: dict[bytes, float] = {}        #> Decoded mask (as bytes) -> fitness
        self.n_calls = 0                            #> Objective calls, cache hits included (this is the budget unit)
        self.n_unique = 0                           #> Distinct masks actually evaluated (cache misses)
        self.best_fitness = float("inf")            #> Best fitness seen over ALL calls
        self.best_mask: np.ndarray | None = None    #> Mask that achieved `best_fitness` (first one found on ties)
        self.trace: list[float] = []                #> Best-so-far fitness after each call (anytime convergence curve)
        # --- ML Model Pipeline ---
        self.model = knn_pipeline(
            n_neighbors = knn_n_neighbors,
            weights = knn_weights,
            algorithm = knn_algorithm,
            leaf_size = knn_leaf_size,
            p = knn_p,
            metric = knn_metric,
            n_jobs = knn_n_jobs,
        )
        # --- Cross Validator ---
        self.cv = StratifiedKFold(
            n_splits = cv_n_splits,
            shuffle = cv_shuffle,
            random_state = cv_random_state
        )

    @staticmethod
    def _input_validation(*args, **kwargs) -> None:
        # --- Non-Positive Budget ---
        if kwargs['max_evals'] is not None and kwargs['max_evals'] < 1:
            raise ValueError("`max_evals` must be a positive integer or None.")
        # --- Budget-Unit & Cache Relation ---
        #> Anique-mask budget is only meaningful (and only checkable) with the cache on
        if kwargs['budget_unit'] == "unique" and not kwargs['cache']:
            raise ValueError("`budget_unit = 'unique'` needs `cache = True`.")

    @staticmethod
    def decode(position: np.ndarray) -> np.ndarray:
        # --- Return ---
        return np.asarray(position) >= 0.5

    def evaluate(self, position: np.ndarray) -> float:
        # --- Converting Continuous Position Into Binary Mask ---
        mask = self.decode(position)
        # --- Budget Check ---
        if self.max_evals is not None:
            # --- By `Calls` Budget ---
            if self.budget_unit == "calls":
                exhausted = self.n_calls >= self.max_evals
            # --- By `Unique` Budget ---
            elif self.budget_unit == "unique":
                #> "unique" budget: a repeated mask is free, only a NEW mask can exceed the budget
                exhausted = self.n_unique >= self.max_evals and mask.tobytes() not in self._cache
            # --- Invalid Budget Type ---
            else:
                raise ValueError(f"Invalid budget type: {self.budget_unit}!")
            # --- If Exhausted ---
            if exhausted:
                raise BudgetExhausted(
                    f"Budget of {self.max_evals} {self.budget_unit} exhausted!")
        # --- Counting The Call ---
        self.n_calls += 1
        # --- Fitness of the Mask (Cached) ---
        fitness = self._mask_fitness(mask)
        # --- Best-So-Far Tracking ---
        if fitness < self.best_fitness:
            self.best_fitness = fitness
            self.best_mask = mask.copy()
        # --- Saving Trace ---
        self.trace.append(self.best_fitness)
        # --- Return ---
        return fitness

    def _mask_fitness(self, mask: np.ndarray) -> float:
        # --- Documentation ---
        """
        The former body of `evaluate()`, unchanged, wrapped in a lookup. 
        The fitness is a deterministic function of the mask (fixed CV folds, deterministic KNN), 
            so caching cannot change any result.
        """
        # --- Cache Lookup ---
        key = mask.tobytes()
        if self.cache and key in self._cache:
            return self._cache[key]
        self.n_unique += 1
        # --- Rejecting Empty Feature Subsets ---
        if not np.any(mask):
            fitness = 1.000001
        else:
            # --- Evaluating KNN Using Cross-Validation ---
            scores = cross_val_score(
                self.model,
                self.X[:, mask],
                self.Y,
                cv = self.cv,
                scoring = "balanced_accuracy",
                n_jobs = self.n_jobs,
            )
            balanced_accuracy = np.mean(scores)
            # --- Calculating Feature Selection Penalty ---
            feature_ratio = np.sum(mask) / self.dim
            # --- Calculating Objective Value ---
            fitness = float(
                self.alpha * (1 - balanced_accuracy)
                +
                (1 - self.alpha) * feature_ratio
            )
        # --- Storing In Cache ---
        if self.cache:
            self._cache[key] = fitness
        # --- Return ---
        return fitness

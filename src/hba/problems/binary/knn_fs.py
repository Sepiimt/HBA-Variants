# --- Imports ---
from typing import Literal
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from typeguard import typechecked
from ...models import knn_pipeline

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
        ):
        # --- Data ---
        self.X = np.asarray(X)
        self.Y = np.asarray(Y)
        # --- Problem Parameters ---
        self.n_jobs = knn_n_jobs
        self.dim = self.X.shape[1]
        self.lb = 0.0
        self.ub = 1.0
        self.alpha = alpha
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
    def decode(position: np.ndarray) -> np.ndarray:
        return np.asarray(position) >= 0.5

    def evaluate(self, position: np.ndarray) -> float:
        # --- Converting Continuous Position Into Binary Mask ---
        mask = self.decode(position)
        # --- Rejecting Empty Feature Subsets ---
        if not np.any(mask):
            # --- Return ---
            return 1.000001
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
        fitness = (
            self.alpha * (1 - balanced_accuracy)
            +
            (1 - self.alpha) * feature_ratio
        )
        # --- Return ---
        return float(fitness)
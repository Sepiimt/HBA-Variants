# --- Imports ---
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from typeguard import typechecked
from typing import Literal

# --- Funcs ---
@typechecked
def knn_pipeline(
    *,
    n_neighbors: int = 5,
    weights: Literal['uniform', 'distance'] = "uniform",
    algorithm: Literal['auto', 'ball_tree', 'kd_tree', 'brute'] = "auto",
    leaf_size: int = 30,
    p: int = 2,
    metric: str = "minkowski",
    n_jobs: int | None = 4,
    ) -> Pipeline:
    # --- Documentation ---
    """
    # KNN Pipeline Creator
    Creates a scaler + KNN pipeline.

    Keeping StandardScaler inside the Pipeline ensures the scaler is fitted
    separately on each training fold during cross-validation. This prevents
    information from a validation fold leaking into preprocessing.
    """
    # --- Input Validation ---
    _input_validation(
        n_neighbors = n_neighbors,
        weights = weights,
        p = p,
    )
    # --- KNN Instance ---
    classifier = KNeighborsClassifier(
        n_neighbors = n_neighbors,
        weights = weights,
        algorithm = algorithm,
        leaf_size = leaf_size,
        p = p,
        metric = metric,
        n_jobs = n_jobs
        )
    # --- Return ---
    return make_pipeline(StandardScaler(), classifier)

def _input_validation(*args, **kwargs) -> None:
    # --- Input validation ---
    if not isinstance(kwargs['n_neighbors'], int) or kwargs['n_neighbors'] < 1:
        raise ValueError("n_neighbors must be a positive integer")
    if not isinstance(kwargs['p'], int) or kwargs['p'] < 1:
        raise ValueError("p must be a positive integer")
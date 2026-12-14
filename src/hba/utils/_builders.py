# --- Imports ---
from inspect import signature
from typing import Any
from ..optimizers._registry import OPTIMIZERS
from ..problems.binary import KnnFeatureSelectionProblem
from ._config import optimizer_params

# --- Funcs ---
def build_problem(cfg: dict[str, Any], X, Y) -> KnnFeatureSelectionProblem:
    # --- Documentation ---
    """[problem], [knn] and [cv] map one-to-one onto the problem's keyword
    arguments (the `knn_` / `cv_` prefixes are added here, not in the TOML)."""
    # --- Return ---
    return KnnFeatureSelectionProblem(
        X = X,
        Y = Y,
        **cfg["problem"],
        **{f"knn_{k}": v for k, v in cfg["knn"].items()},
        **{f"cv_{k}": v for k, v in cfg["cv"].items()},
    )

def build_optimizer(cfg: dict[str, Any], variant: str, problem):
    # --- Documentation ---
    """Instantiate the optimizer registered under `variant` for `problem`."""
    # --- Receiving HBA Instance ---
    cls = OPTIMIZERS.get(variant)
    # --- Input Validation ---
    if cls is None:
        raise ValueError(
            f"Unknown optimizer '{variant}'. Registered: {list(OPTIMIZERS)}")
    # --- Unpacking Parameters ---
    kwargs = dict(
        objective = problem.evaluate,
        dim = problem.dim,
        lb = problem.lb,
        ub = problem.ub,
        **optimizer_params(cfg, variant),
    )
    # --- Config Check (Signature Only; Errors Inside the Optimizer Stay Visible) ---
    try:
        signature(cls).bind(**kwargs)
    # --- If Parameters Doesn't Match the Optimizer Varients ---
    except TypeError as exc:
        raise ValueError(
            f"Invalid parameters for optimizer '{variant}': {exc}") from exc
    # --- Return ---
    return cls(**kwargs)

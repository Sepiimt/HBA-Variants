# --- Imports ---
import json
from pathlib import Path
from typing import Any, Literal
import numpy as np

# --- Data ---
def load_split(
        data_dir: str | Path, 
        split: Literal["train", "test"]
        ) -> tuple[np.ndarray, np.ndarray]:
    # --- Documentation ---
    """Load x_<split>.npy and y_<split>.npy from `data_dir`."""
    # --- Conversion To Path ---
    data_dir = Path(data_dir)
    # --- Path Specification ---
    x_path, y_path = data_dir / f"x_{split}.npy", data_dir / f"y_{split}.npy"
    # --- Input Validation ---
    missing = [p.name for p in (x_path, y_path) if not p.is_file()]
    # --- Reporting ---
    if missing:
        raise FileNotFoundError(f"{data_dir}: missing {missing}")
    # --- Return ---
    return np.load(x_path), np.load(y_path)

# --- Result Layout ---
def path_creator(
        results_dir: str | Path, 
        *,
        kind: str = None, 
        variant: str = None,
        ) -> Path:
    # --- Documentation ---
    """`<results_dir>/<kind>(optional)/<variant>(optional)/`, e.g. `optimizations/knn/hba`."""
    # --- Itertion ---
    for sub_dir in [kind, variant]:
        if sub_dir is not None:
           results_dir = Path(results_dir).joinpath(sub_dir)
    # --- Return ---
    return Path(results_dir)

# --- Optimization Results ---
def save_optimization(
        out_dir: Path,
        cfg: dict[str, Any],
        *,
        best_mask: np.ndarray,
        best_fitness: float,
        curve: np.ndarray,
        n_evals: int,
        eval_curve: np.ndarray | None = None,
        ) -> None:
    # --- Documentation ---
    """Plain arrays in `.npz` (no pickle) plus the config the run used."""
    # --- Evaluating Directory Existence ---
    out_dir.mkdir(parents=True, exist_ok=True)
    # --- Creating Save Format ---
    arrays = dict(
        best_mask = best_mask, 
        best_fitness = best_fitness,
        curve = curve, n_evals = n_evals)
    # --- Checking for Eval_Curve Value ---
    if eval_curve is not None:
        arrays["eval_curve"] = eval_curve
    # --- Saving Optimization Data ---
    np.savez_compressed(out_dir / "optimization.npz", **arrays)
    # --- Saving Config Json ---
    save_json(out_dir / "config_snapshot.json", cfg)

def load_optimization(out_dir: Path) -> dict[str, np.ndarray]:
    # --- Creating Appropriate Path ---
    path = out_dir / "optimization.npz"
    # --- File Existence Check ---
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run the optimization script for this variant first.")
    # --- Lodaing File ---
    with np.load(path) as data:
        # --- Return ---
        return {key: data[key] for key in data.files}

# --- JSON ---
def _json_default(obj: Any) -> Any:
    #> NEW: lets `json.dumps` handle numpy arrays / scalars (e.g. the confusion matrix) and Paths.
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

def save_json(path: Path | str, payload: dict) -> None:
    # --- Validating Folder Existance ---
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # --- Saving Json Data ---
    Path(path).write_text(json.dumps(payload, indent=2, default=_json_default))  #> NEW: default=

def save_txt(path: Path | str, payload: str) -> None:
    # --- Validating Folder Existance ---
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # --- Saving ---
    #> FIX: removed the leftover `json.dumps` write that was immediately overwritten, and the redundant `f.close()`.
    Path(path).write_text(payload)
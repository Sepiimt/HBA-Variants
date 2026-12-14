# --- Imports ---
import tomllib
from pathlib import Path
from typing import Any

# --- Constants ---
_REQUIRED_SECTIONS = ("paths", "problem", "knn", "cv", "optimizer")
_REQUIRED_PATHS = ("data_dir", "artifact_dir", "benchmark_dir")

# --- Funcs ---
def load_config(path: Path) -> dict[str, Any]:
    # --- Documentation ---
    """Read and structurally validate the experiment TOML (Python 3.11+)."""
    # --- Conversion To Path ---
    path = Path(path)
    # --- File Existence Check ---
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    # --- Opening Config File ---
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    # --- Structure Checks ---
    missing = [s for s in _REQUIRED_SECTIONS if s not in cfg]
    # --- Reporting ---
    if missing:
        raise KeyError(f"{path}: missing section(s) {missing}")
    # --- Checking for Path Parameters ---
    for key in _REQUIRED_PATHS:
        if not cfg["paths"].get(key):
            raise ValueError(f"{path}: [paths] {key} must be set")
    # --- Checking for Optimizer Parameters ---
    for key in ("common", "variants"):
        if key not in cfg["optimizer"]:
            raise KeyError(f"{path}: missing section [optimizer.{key}]")
    # --- Return ---
    return cfg

def resolve_variants(cfg: dict[str, Any], requested: str) -> list[str]:
    # --- Documentation ---
    """Turn the --variant flag into a list of configured variant keys."""
    # --- Getting All Variants ---
    configured = list(cfg["optimizer"]["variants"])
    # --- If all is Selected ---
    if requested == "all":
        return configured
    # --- Invalid Value ---
    if requested not in configured:
        raise ValueError(
            f"Variant '{requested}' is not configured. "
            f"Configured variants: {configured}")
    # --- Return ---
    return [requested]

def optimizer_params(cfg: dict[str, Any], variant: str) -> dict[str, Any]:
    # --- Documentation ---
    """Shared optimizer settings, overridden by the variant's own table."""
    # --- Return ---
    return {**cfg["optimizer"]["common"], **cfg["optimizer"]["variants"][variant]}

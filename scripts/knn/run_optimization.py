# --- Resolving Package Path ---
import sys
import os
from pathlib import Path
ROOT = Path(os.getcwd()).resolve().parents[0]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

# --- Imports ---
from datetime import datetime as dt
from hba.utils._builders import build_optimizer, build_problem
from hba.utils._cli import make_parser
from hba.utils._config import load_config, resolve_variants
from hba.utils._io import load_split, path_creator, save_optimization

# --- Constants ---
TASK = "knn"

# --- Funcs ---
def run_variant(cfg: dict, variant: str, x_train, y_train) -> None:
    # --- Time Logging ---
    ts = dt.now()
    # --- Building ---
    problem = build_problem(cfg, x_train, y_train)
    optimizer = build_optimizer(cfg, variant, problem)
    # --- Optimizing ---
    best_position, best_fitness, curve = optimizer.optimize()
    best_mask = problem.decode(best_position)
    # --- Saving ---
    save_optimization(
        path_creator(
            cfg["paths"]["artifact_dir"],
            kind="optimizations", 
            variant=variant),
        cfg,
        best_mask = best_mask,
        best_fitness = best_fitness,
        curve = curve,
        n_evals = optimizer.n_evals,
        eval_curve = getattr(optimizer, "eval_curve", None),
    )
    # --- Printing Info ---
    print(f"[{variant}] fitness {best_fitness:.4f} | "
          f"{int(best_mask.sum())}/{best_mask.size} features | "
          f"{optimizer.n_evals} evaluations | "
          f"time taken: {dt.now() - ts}")

def main() -> None:
    # --- Receiving ArgParse Inputs --- 
    args = make_parser(
        "Optimise a KNN feature subset with HBA variants."
        ).parse_args()
    # --- Lodaing Config Parameters ---
    cfg = load_config(args.config)
    # --- Determening Optimizer Selected Variant ---
    variants = resolve_variants(cfg, args.variant)
    # --- Receiving Data Proportion ---
    x_train, y_train = load_split(cfg["paths"]["data_dir"], "train")
    # --- Fitting All Optimizer Varients ---
    for variant in variants:
        run_variant(cfg, variant, x_train, y_train)

# --- Entry Point ---
if __name__ == "__main__":
    # --- Running Main Process ---
    try:
        main()
    # --- Catching Keyboard Interruption ---
    except KeyboardInterrupt:
        print("\n[!] Interrupted by user.")
        raise SystemExit(130)

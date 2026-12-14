# --- Resolving Package Path ---
import sys
import os
from pathlib import Path
ROOT = Path(os.getcwd()).resolve().parents[0]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

# --- Imports ---
from hba.evaluation import final_hba_model_evaluation, final_raw_model_evaluation
from hba.evaluation._evaluation import _EVAL_FUNCS
from hba.utils._builders import build_problem
from hba.utils._cli import make_parser
from hba.utils._config import load_config, resolve_variants
from hba.utils._io import load_optimization, load_split, path_creator, save_json, save_txt

# --- Constants ---
TASK = "knn"

# --- Funcs ---
def evaluate_variant(
        cfg: dict, 
        variant: str, 
        data: tuple, 
        raw_model_scores: dict,
        general_txt: str,
        ) -> None:
    # --- Unpacking Data ---
    x_train, y_train, x_test, y_test = data
    artifact_dir = cfg["paths"]["artifact_dir"]
    benchmark_dir = cfg["paths"]["benchmark_dir"]
    # --- Loading the Optimization Outcome ---
    best_mask = load_optimization(
        path_creator(
            artifact_dir, 
            kind="optimizations", 
            variant=variant))["best_mask"]
    # --- Evaluating on the Held-Out Test Set ---
    problem = build_problem(cfg, x_train, y_train)
    masked_model_scores: dict = final_hba_model_evaluation(
        problem, best_mask, x_train, y_train, x_test, y_test)
    # --- Printing Info ---
    variant_txt = variant_info(
        variant, raw_model_scores, masked_model_scores)
    # --- Saving Results ---
    save_json(
        path_creator(benchmark_dir, variant = variant) / "benchmark.json",
        {
            "raw_model_scores": raw_model_scores,
            "masked_model_scores": masked_model_scores
        }
    )
    save_txt(
        path_creator(benchmark_dir, variant = variant) / "benchmark.txt", 
        general_txt + variant_txt
    )

def general_info() -> str:
    # --- Building Text File ---
    general_txt = (
        f"Info Example:\n"
        f"\t\t--- [variant] ---\n"
        f"Specific Score: "
        f"Masked Model Score | "
        f"Raw Model Score \n"
        f"...\n\n"
    )
    # --- Print ---
    print(general_txt)
    # --- return ---
    return general_txt

def variant_info(
        variant: str, 
        raw_model_scores: dict, 
        masked_model_scores: dict
        ) -> str:
    # --- Building Text File ---
    variant_txt = f"\t\t--- [{variant}] ---\n"
    # --- Iterating Over Other Evaluations ---
    #> FIX: score dicts are keyed by the metric NAME (a string). This loop used the (name, func) tuple as key
    #     (KeyError), and `eval_func == "confusion_matrix"` compared a tuple with a string (never true).
    for eval_name in _EVAL_FUNCS:
        if eval_name == "confusion_matrix":
            variant_txt += (
                f"{eval_name}: \n"
                f"{masked_model_scores[eval_name]}"
                f"\n Vs \n"
                f"{raw_model_scores[eval_name]} \n"
            )
        else:
            variant_txt += (
                f"{eval_name}: "
                f"{masked_model_scores[eval_name]} | "
                f"{raw_model_scores[eval_name]} \n"
            )
    # --- Printing Info ---
    print(variant_txt)
    # --- Return ---
    return variant_txt

def evaluate_raw_model(cfg: dict, data: tuple) -> dict:
    # --- Unpacking Data ---
    x_train, y_train, x_test, y_test = data
    # --- Evaluating on the Held-Out Test Set ---
    problem = build_problem(cfg, x_train, y_train)
    raw_model_score: dict = final_raw_model_evaluation(
        problem, x_train, y_train, x_test, y_test
    )
    # --- Return ---
    return raw_model_score

def main() -> None:
    # --- Receiving ArgParse Inputs ---
    args = make_parser(
        "Evaluate optimised KNN feature subsets on the test set."
        ).parse_args()
    # --- Loading Config and Variants ---
    cfg = load_config(args.config)
    # --- Resolving Variants ---
    variants = resolve_variants(cfg, args.variant)
    # --- Loading Data ---
    data = (*load_split(cfg["paths"]["data_dir"], "train"),
            *load_split(cfg["paths"]["data_dir"], "test"))
    # --- Evaluating Raw Model ---
    raw_model_score = evaluate_raw_model(cfg, data)
    # --- Print General Info ---
    general_txt = general_info()
    # --- Evaluating All Variants ---
    for variant in variants:
        evaluate_variant(
            cfg, 
            variant, 
            data, 
            raw_model_score, 
            general_txt
        )

# --- Entry Point ---
if __name__ == "__main__":
    # --- Running Main Process ---
    try:
        main()
    # --- Catching Keyboard Interruption ---
    except KeyboardInterrupt:
        print("\n[!] Interrupted by user.")
        raise SystemExit(130)

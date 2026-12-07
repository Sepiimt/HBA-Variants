# --- Resolving Package Path ---
import sys
import os
from pathlib import Path
ROOT = Path(os.getcwd()).resolve().parents[0]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

# --- Imports ---
from hba.evaluation import final_hba_model_evaluation, final_raw_model_evaluation
from hba.utils.builders import build_problem
from hba.utils.cli import make_parser
from hba.utils.config import load_config, resolve_variants
from hba.utils.io import load_optimization, load_split, result_dir, save_json, save_txt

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
        result_dir(
            artifact_dir, 
            kind="optimizations", 
            variant=variant))["best_mask"]
    # --- Evaluating on the Held-Out Test Set ---
    problem = build_problem(cfg, x_train, y_train)
    masked_model_scores: dict = final_hba_model_evaluation(
        problem, best_mask, x_train, y_train, x_test, y_test)
    # --- Saving ---
    save_json(
        result_dir(
            artifact_dir, 
            kind="evaluations", 
            variant=variant) / "test_scores.json",
        {
            "masked_model_scores" : masked_model_scores,
            "raw_model_scores" : raw_model_scores
        })
    # --- Printing Info ---
    variant_txt = variant_info(
        variant, raw_model_scores, masked_model_scores)
    # --- Saving Results ---
    save_txt(
        result_dir(benchmark_dir, variant = variant) / "benchmark.txt", 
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
    variant_txt = (
        # --- Variant ---
        f"\t\t--- [{variant}] ---\n"
        # --- Accuracy ---
        f"Balanced Accuracy: "
        f"{masked_model_scores["balanced_accuracy"]} | "
        f"{raw_model_scores["balanced_accuracy"]} \n"
        # --- Precision ---
        f"Precision: "
        f"{masked_model_scores["precision"]} | "
        f"{raw_model_scores["precision"]} \n"
        # --- Recall ---
        f"Recall: "
        f"{masked_model_scores["recall"]} | "
        f"{raw_model_scores["recall"]} \n"
        # --- Brier Score ---
        f"Brier Score: "
        f"{masked_model_scores["brier_score"]} | "
        f"{raw_model_scores["brier_score"]} \n"
        # --- F1 Score ---
        f"F1 Score: "
        f"{masked_model_scores["f1"]} | "
        f"{raw_model_scores["f1"]} \n"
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

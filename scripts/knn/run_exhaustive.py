# --- Resolving Package Path ---
import sys
import os
from pathlib import Path
ROOT = Path(os.getcwd()).resolve().parents[0]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

# --- One Numeric Thread Per Process ---
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

# --- Imports ---
import argparse
import copy
import hashlib
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from multiprocessing import get_context
import numpy as np
from scipy import stats
from hba.experiments._runner import (
    EXHAUSTIVE_TEST_METRICS, atomic_write_json, 
    exhaustive_chunk, init_worker, load_json, time_chunk,
)
from hba.utils._builders import build_problem
from hba.utils._config import load_config
from hba.utils._io import load_split

# --- Constants ---
RESULTS_NAME = "exhaustive.json"
TOL = 1e-9

# --- Funcs ---
def _fingerprint(cfg: dict) -> str:
    # --- Only what the exhaustive result depends on: the objective (problem, KNN, CV), not the optimizers ---
    payload = {
        "problem": {k: v for k, v in cfg["problem"].items() if k not in ("max_evals", "budget_unit", "cache")},
        "knn": {k: v for k, v in cfg["knn"].items() if k != "n_jobs"},
        "cv": {k: v for k, v in cfg["cv"].items() if k != "n_jobs"},
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]

def _mask_string(m: int, dim: int) -> str:
    return "".join("1" if (m >> j) & 1 else "0" for j in range(dim))

def _summarise(masks: np.ndarray, fitness: np.ndarray, test: dict, dim: int, alpha: float) -> dict:
    # --- Sizes And The CV Balanced Accuracy Hidden In The Fitness: fitness = a(1-BA) + (1-a) k/D ---
    sizes = np.array([bin(int(m)).count("1") for m in masks])
    cv_ba = 1.0 - (fitness - (1.0 - alpha) * sizes / dim) / alpha
    best = float(fitness.min())
    optimal = np.flatnonzero(fitness <= best + TOL)
    test_ba = np.array(test["balanced_accuracy_score"])
    # --- Best Mask For Every Subset Size, And The (size, CV accuracy) Pareto Front ---
    by_size, front, running = [], [], -np.inf
    for k in range(1, dim + 1):
        idx = np.flatnonzero(sizes == k)
        i = idx[np.argmin(fitness[idx])]
        entry = {"k": k, "mask": _mask_string(int(masks[i]), dim), "fitness": float(fitness[i]),
                 "cv_balanced_accuracy": float(cv_ba[i]), "test_balanced_accuracy": float(test_ba[i])}
        by_size.append(entry)
        if cv_ba[i] > running + TOL:
            front.append(entry); running = cv_ba[i]
    # --- How Well Does CV Predict The Test Set Over The WHOLE Landscape? (analysis only: never used for selection) ---
    rho = stats.spearmanr(cv_ba, test_ba)
    first = int(optimal[0])
    return {
        "n_masks": int(masks.size),
        "optimum_fitness": best,
        "n_optimal_masks": int(optimal.size),
        "optimal_masks": [_mask_string(int(masks[i]), dim) for i in optimal[:20]],
        "optimal_test": {k: float(np.mean([test[k][i] for i in optimal])) for k in EXHAUSTIVE_TEST_METRICS},
        "n_distinct_fitness_values": int(np.unique(np.round(fitness, 12)).size),
        "share_within_0.001_of_optimum": float(np.mean(fitness <= best + 1e-3)),
        "by_size": by_size,
        "pareto_front": front,
        "cv_vs_test": {
            "spearman_cv_ba_vs_test_ba": float(rho.statistic),
            "test_ba_of_cv_optimum": float(test_ba[first]),
            "best_possible_test_ba_oracle": float(test_ba.max()),
            "share_of_masks_with_higher_test_ba_than_cv_optimum": float(np.mean(test_ba > test_ba[first] + TOL)),
        },
    }

def main() -> None:
    # --- Arguments ---
    parser = argparse.ArgumentParser(
        description="Evaluate EVERY feature subset (small D only): the true optimum of the fitness.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("config", type=Path, help="Path to the TOML configuration file")
    parser.add_argument("--workers", type=int, default=None, help="Worker processes (default: [multiseed] workers, else CPU count - 2)")
    parser.add_argument("--max-dim", type=int, default=16, help="Refuse above this many features (2^D - 1 masks)")
    parser.add_argument("--fresh", action="store_true", help="Recompute even if a matching result exists")
    args = parser.parse_args()
    cfg = load_config(args.config)
    # --- Data And Guard ---
    data_dir = cfg["paths"]["data_dir"]
    x_train, y_train = load_split(data_dir, "train")
    dim = x_train.shape[1]
    n_masks = 2 ** dim - 1
    if dim > args.max_dim:
        raise SystemExit(f"[!] D={dim} means {n_masks:,} subsets; refusing above --max-dim {args.max_dim}.")
    path = Path(cfg["paths"]["artifact_dir"]) / RESULTS_NAME
    fingerprint = _fingerprint(cfg)
    existing = load_json(path)
    if existing and existing["meta"]["fingerprint"] == fingerprint and not args.fresh:
        print(f"[exhaustive] {path} already matches these settings (use --fresh to recompute).")
        return
    # --- Time Estimate From A Few Real Evaluations ---
    workers = args.workers or int(cfg.get("multiseed", {}).get("workers", 0)) or max(1, (os.cpu_count() or 2) - 2)
    probe_cfg = copy.deepcopy(cfg); probe_cfg["knn"]["n_jobs"] = 1; probe_cfg["cv"]["n_jobs"] = 1
    probe_cfg["problem"].pop("max_evals", None); probe_cfg["problem"].pop("budget_unit", None)
    probe = build_problem(probe_cfg, x_train, y_train)
    rng = np.random.default_rng(0)
    start = time.perf_counter()
    for _ in range(3):
        probe.evaluate((rng.random(dim) < 0.5).astype(float))
    per_mask = (time.perf_counter() - start) / 3 * 1.3  # +30% for the held-out test scoring each mask also gets
    print(f"[exhaustive] D={dim}: {n_masks:,} masks | ~{per_mask * 1000:.0f} ms each | {workers} workers | "
          f"estimated {per_mask * n_masks / workers / 60:.1f} min")
    # --- Chunks (interleaved, so every chunk has a similar mix of subset sizes) ---
    all_masks = list(range(1, n_masks + 1))
    n_chunks = max(1, min(len(all_masks), workers * 8))
    tasks = [{"cfg": cfg, "masks": all_masks[i::n_chunks]} for i in range(n_chunks)]
    # --- Run ---
    started = time.time()
    fitness_by_mask: dict[int, float] = {}
    test_by_mask: dict[int, dict[str, float]] = {}
    done = 0
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                               initializer=init_worker, initargs=(str(data_dir),))
    try:
        futures = [pool.submit(exhaustive_chunk, t) for t in tasks]
        for fut in as_completed(futures):
            out = fut.result()
            for i, m in enumerate(out["masks"]):
                fitness_by_mask[m] = out["fitness"][i]
                test_by_mask[m] = {k: out["test"][k][i] for k in EXHAUSTIVE_TEST_METRICS}
            done += len(out["masks"])
            print(f"[exhaustive] {done:,}/{n_masks:,} masks | {time.time() - started:.0f}s")
    except KeyboardInterrupt:
        print("\n[!] Interrupted (nothing saved: an exhaustive result is only valid when complete).")
        procs = list((getattr(pool, "_processes", None) or {}).values())
        pool.shutdown(wait=False, cancel_futures=True)
        for proc in procs:
            proc.terminate()
        raise SystemExit(130)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    # --- Assemble In Mask Order ---
    masks = np.array(sorted(fitness_by_mask))
    fitness = np.array([fitness_by_mask[m] for m in masks])
    test = {k: [test_by_mask[m][k] for m in masks] for k in EXHAUSTIVE_TEST_METRICS}
    alpha = float(cfg["problem"].get("alpha", 0.99))
    result = {
        "schema": 1,
        "meta": {
            "dataset": Path(data_dir).resolve().name, "dim": dim, "alpha": alpha, "fingerprint": fingerprint,
            "bit_order": "mask integer m: bit j (m >> j & 1) is feature j; mask strings list features 0..D-1 left to right",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seconds": round(time.time() - started, 1), "workers": workers,
            "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count()},
        },
        "masks": masks.tolist(), "fitness": fitness.tolist(), "test": test,
        "summary": _summarise(masks, fitness, test, dim, alpha),
    }
    atomic_write_json(path, result)
    s = result["summary"]
    print(f"[exhaustive] optimum fitness {s['optimum_fitness']:.6f} | {s['n_optimal_masks']} optimal mask(s): {s['optimal_masks'][:3]} | "
          f"Spearman(CV, test) = {s['cv_vs_test']['spearman_cv_ba_vs_test_ba']:.3f}")
    print(f"[exhaustive] saved -> {path}")

# --- Entry Point ---
if __name__ == "__main__":
    main()

# --- Resolving Package Path ---
import sys
import os
from pathlib import Path
ROOT = Path(os.getcwd()).resolve().parents[0]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

# --- One Numeric Thread Per Process ---
#> The benchmark itself decides how much parallelism to add.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

# --- Imports ---
import argparse
import copy
import math
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import sklearn
from hba.experiments._runner import init_worker, time_chunk
from hba.utils._builders import build_problem
from hba.utils._config import load_config
from hba.utils._io import load_split

# --- Funcs ---
def _random_mask_ints(rng: np.random.Generator, dim: int, k: int, n: int) -> list[int]:
    # --- n random masks with exactly k features, as integers (bit j = feature j) ---
    out = []
    for _ in range(n):
        idx = rng.permutation(dim)[:k]
        out.append(int(sum(1 << int(j) for j in idx)))
    return out

def _problem(cfg: dict, x, y, *, cv_jobs: int, knn_jobs: int):
    c = copy.deepcopy(cfg)
    c["knn"]["n_jobs"], c["cv"]["n_jobs"] = knn_jobs, cv_jobs
    c["problem"].pop("max_evals", None); c["problem"].pop("budget_unit", None)
    c["problem"]["cache"] = False
    return build_problem(c, x, y)

def _time_masks(problem, masks: list[int]) -> float:
    start = time.perf_counter()
    for m in masks:
        problem.evaluate(np.array([(m >> j) & 1 for j in range(problem.dim)], dtype=float))
    return (time.perf_counter() - start) / len(masks)

def _worker_counts(cpu: int, cap: int) -> list[int]:
    base = [1, 2, 4, 6, 8, 12, 16, 20, 24, 32]
    return sorted({w for w in base if w <= min(cpu, cap)} | {min(cpu, cap)})

def _fmt(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.1f} min"

def main() -> None:
    # --- Arguments ---
    parser = argparse.ArgumentParser(
        description="Measure evaluation time, where parallelism helps, and project the cost of the full experiment.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("config", type=Path, help="Path to the TOML configuration file")
    parser.add_argument("--max-workers", type=int, default=32, help="Largest worker count to try")
    parser.add_argument("--reps", type=int, default=6, help="Masks timed per measurement (more = steadier, slower)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_dir = cfg["paths"]["data_dir"]
    x_train, y_train = load_split(data_dir, "train")
    n, dim = x_train.shape
    cpu = os.cpu_count() or 1
    rng = np.random.default_rng(0)
    print(f"[bench] {Path(data_dir).resolve().name}: {n} training samples, D={dim} | {platform.platform()} | "
          f"{cpu} logical CPUs | python {platform.python_version()} | sklearn {sklearn.__version__}")

    # --- 1) One Evaluation, Sequential: Time Against Subset Size ---
    print("\n[1] one evaluation (5-fold CV of the KNN pipeline), single process:")
    base = _problem(cfg, x_train, y_train, cv_jobs=1, knn_jobs=1)
    _time_masks(base, _random_mask_ints(rng, dim, max(1, dim // 2), 2))  # warm-up (imports, caches)
    per_eval = {}
    for frac in (0.25, 0.5, 0.75, 1.0):
        k = max(1, round(frac * dim))
        per_eval[k] = _time_masks(base, _random_mask_ints(rng, dim, k, args.reps))
        print(f"    k = {k:>2d} features: {per_eval[k] * 1000:8.1f} ms")
    t_eval = per_eval[max(1, round(0.5 * dim))]

    # --- 2) Parallelism INSIDE One Evaluation (folds / KNN threads) ---
    print("\n[2] parallelism inside one evaluation (same masks, k = D/2):")
    masks = _random_mask_ints(rng, dim, max(1, dim // 2), args.reps)
    folds = int(cfg["cv"]["n_splits"])
    ref = None
    for cv_jobs, knn_jobs in ((1, 1), (folds, 1), (1, 4), (folds, 2)):
        prob = _problem(cfg, x_train, y_train, cv_jobs=cv_jobs, knn_jobs=knn_jobs)
        _time_masks(prob, masks[:1])  # warm-up: starts the joblib worker pool, which must not be counted
        t = _time_masks(prob, masks)
        ref = ref or t
        print(f"    cv n_jobs={cv_jobs}, knn n_jobs={knn_jobs}: {t * 1000:8.1f} ms  (x{ref / t:.2f} vs sequential)")

    # --- 3) Parallelism ACROSS Independent Runs / Masks (one evaluation per process) ---
    print("\n[3] throughput with W worker processes, one evaluation each (what run_multiseed does):")
    per_task = 4
    throughput: dict[int, float] = {}
    for w in _worker_counts(cpu, args.max_workers):
        with ProcessPoolExecutor(max_workers=w, mp_context=get_context("spawn"),
                                 initializer=init_worker, initargs=(str(data_dir),)) as pool:
            warm = [{"cfg": cfg, "masks": _random_mask_ints(rng, dim, max(1, dim // 2), 1)} for _ in range(w)]
            list(pool.map(time_chunk, warm))  # every worker is up and has imported everything
            tasks = [{"cfg": cfg, "masks": _random_mask_ints(rng, dim, max(1, dim // 2), per_task)} for _ in range(w * 3)]
            start = time.perf_counter()
            list(pool.map(time_chunk, tasks))
            wall = time.perf_counter() - start
        throughput[w] = len(tasks) * per_task / wall
        print(f"    W = {w:>2d}: {throughput[w]:8.1f} evaluations/s  (x{throughput[w] / throughput[min(throughput)]:.2f} vs W={min(throughput)},"
              f" efficiency {throughput[w] / throughput[min(throughput)] / w * min(throughput):.0%})")
    best_rate = max(throughput.values())
    suggested = min(w for w, r in throughput.items() if r >= 0.95 * best_rate)
    print(f"    -> suggested [multiseed] workers = {suggested} (within 5% of the best throughput of {best_rate:.1f} evaluations/s)")

    # --- 4) Projection Of The Whole Experiment ---
    ms = cfg.get("multiseed", {})
    seeds = int(ms.get("seeds", 30))
    common = cfg["optimizer"]["common"]
    N, T = int(common["pop_size"]), int(common["max_iter"])
    budget = int(ms.get("budget", 0)) or N * (T + 1)
    M = 1
    while M < dim + 1:
        M *= 2
    sfs_cost = dim * (dim + 1) // 2
    # Native (Protocol B) cost per run. Costs of ODEHBA / IHBA are NOT fixed (they depend on the landscape), so those are bounds.
    native = {"hba": N * (T + 1), "alpha4": N * (T + 1), "dmhba": N * (T + 1), "random": N * (T + 1),
              "ehba": 2 * N * (T + 1), "ihba (upper bound)": 2 * N * (T + 1),
              "odehba (upper bound)": N * (M + 3) * T + N}
    calls_b = sum(native.values()) * seeds + sfs_cost
    calls_a = 7 * budget * seeds + min(sfs_cost, budget)
    print(f"\n[4] projected cost of run_multiseed ({seeds} seeds, A-budget {budget}, pop {N}, {T} iterations, k = D/2 timings):")
    print("    objective calls: B <= %s, A ~ %s" % (f"{calls_b:,}", f"{calls_a:,}"))
    print("    unique/calls   B (upper bound)   A       <- wall-clock at the best measured throughput; caching only lowers it")
    for ratio in (1.0, 0.5, 0.3):
        print(f"    {ratio:>11.1f}   {_fmt(calls_b * ratio / best_rate):>15s}   {_fmt(calls_a * ratio / best_rate):>6s}")
    print("    (your own B/A runs report the real unique/calls ratio; ODEHBA dominates B, its true cost is usually far below the bound)")
    print(f"    sequential single-process reference: {_fmt((calls_b + calls_a) * t_eval)} at {t_eval * 1000:.0f} ms/evaluation, no cache")

# --- Entry Point ---
if __name__ == "__main__":
    main()

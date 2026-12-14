# --- Imports ---
from __future__ import annotations
import copy
import hashlib
import json
import math
import os
import signal
import time
from pathlib import Path
from typing import Any
import numpy as np
from ..evaluation import final_hba_model_evaluation
from ..optimizers._registry import OPTIMIZERS
from ..problems.binary import BudgetExhausted
from ..utils._builders import build_optimizer, build_problem
from ..utils._config import optimizer_params
from ..utils._io import load_split

# --- Code Documentation ---
"""
Machinery shared by the multi-seed, exhaustive and benchmark scripts.

Everything that a worker PROCESS runs lives here, at module top level, \
    so it can be imported by name (required on Windows, where processes are spawned instead of forked).

"""

# --- Constants ---
SCHEMA = 1
#> Protocol A's per-variant iteration count may not exceed this multiple of the variant's own `max_iter` (safety net).
_MAX_ITER_CAP_FACTOR = 20
#> Test metrics kept for every point of the exhaustive search (the full set is kept for the optimizer runs).
EXHAUSTIVE_TEST_METRICS = (
    "accuracy_score", 
    "balanced_accuracy_score", 
    "f1_score", "matthews_corrcoef", 
    "roc_auc_score",
)
#> Worker State (one copy per worker process)
_DATA: dict[str, Any] = {}
_THREAD_LIMIT = None

# --- Helper Funcs ---
def mask_to_str(mask) -> str:
    # --- Return ---
    #> Compact, Readable Mask: One Character Per Feature
    return "".join("1" if b else "0" for b in np.asarray(mask, dtype=bool))

def str_to_mask(text: str) -> np.ndarray:
    # --- Return ---
    return np.fromiter((c == "1" for c in text), dtype=bool, count=len(text))

def _json_default(obj: Any) -> Any:
    # --- Numpy to Plain Python for Json ---
    if isinstance(obj, np.ndarray):
        # --- Return ---
        return obj.tolist()
    if isinstance(obj, np.generic):
        # --- Return ---
        return obj.item()
    if isinstance(obj, Path):
        # --- Return ---
        return str(obj)
    # --- Error ---
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

def load_json(path: Path | str) -> dict | None:
    # --- Ensuring Input Type ---
    path = Path(path)
    # --- Return ---
    return json.loads(path.read_text()) if path.is_file() else None

def atomic_write_json(path: Path | str, payload: dict) -> None:
    # --- Write-then-rename ---
    #> An interrupted run can never leave a half-written results file
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":"), default=_json_default))
    os.replace(tmp, path)

def config_fingerprint(cfg: dict[str, Any]) -> str:
    # --- Documentation ---
    """
    Hash of every setting that changes RESULTS. Excludes things that only change speed or how many seeds run
    (n_jobs, cache, workers, number of seeds, which protocols), so a run can be resumed or extended safely.
    """
    optimizer = copy.deepcopy(cfg["optimizer"])
    optimizer["common"].pop("seed", None)
    multiseed = {k: v for k, v in cfg.get("multiseed", {}).items()
                 if k not in ("seeds", "seed_start", "workers", "protocols")}
    payload = {
        "problem": {k: v for k, v in cfg["problem"].items() if k not in ("max_evals", "budget_unit", "cache")},
        "knn": {k: v for k, v in cfg["knn"].items() if k != "n_jobs"},
        "cv": {k: v for k, v in cfg["cv"].items() if k != "n_jobs"},
        "optimizer": optimizer,
        "multiseed": multiseed,
    }
    # --- Return ---
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]


# --- Protocol A ---
#> Iteration counts derived from Protocol B's measured cost
def derive_iterations(
        cfg: dict[str, Any], 
        variants: list[str], 
        runs_b: dict[str, list[dict]], 
        budget: int, 
        unit: str,
    ) -> tuple[dict[str, int | None], dict[str, str]]:
    # --- Documentation ---
    """
    How many iterations each variant gets in Protocol A so that its time-dependent schedule fits the budget.

    The cost of an iteration is NOT a constant for every variant (ODEHBA skips its orthogonal experiments for
    individuals identical to the best; IHBA's hybrid pass fires on stagnation), so it is MEASURED: mean cost per
    iteration over the variant's Protocol-B runs, then `T_A = floor(budget / cost_per_iteration)`.
    Returns ({variant: T_A or None}, {variant: how it was obtained}).
    """
    key = "calls" if unit == "calls" else "unique"
    iterations: dict[str, int | None] = {}
    source: dict[str, str] = {}
    for v in variants:
        # --- Fixed-Cost Variants (SFS) Have No Iteration Schedule ---
        if getattr(OPTIMIZERS[v], "fixed_cost", False):
            iterations[v], source[v] = None, "fixed cost (not iteration based)"
            continue
        t_b = int(optimizer_params(cfg, v)["max_iter"])
        recs = runs_b.get(v, [])
        if not recs:
            iterations[v], source[v] = t_b, "FALLBACK: no Protocol-B runs yet, used the configured max_iter"
            continue
        cost_per_iter = float(np.mean([r[key] for r in recs])) / t_b
        t_a = int(max(1, min(math.floor(budget / cost_per_iter), _MAX_ITER_CAP_FACTOR * t_b)))
        iterations[v] = t_a
        source[v] = f"measured {cost_per_iter:.1f} {key}/iteration over {len(recs)} Protocol-B runs"
    # --- Return ---
    return iterations, source

def protocol_params(
        cfg: dict[str, Any], 
        protocol: str, 
        variant: str, 
        iterations: dict[str, int | None] | None,
    ) -> dict[str, Any]:
    # --- Variant Parameters Overridden For This Protocol (B = none; A = derived iterations + explicit overrides) ---
    if protocol == "B":
        return {}
    params: dict[str, Any] = {}
    if iterations and iterations.get(variant) is not None:
        params["max_iter"] = int(iterations[variant])
    # --- Explicit Overrides In The Config Win ---
    params.update(cfg.get("multiseed", {}).get("protocol_a", {}).get("overrides", {}).get(variant, {}))
    # --- Return ---
    return params

# --- Worker Side ---
def init_worker(data_dir: str) -> None:
    """Pool initializer: one BLAS/OpenMP thread per worker, and the data loaded once per process."""
    global _THREAD_LIMIT
    # --- Ctrl-C is handled by the parent (it saves the results, then stops the workers) ---
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        from threadpoolctl import threadpool_limits
        _THREAD_LIMIT = threadpool_limits(limits=1)
    except Exception:  #> pragma: no cover - only affects speed, never results
        pass
    x_train, y_train = load_split(data_dir, "train")
    x_test, y_test = load_split(data_dir, "test")
    _DATA.update(x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)

def _improvements(trace) -> list[list]:
    # --- Best-So-Far Step Function: [[call_index (1-based), fitness], ...] at every improvement ---
    tr = np.asarray(trace, dtype=float)
    if tr.size == 0:
        return []
    keep = np.flatnonzero(np.r_[True, tr[1:] < tr[:-1]])
    return [[int(i) + 1, float(tr[i])] for i in keep]

def run_task(task: dict[str, Any]) -> dict[str, Any]:
    # --- Documentation ---
    """
    One optimizer run (one protocol x variant x seed). Returns a compact, JSON-ready record.
    """
    cfg = copy.deepcopy(task["cfg"])
    variant, seed = task["variant"], task["seed"]
    # --- One Process = One Task: Inner Parallelism Off ---
    cfg["knn"]["n_jobs"] = 1
    cfg["cv"]["n_jobs"] = 1
    # --- Budget (Protocol A) Or None (Protocol B) ---
    cfg["problem"].pop("max_evals", None)
    cfg["problem"].pop("budget_unit", None)
    if task["max_evals"] is not None:
        cfg["problem"]["max_evals"] = int(task["max_evals"])
        cfg["problem"]["budget_unit"] = task["budget_unit"]
    # --- Seed And Protocol-Specific Parameters ---
    cfg["optimizer"]["common"]["seed"] = seed
    cfg["optimizer"]["variants"][variant].update(task["params"])
    # --- Build ---
    x_train, y_train = _DATA["x_train"], _DATA["y_train"]
    problem = build_problem(cfg, x_train, y_train)
    optimizer = build_optimizer(cfg, variant, problem)
    # --- Optimize (Budget Exhaustion Ends The Run With The Best Mask Seen) ---
    start = time.perf_counter()
    truncated = False
    try:
        best_position, best_fitness, curve = optimizer.optimize()
        best_mask = problem.decode(best_position)
        iterations = int(len(curve))
    except BudgetExhausted:
        truncated = True
        best_mask, best_fitness = problem.best_mask.copy(), problem.best_fitness
        iterations = int((optimizer.convergence_curve > 0).sum())  # fitness is always > 0, unrun entries are 0
    seconds = time.perf_counter() - start
    # --- Held-Out Test Scores Of The Final Mask (computed once, never used for selection) ---
    test = final_hba_model_evaluation(
        problem, best_mask, x_train, y_train, _DATA["x_test"], _DATA["y_test"])
    # --- Record ---
    record = {
        "seed": seed,
        "mask": mask_to_str(best_mask),
        "n_sel": int(best_mask.sum()),
        "cv_fitness": float(best_fitness),
        "calls": int(problem.n_calls),
        "unique": int(problem.n_unique),
        "seconds": round(seconds, 3),
        "truncated": truncated,
        "iterations": iterations,
        "improvements": _improvements(problem.trace),
        "test": {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in test.items()},
    }
    # --- Return ---
    return {"protocol": task["protocol"], "variant": variant, "record": record}

def exhaustive_chunk(task: dict[str, Any]) -> dict[str, Any]:
    # --- Documentation ---
    """Evaluate a chunk of masks (given as integers, bit j = feature j): CV fitness + held-out test metrics."""
    cfg = copy.deepcopy(task["cfg"])
    cfg["knn"]["n_jobs"] = 1
    cfg["cv"]["n_jobs"] = 1
    cfg["problem"].pop("max_evals", None)
    cfg["problem"].pop("budget_unit", None)
    cfg["problem"]["cache"] = False  #> Every mask is distinct, a cache would only use memory
    x_train, y_train = _DATA["x_train"], _DATA["y_train"]
    problem = build_problem(cfg, x_train, y_train)
    dim = problem.dim
    fitness: list[float] = []
    test: dict[str, list[float]] = {k: [] for k in EXHAUSTIVE_TEST_METRICS}
    for m in task["masks"]:
        mask = np.array([(m >> j) & 1 for j in range(dim)], dtype=bool)
        fitness.append(float(problem.evaluate(mask.astype(float))))
        scores = final_hba_model_evaluation(
            problem, mask, x_train, y_train, _DATA["x_test"], _DATA["y_test"])
        for k in EXHAUSTIVE_TEST_METRICS:
            test[k].append(float(scores[k]))
    # --- Return ---
    return {"masks": task["masks"], "fitness": fitness, "test": test}

def time_chunk(task: dict[str, Any]) -> float:
    # --- Documentation ---
    """
    Seconds to evaluate the given masks (integers, bit j = feature j) one after another in this process.
    """
    cfg = copy.deepcopy(task["cfg"])
    cfg["knn"]["n_jobs"] = 1
    cfg["cv"]["n_jobs"] = 1
    cfg["problem"].pop("max_evals", None)
    cfg["problem"].pop("budget_unit", None)
    cfg["problem"]["cache"] = False  #> Time the real work, not dictionary look-ups
    problem = build_problem(cfg, _DATA["x_train"], _DATA["y_train"])
    start = time.perf_counter()
    for m in task["masks"]:
        problem.evaluate(np.array([(m >> j) & 1 for j in range(problem.dim)], dtype=float))
    # --- Return ---
    return time.perf_counter() - start

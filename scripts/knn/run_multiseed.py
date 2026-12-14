# --- Resolving Package Path ---
import sys
import os
from pathlib import Path
ROOT = Path(os.getcwd()).resolve().parents[0]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

# --- One Numeric Thread Per Process ---
#>  Parallelism comes from running many runs side by side.
for _var in (
    "OMP_NUM_THREADS", 
    "OPENBLAS_NUM_THREADS", 
    "MKL_NUM_THREADS"
    ):
    os.environ.setdefault(_var, "1")

# --- Imports ---
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from multiprocessing import get_context
import numpy as np
import sklearn
from hba.experiments._runner import (
    SCHEMA, atomic_write_json, config_fingerprint, 
    derive_iterations, init_worker, load_json, 
    protocol_params, run_task,
)
from hba.optimizers._registry import OPTIMIZERS
from hba.utils._cli import make_parser
from hba.utils._config import load_config, resolve_variants
from hba.utils._io import load_split

# --- Constants ---
RESULTS_NAME = "multiseed.json"
#> Rough relative cost of a run, ONLY used to start the expensive runs first (load balancing);
#     never affects results.
_COST_HINT = {
    "odehba": 50.0, 
    "ehba": 2.0, 
    "ihba": 1.5, 
    "sfs": 0.2
}
_SAVE_EVERY_SECONDS = 5.0

# --- Funcs ---
def _fixed_cost(variant: str) -> bool:
    # --- Deterministic baselines (SFS) run once, without seeds ---
    return bool(
        getattr(OPTIMIZERS[variant], 
                "fixed_cost", False))

def _new_results(
        cfg: dict, 
        dim: int, 
        n_train: int, 
        n_test: int, 
        budget: int, 
        unit: str
        ) -> dict:
    # --- Provenance Block: Enough To Reproduce Or Audit The Runs ---
    return {
        "schema": SCHEMA,
        "meta": {
            "dataset": Path(cfg["paths"]["data_dir"]).resolve().name,
            "dim": dim, "n_train": n_train, "n_test": n_test,
            "fingerprint": config_fingerprint(cfg),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__},
            "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count()},
            "config": {k: cfg[k] for k in ("problem", "knn", "cv", "optimizer", "multiseed") if k in cfg},
            "protocols": {
                "B": {"description": "every variant with its own configured settings, no budget cap"},
                "A": {"description": "equal budget: hard cap + per-variant iteration count derived from B's measured cost",
                      "budget": budget, "unit": unit, "iterations": {}, "iteration_source": {}},
            },
        },
        "runs": {"B": {}, "A": {}},
    }

def _plan_tasks(
        *args, **kwargs
        ) -> list[dict]:
    # --- Variables Unpack ---
    cfg, results = kwargs["cfg"], kwargs["results"]
    variants, seeds = kwargs["variants"], kwargs["seeds"]
    budget, unit = kwargs["budget"], kwargs["unit"]
    protocol, iterations = kwargs["protocol"], kwargs["iterations"]
    # --- What Still Has To Run (finished runs are skipped => resumable / extendable) ---
    done = {(v, r["seed"]) for v, recs in results["runs"].get(protocol, {}).items() for r in recs}
    cost = {v: (np.mean([r["seconds"] for r in results["runs"].get(protocol, {}).get(v, [])] or [0.0]) 
                or _COST_HINT.get(v, 1.0)) for v in variants}
    tasks = []
    for v in variants:
        params = protocol_params(cfg, protocol, v, iterations)
        for seed in ([None] if _fixed_cost(v) else seeds):
            if (v, seed) in done:
                continue
            tasks.append({
                "protocol": protocol, "variant": v, "seed": seed, "cfg": cfg, "params": params,
                "max_evals": budget if protocol == "A" else None, "budget_unit": unit,
            })
    tasks.sort(key=lambda t: -cost[t["variant"]])  #> Expensive first
    # --- Return ---
    return tasks

def _fmt_seconds(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"

def _argparse():
    # --- Receiving ArgParse Inputs ---
    parser = make_parser(
        "Run every variant over many seeds, under two protocols (A: equal budget, B: own settings).",
                            variant_default="all")
    # --- New Arg ---
    parser.add_argument("--protocol", choices=["A", "B", "both"], default="both",
                        help="Which protocol(s) to run. A needs B's results (they define A's iteration counts)")
    # --- New Arg ---
    #> NEW: lets a smoke test write to its own file, so it can never mix with (or overwrite) the real results.
    parser.add_argument("--out", type=Path, default=None,
                        help="Results file to use instead of <artifact_dir>/multiseed.json")
    # --- New Arg ---
    parser.add_argument("--seeds", type=int, default=None, 
                        help="Number of seeds (overrides [multiseed] seeds)")
    # --- New Arg ---
    parser.add_argument("--workers", type=int, default=None, 
                        help="Worker processes (overrides [multiseed] workers)")
    # --- New Arg ---
    parser.add_argument("--fresh", action="store_true", 
                        help="Discard existing results if the settings changed")
    # --- New Arg ---
    parser.add_argument("--dry-run", action="store_true", 
                        help="Print the plan and exit")
    # --- Return ---
    return parser.parse_args()

def _sbw(args, cfg,  ms):
    # --- Seeds, Budget, Workers ---
    n_seeds = args.seeds if args.seeds is not None else int(ms.get("seeds", 30))
    seeds = list(range(int(ms.get("seed_start", 0)), int(ms.get("seed_start", 0)) + n_seeds))
    common = cfg["optimizer"]["common"]
    budget = int(ms.get("budget", 0)) or int(common["pop_size"]) * (int(common["max_iter"]) + 1)
    unit = ms.get("budget_unit", "calls")
    # --- Validation ---
    if unit not in ("calls", "unique"):
        raise ValueError("[multiseed] budget_unit must be 'calls' or 'unique'")
    if unit == "unique" and not cfg["problem"].get("cache", True):
        raise ValueError("budget_unit = 'unique' needs [problem] cache = true")
    # --- Protocol ---
    protocols = ["B", "A"] if args.protocol == "both" else [args.protocol]
    # --- Validation ---
    if args.protocol == "both" and ms.get("protocols"):
        protocols = [p for p in ("B", "A") if p in ms["protocols"]]
    # --- Return ---
    return n_seeds, seeds, budget, unit, protocols

def _load_data(cfg):
    data_dir = cfg["paths"]["data_dir"]
    x_train, _ = load_split(data_dir, "train")
    x_test, _ = load_split(data_dir, "test")
    dim = x_train.shape[1]
    # --- Return ---
    return data_dir, x_train, x_test, dim

def _resume(args, cfg, x_train, x_test, budget, unit, dim):
    # --- Existing Results (Resume) ---
    #> NEW: `--out` overrides the default results file.
    path = args.out if args.out is not None else Path(cfg["paths"]["artifact_dir"]) / RESULTS_NAME
    results = load_json(path)
    if results is not None and results["meta"]["fingerprint"] != config_fingerprint(cfg):
        if not args.fresh:
            raise SystemExit(
                f"[!] {path} was produced with different settings (fingerprint mismatch).\n"
                f"    Re-run with --fresh to discard it, or restore the original config.")
        results = None
    if results is None:
        results = _new_results(cfg, dim, len(x_train), len(x_test), budget, unit)
    # --- Return ---
    return path, results 

def _header_det(**kwargs):
    workers = kwargs['args'].workers or int(kwargs['ms'].get("workers", 0)) or max(1, (os.cpu_count() or 2) - 2)
    print(
        f"[multiseed] dataset={kwargs['results']['meta']['dataset']} D={kwargs['dim']} | variants={kwargs['variants']}\n"
        f"            seeds={kwargs['n_seeds']} (stochastic variants) | protocols={kwargs['protocols']} | "
        f"A-budget={kwargs['budget']} {kwargs['unit']} | workers={workers}\n            results -> {kwargs['path']}")
    # --- Return ---
    return workers

def _run_protocol_a(**kwargs):
    # --- Variables Unpack ---
    cfg, results, workers = kwargs['cfg'], kwargs['results'], kwargs['workers']
    ms, variants, seeds = kwargs['ms'], kwargs['variants'], kwargs['seeds']
    budget, unit, args = kwargs['budget'], kwargs['unit'], kwargs['args']
    protocol, pool, data_dir = kwargs['protocol'], kwargs['pool'], kwargs['data_dir']
    path, started, last_save = kwargs['path'], kwargs['started'], kwargs['last_save']
    n_done, n_total, dim = kwargs['n_done'], kwargs['n_total'], kwargs['dim']
    # --- Iteration ---
    iterations = None
    if protocol == "A":
        meta_a = results["meta"]["protocols"]["A"]
        if not meta_a["iterations"]:
            iterations, source = derive_iterations(cfg, variants, results["runs"]["B"], budget, unit)
            explicit = ms.get("protocol_a", {}).get("overrides", {})
            bad = [v for v, s in source.items() if s.startswith("FALLBACK") and "max_iter" not in explicit.get(v, {})]
            if bad and not args.dry_run:
                raise SystemExit(f"[!] Protocol A needs Protocol-B runs for {bad} first "
                                    f"(they define the iteration count), or an explicit max_iter override.")
            if not args.dry_run:
                meta_a["iterations"], meta_a["iteration_source"] = iterations, source
        else:
            iterations = meta_a["iterations"]
        print("[A] iterations per variant (from B's cost):", 
                {v: t for v, t in (iterations or {}).items() if t is not None})
    tasks = _plan_tasks(
        cfg = cfg, results = results, protocol = protocol, 
        variants = variants, seeds = seeds, iterations = iterations, 
        budget = budget, unit = unit
    )
    print(f"[{protocol}] {len(tasks)} run(s) to do")
    if args.dry_run or not tasks:
        #> FIX: was a bare `return` -> `pool, n_done, n_total = ...` in main() crashed (TypeError) on --dry-run
        #     and whenever a protocol had nothing left to run (e.g. resuming a finished protocol).
        return pool, n_done, n_total
    # --- Pool (created once, reused by both phases) ---
    if pool is None:
        pool = ProcessPoolExecutor(
            max_workers=max(1, min(workers, len(tasks))), mp_context=get_context("spawn"),
            initializer=init_worker, initargs=(str(data_dir),))
    futures = [pool.submit(run_task, t) for t in tasks]
    n_total += len(tasks)
    for fut in as_completed(futures):
        try:
            out = fut.result()
        except Exception:
            print("[!] a run failed; progress is saved, fix the error and re-run to resume.")
            raise
        rec = out["record"]
        results["runs"][protocol].setdefault(out["variant"], []).append(rec)
        n_done += 1
        elapsed = time.time() - started
        eta = elapsed / n_done * (n_total - n_done)
        # --- Printing Details ---
        _body_det(
            protocol = protocol, out = out, 
            rec = rec, dim = dim, n_done = n_done, 
            n_total = n_total, elapsed = elapsed, eta = eta
        )
        # --- Time Based Saving ---
        if time.time() - last_save > _SAVE_EVERY_SECONDS:
            # --- Writing Json ---
            atomic_write_json(path, results); last_save = time.time()
    # --- Keep Records Ordered By Seed ---
    for recs in results["runs"][protocol].values():
        recs.sort(key=lambda r: (-1 if r["seed"] is None else r["seed"]))
    # --- Writing Json ---
    atomic_write_json(path, results); last_save = time.time()
    # --- Return ---
    return pool, n_done, n_total

def _interruption_handler(pool, path, results) -> None:
    #> Save What Finished, Stop The Workers, Exit
    print("\n[!] Interrupted: saving finished runs ...")
    # --- Writing Json ---
    atomic_write_json(path, results)
    # --- Shutting Processes ---
    if pool is not None:
        # --- The process table must be read BEFORE shutdown() (shutdown clears it) ---
        procs = list((getattr(pool, "_processes", None) or {}).values())
        pool.shutdown(wait=False, cancel_futures=True)
        for proc in procs:
            proc.terminate()
    # --- Raising System Call ---
    raise SystemExit(130)

def _body_det(**kwargs):
    # --- Unpacking Variables ---
    protocol, out = kwargs["protocol"], kwargs["out"]
    rec, dim = kwargs["rec"], kwargs["dim"]
    n_done, n_total = kwargs["n_done"], kwargs["n_total"]
    elapsed, eta = kwargs["elapsed"], kwargs["eta"]
    # --- Printing Details ---
    print(f"[{protocol}] {out['variant']:7s} seed {str(rec['seed']):>4s} | cv {rec['cv_fitness']:.4f} | "
            f"{rec['n_sel']}/{dim} feat | {rec['calls']} calls ({rec['unique']} unique)"
            f"{' [cut]' if rec['truncated'] else ''} | {rec['seconds']:.1f}s | "
            f"{n_done}/{n_total} | elapsed {_fmt_seconds(elapsed)} | rough ETA {_fmt_seconds(eta)}")

def _final_report(path, results, budget, unit) -> None:
    # --- Writing Json ---
    atomic_write_json(path, results)
    # --- Printing Details ---
    print(f"[multiseed] saved {sum(len(r) for p in results['runs'].values() for r in p.values())} runs -> {path}")
    for v, recs in results["runs"]["A"].items():
        if recs:
            used = np.mean([r["calls" if unit == "calls" else "unique"] for r in recs]) / budget
            cut = np.mean([r["truncated"] for r in recs])
            print(f"[A] {v:7s} used {used:5.0%} of the budget on average | {cut:4.0%} of runs cut by the cap")
    print("[multiseed] next: python knn/aggregate.py <config>")

def main() -> None:
    # --- Receiving ArgParse Inputs ---
    args = _argparse()
    # --- Loading Config ---
    cfg = load_config(args.config)
    # --- Config Validation ---
    if "multiseed" not in cfg:
        raise KeyError(f"{args.config}: missing [multiseed] section")
    ms = cfg["multiseed"]
    # --- Variants ---
    variants = resolve_variants(cfg, args.variant)
    # --- Seeds, Budget, Workers ---
    n_seeds, seeds, budget, unit, protocols = _sbw(args, cfg,  ms)
    # --- Data ---
    data_dir, x_train, x_test, dim = _load_data(cfg)
    # --- Existing Results (Resume) ---
    path, results = _resume(args, cfg, x_train, x_test, budget, unit, dim)
    # --- Header ---
    workers = _header_det(
        args = args, ms = ms, n_seeds = n_seeds, 
        budget = budget, unit = unit, dim = dim, 
        results = results, path = path, 
        protocols = protocols, variants = variants
    )
    # --- Phases ---
    pool: ProcessPoolExecutor | None = None
    started, last_save, n_done = time.time(), 0.0, 0
    n_total = 0
    try:
        for protocol in protocols:
            # --- Protocol A: Iteration Counts From B's Measured Cost (fixed once, reused when resuming) ---
            pool, n_done, n_total = _run_protocol_a(
                cfg = cfg, results = results, ms = ms, 
                workers = workers, variants = variants, 
                seeds = seeds, budget = budget, unit = unit, 
                protocol = protocol, args = args, pool = pool, 
                data_dir = data_dir, path = path, started = started, 
                last_save = last_save, n_done = n_done, n_total = n_total, 
                dim = dim
            )
    # --- Ctrl-C Handling ---
    except KeyboardInterrupt:
        _interruption_handler(pool, path, results)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    # --- Final Save + Budget Usage Report (Protocol A) ---
    if not args.dry_run:
        _final_report(path, results, budget, unit)

# --- Entry Point ---
if __name__ == "__main__":
    main()

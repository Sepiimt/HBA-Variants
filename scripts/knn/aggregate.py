# --- Resolving Package Path ---
import sys
import os
from pathlib import Path
ROOT = Path(os.getcwd()).resolve().parents[0]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

# --- Imports ---
import math
from itertools import combinations
import numpy as np
from scipy import stats
from hba.experiments._runner import atomic_write_json, load_json, str_to_mask
from hba.utils._cli import make_parser
from hba.utils._config import load_config

# --- Constants ---
(
    MULTISEED_NAME, 
    EXHAUSTIVE_NAME, 
    SUMMARY_NAME, 
    PLOT_NAME) = (
        "multiseed.json", 
        "exhaustive.json", 
        "summary.json", 
        "convergence.png"
)
TEST_METRICS = (
    "balanced_accuracy_score", 
    "accuracy_score", 
    "f1_score", 
    "roc_auc_score", 
    "matthews_corrcoef"
)
CHECKPOINTS = (0.10, 0.25, 0.50, 1.00)    #> fractions of the budget (A) / of each run's own length (B)
GRID_POINTS = 60                          #> points of the log-spaced convergence grid
ALPHA = 0.05                              #> significance level (after Holm correction)
TOL = 1e-9                                #> fitness equality tolerance (hitting the optimum / ties)

# --- Small Statistics Helper Funcs ---
def describe(x) -> dict:
    # --- Summary Of One Metric Over The Runs Of One Method ---
    x = np.asarray(x, dtype=float)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    # --- Return ---
    return {"n": int(x.size), "median": float(med), "q1": float(q1), "q3": float(q3), "mean": float(x.mean()),
            "std": float(x.std(ddof=1)) if x.size > 1 else 0.0, "min": float(x.min()), "max": float(x.max())}

def a12(x, y) -> float:
    # --- Vargha-Delaney A12: P(x < y) + 0.5 P(x == y). Feed negated values for "higher is better" metrics ---
    x, y = np.asarray(x, dtype=float)[:, None], np.asarray(y, dtype=float)[None, :]
    # --- Return ---
    return float(((x < y).sum() + 0.5 * (x == y).sum()) / (x.size * y.size))

def holm(p: list[float]) -> list[float]:
    # --- Holm step-down adjusted p-values ---
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    # --- Return ---
    return adjusted.tolist()

def mean_pairwise_jaccard(masks: np.ndarray) -> float | None:
    # --- Selection Stability: Average Jaccard Similarity Of The Selected Subsets Of Different Runs ---
    if len(masks) < 2:
        return None
    sims = [(a & b).sum() / max((a | b).sum(), 1) for a, b in combinations(masks, 2)]
    # --- Return ---
    return float(np.mean(sims))

def clean(obj):
    # --- JSON-safe: NaN/inf -> null, numpy -> python ---
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, np.generic):
        return clean(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    # --- Return ---
    return obj

# --- Convergence Helper Funcs ---
#> Runs store only the points where best-so-far improved: [[call_index, fitness], ...].
def step_values(improvements: list[list], grid: np.ndarray) -> np.ndarray:
    # --- Best-so-far fitness at each grid point ---
    #> A step function; stays flat after the last improvement.
    idx = np.array([i for i, _ in improvements])
    val = np.array([f for _, f in improvements])
    pos = np.searchsorted(idx, grid, side="right") - 1
    # --- Return ---
    return np.where(pos >= 0, val[np.clip(pos, 0, None)], np.nan)

def calls_to_reach(improvements: list[list], target: float) -> int | None:
    for i, f in improvements:
        if f <= target + TOL:
            # --- Return ---
            return int(i)
    # --- Return ---
    return None

# --- One Protocol ---
def summarise_protocol(
        protocol: str, meta: dict, 
        runs: dict[str, list[dict]], 
        target: float, 
        landscape: np.ndarray | None, 
        dim: int
        ) -> dict:
    methods = [m for m, r in runs.items() if r]
    budget, unit = meta["budget"] if protocol == "A" else None, meta.get("unit", "calls")
    out: dict = {"budget": budget, "unit": unit if protocol == "A" else None, "methods": {}}
    if protocol == "A":
        out["iterations"] = meta.get("iterations", {})
        out["iteration_source"] = meta.get("iteration_source", {})
    # --- Per-Method Statistics ---
    for m in methods:
        recs = runs[m]
        masks = np.array([str_to_mask(r["mask"]) for r in recs])
        cv = [r["cv_fitness"] for r in recs]
        entry = {
            "n_runs": len(recs),
            "cv_fitness": describe(cv),
            "gap_to_target": describe([c - target for c in cv]),
            "n_selected": describe([r["n_sel"] for r in recs]),
            "calls": describe([r["calls"] for r in recs]),
            "unique": describe([r["unique"] for r in recs]),
            "unique_ratio": float(np.mean([r["unique"] / r["calls"] for r in recs])),
            "seconds": describe([r["seconds"] for r in recs]),
            "iterations": describe([r["iterations"] for r in recs]),
            "truncated_fraction": float(np.mean([r["truncated"] for r in recs])),
            "test": {k: describe([r["test"][k] for r in recs]) for k in TEST_METRICS},
            "stability": {"mean_pairwise_jaccard": mean_pairwise_jaccard(masks),
                          "feature_frequency": masks.mean(0).round(4).tolist()},
        }
        if protocol == "A":
            used = [r["calls" if unit == "calls" else "unique"] / budget for r in recs]
            entry["budget_used"] = float(np.mean(used))
        # --- Time To Target ---
        reach = [calls_to_reach(r["improvements"], target) for r in recs]
        hit = [c for c in reach if c is not None]
        entry["target"] = {"success_rate": len(hit) / len(recs), 
                           "median_calls_when_reached": float(np.median(hit)) if hit else None}
        # --- Where The Runs Land In The Whole Landscape (needs the exhaustive search) ---
        if landscape is not None:
            ranks = [(landscape <= c + TOL).mean() for c in cv]
            entry["landscape_rank"] = describe(ranks)  # fraction of ALL masks that are at least as good; lower = better
        out["methods"][m] = entry
    # --- Statistical Tests Between Stochastic Methods (those with >= 3 runs) ---
    testable = [m for m in methods if len(runs[m]) >= 3]
    tests: dict = {}
    for name, getter, lower_better in (("cv_fitness", lambda r: r["cv_fitness"], True),
                                       ("test_balanced_accuracy", lambda r: r["test"]["balanced_accuracy_score"], False)):
        groups = {m: np.array([getter(r) for r in runs[m]]) for m in testable}
        if len(groups) < 2:
            continue
        try:
            kw = stats.kruskal(*groups.values())
            kruskal = {"statistic": float(kw.statistic), "p": float(kw.pvalue)}
        except ValueError:  # every value identical
            kruskal = {"statistic": 0.0, "p": 1.0}
        pairs, raw_p = [], []
        for a, b in combinations(groups, 2):
            try:
                p = float(stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided").pvalue)
            except ValueError:
                p = 1.0
            sign = 1 if lower_better else -1
            pairs.append({"a": a, "b": b, "a12_a_better": a12(sign * groups[a], sign * groups[b]),
                          "median_a": float(np.median(groups[a])), "median_b": float(np.median(groups[b]))})
            raw_p.append(p)
        for pair, p, ph in zip(pairs, raw_p, holm(raw_p)):
            pair.update({"p": p, "p_holm": ph, "significant": ph < ALPHA})
        tests[name] = {"lower_is_better": lower_better, "kruskal_wallis": kruskal, "pairwise_mann_whitney": pairs}
    out["tests"] = tests
    # --- Versus The Deterministic Baseline (SFS has one run, so it is compared by counting) ---
    if "sfs" in runs and runs["sfs"]:
        sfs_cv = runs["sfs"][0]["cv_fitness"]
        out["vs_sfs"] = {"sfs_cv_fitness": sfs_cv, "sfs_calls": runs["sfs"][0]["calls"], "methods": {
            m: {"better": float(np.mean([r["cv_fitness"] < sfs_cv - TOL for r in runs[m]])),
                "equal": float(np.mean([abs(r["cv_fitness"] - sfs_cv) <= TOL for r in runs[m]])),
                "worse": float(np.mean([r["cv_fitness"] > sfs_cv + TOL for r in runs[m]]))}
            for m in testable}}
    # --- Convergence (median and IQR of best-so-far fitness against objective calls) ---
    max_calls = budget if protocol == "A" else max(r["calls"] for m in methods for r in runs[m])
    grid = np.unique(np.round(np.geomspace(1, max(max_calls, 2), GRID_POINTS)).astype(int))
    conv = {"grid": grid.tolist(), "methods": {}, "checkpoints": {"fractions": list(CHECKPOINTS), "methods": {}}}
    for m in methods:
        curves = np.array([step_values(r["improvements"], grid) for r in runs[m]])
        q1, med, q3 = (np.nanpercentile(curves, q, axis=0) for q in (25, 50, 75))
        if protocol == "B":  # do not draw a method beyond the length of its longest run
            beyond = grid > max(r["calls"] for r in runs[m])
            med, q1, q3 = (np.where(beyond, np.nan, v) for v in (med, q1, q3))
        conv["methods"][m] = {"median": med.round(8), "q1": q1.round(8), "q3": q3.round(8)}
        # --- Fitness After A Fraction Of The Budget (A) / Of The Run's Own Length (B) ---
        cp = []
        for f in CHECKPOINTS:
            vals = [step_values(r["improvements"], np.array([max(1, math.ceil(f * (budget if protocol == "A" else r["calls"])))]))[0]
                    for r in runs[m]]
            cp.append(float(np.nanmedian(vals)))
        conv["checkpoints"]["methods"][m] = cp
    # --- Protocol A Only: Mean Gap To The Target Over The Whole Budget (area under the curve, on the log grid) ---
    if protocol == "A":
        for m in methods:
            gaps = [float(np.nanmean(step_values(r["improvements"], grid) - target)) for r in runs[m]]
            out["methods"][m]["mean_gap_over_budget"] = describe(gaps)
    out["convergence"] = conv
    return out

# --- Printing Func ---
def print_tables(dataset: str, summary: dict) -> None:
    ref = summary["reference"]
    print(f"\n=== {dataset} | target fitness {ref['target']:.6f} ({ref['source']}) ===")
    for protocol, block in summary["protocols"].items():
        title = "A: equal budget " + f"({block['budget']} {block['unit']})" if protocol == "A" else "B: each variant with its own settings"
        print(f"\n--- Protocol {title} ---")
        print("| method | runs | CV fitness med [IQR] | test BA med [IQR] | #feat | calls | unique | s | reach target |")
        print("|---|---|---|---|---|---|---|---|---|")
        for m, e in block["methods"].items():
            c, t = e["cv_fitness"], e["test"]["balanced_accuracy_score"]
            print(f"| {m} | {e['n_runs']} | {c['median']:.5f} [{c['q1']:.5f}-{c['q3']:.5f}] | "
                  f"{t['median']:.4f} [{t['q1']:.4f}-{t['q3']:.4f}] | {e['n_selected']['median']:.0f} | "
                  f"{e['calls']['median']:.0f} | {e['unique']['median']:.0f} | {e['seconds']['median']:.1f} | "
                  f"{e['target']['success_rate']:.0%} |")
        # --- Which Methods Beat Random Search (Holm-corrected) ---
        t = block["tests"].get("cv_fitness")
        if t and "random" in block["methods"]:
            wins = [p["a"] if p["b"] == "random" else p["b"] for p in t["pairwise_mann_whitney"] 
                    if "random" in (p["a"], p["b"]) and p["significant"]
                    and ((p["a"] == "random") == (p["a12_a_better"] < 0.5))]
            print(f"Significantly better CV fitness than random search (Holm p<{ALPHA}): {wins or 'none'}")

# --- Plot Func (Optional) ---
def make_plot(dataset: str, summary: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    protocols = summary["protocols"]
    fig, axes = plt.subplots(1, len(protocols), figsize=(7 * len(protocols), 4.8), squeeze=False)
    for ax, (protocol, block) in zip(axes[0], protocols.items()):
        grid = np.array(block["convergence"]["grid"])
        for m, c in block["convergence"]["methods"].items():
            med = np.array([np.nan if v is None else v for v in c["median"]])
            q1 = np.array([np.nan if v is None else v for v in c["q1"]])
            q3 = np.array([np.nan if v is None else v for v in c["q3"]])
            ax.plot(grid, med, label=m, linestyle="--" if m in ("random", "sfs") else "-")
            ax.fill_between(grid, q1, q3, alpha=0.15)
        ax.axhline(summary["reference"]["target"], color="k", linewidth=0.8, linestyle=":", label="target")
        ax.set_xscale("log"); ax.set_xlabel("objective calls"); ax.set_ylabel("best-so-far CV fitness (median, IQR band)")
        ax.set_title(f"{dataset} - Protocol {protocol}"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

# --- Main ---
def main() -> None:
    # --- Arguments ---
    parser = make_parser("Summarise multi-seed results: statistics, stability, convergence.", variant_default="all")
    parser.add_argument("--plot", action="store_true", help="Also write one convergence figure (needs matplotlib)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    artifact_dir, out_dir = Path(cfg["paths"]["artifact_dir"]), Path(cfg["paths"]["benchmark_dir"])
    # --- Inputs ---
    data = load_json(artifact_dir / MULTISEED_NAME)
    if data is None:
        raise SystemExit(f"[!] {artifact_dir / MULTISEED_NAME} not found. Run run_multiseed.py first.")
    meta, dim = data["meta"], data["meta"]["dim"]
    exhaustive = load_json(artifact_dir / EXHAUSTIVE_NAME)
    landscape = np.array(exhaustive["fitness"]) if exhaustive else None
    # --- Reference Target: The True Optimum If Known, Else The Best Fitness Any Run Found ---
    if exhaustive:
        target, source = float(np.min(landscape)), "exhaustive optimum"
    else:
        target = min(r["cv_fitness"] for p in data["runs"].values() for recs in p.values() for r in recs)
        source = "best found by any run (a reference, NOT a proven optimum)"
    # --- Protocols ---
    summary = {"dataset": meta["dataset"], "dim": dim, "fingerprint": meta["fingerprint"], 
               "reference": {"target": target, "source": source}, "protocols": {}}
    for protocol in ("B", "A"):
        runs = data["runs"].get(protocol, {})
        if not any(runs.values()):
            continue
        summary["protocols"][protocol] = summarise_protocol(protocol, meta["protocols"][protocol], runs, target, landscape, dim)
    if exhaustive:
        summary["exhaustive"] = exhaustive.get("summary")
    # --- Save + Print ---
    atomic_write_json(out_dir / SUMMARY_NAME, clean(summary))
    print_tables(meta["dataset"], summary)
    print(f"\nsaved -> {out_dir / SUMMARY_NAME}")
    if args.plot:
        make_plot(meta["dataset"], summary, out_dir / PLOT_NAME)
        print(f"saved -> {out_dir / PLOT_NAME}")

# --- Entry Point ---
if __name__ == "__main__":
    main()

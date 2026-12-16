# 9. Reproducibility

## 9.1 Repository layout

```text
configs/            cancer.toml · ionosphere.toml · telescope.toml   (one config per dataset)
data/raw/           original CSV files (UCI)
data/splits/<d>/    x_train.npy · x_test.npy · y_train.npy · y_test.npy
notebooks/          1. data_processing.ipynb · 2. training_&_evaluating.ipynb
scripts/knn/        run_optimization.py · run_multiseed.py · run_exhaustive.py · aggregate.py · bench_parallel.py · run_evaluation.py
src/hba/            optimizers/ · problems/binary/ · models/ · data/ · experiments/ · evaluation/ · utils/
artifacts/knn/<d>/  multiseed.json · exhaustive.json (telescope) · optimizations/<variant>/ (single-seed runs)
results/benchmarks/knn/<d>/   summary.json · convergence.png
```

## 9.2 Environment

Windows 11, Python 3.14.10, NumPy 2.5.4 and scikit-learn 1.9.1; the recorded machine has 16 logical CPUs. SciPy and Matplotlib are also used (Matplotlib for plots). Processes are started with the `spawn` method. The recorded environment is stored in the `meta` block of every `multiseed.json`. The repository `requirements.txt` lists NumPy, pandas, scikit-learn and typeguard, but not SciPy explicitly even though the aggregation and exhaustive-search scripts import it directly; SciPy is currently installed transitively through scikit-learn, and adding it as a direct requirement is recommended.

## 9.3 Regenerating the results

Commands are issued from the `notebooks/` directory, exactly as in `2. training_&_evaluating.ipynb`:

```text
python ../scripts/knn/bench_parallel.py  ../configs/telescope.toml        # optional: choose the worker count
python ../scripts/knn/run_exhaustive.py  ../configs/telescope.toml        # ground truth (D = 10 only)
python ../scripts/knn/run_multiseed.py   ../configs/<dataset>.toml        # protocols B then A, 30 seeds
python ../scripts/knn/aggregate.py       ../configs/<dataset>.toml --plot # summary.json + convergence.png
python ../scripts/knn/run_optimization.py ../configs/<dataset>.toml --variant all   # single-seed artifacts
```

`<dataset>` is `cancer`, `ionosphere` or `telescope`. `run_multiseed.py --seeds 2 --out …` produces a quick smoke test.

## 9.4 Cautions

* **Delete old results after any change to data or source code.** The stored fingerprint covers the configuration only; otherwise the runner resumes from stale records.
* Protocol A needs the Protocol-B results of the same file (they define its iteration counts).
* Results are deterministic given the seeds, the data split and the library versions; wall-clock times are not.

## 9.5 Data provenance

| Dataset | Source | Notes |
|---|---|---|
| Breast Cancer Wisconsin (Diagnostic) | UCI Machine Learning Repository | patient id and empty trailing column removed; diagnosis M = 1 |
| Ionosphere | UCI Machine Learning Repository | headerless file; class g = 1 |
| MAGIC Gamma Telescope | UCI Machine Learning Repository | class g (gamma) = 1 |

Splits are created once by `1. data_processing.ipynb` (75 / 25, shuffled, seed 42) and stored as NumPy arrays.

## 9.6 About the tables in this documentation

All numeric tables in [chapter 5](05-results/README.md) were generated programmatically from `summary.json` and `multiseed.json`; none were typed manually. The generator script is not part of the repository.

## 9.7 Known cosmetic issues

* The ODEHBA docstring states C = 6 (default 2.0 is used).
* A commented-out copy of the replaced EHBA formula remains in `ehba.py`.
* `multiseed_smoke.json` is a by-product of the smoke-test cell.

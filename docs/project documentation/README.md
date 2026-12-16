# HBA Variants — complete reviewed documentation

This package preserves **both documentation formats**: the consolidated research paper and Claude's modular, chapter-by-chapter documentation. It also includes the presentation outline, the proposed EHBA Equation 10 ablation plan, and the convergence figures required by the Markdown files.

## Start here

- [`HBA_Variants_Paper_Reviewed.md`](HBA_Variants_Paper_Reviewed.md) — consolidated technical paper and principal reference.
- [`docs/README.md`](docs/README.md) — index to the modular documentation. The modular set retains the individual algorithm pages and separate cancer, ionosphere and telescope result chapters.
- [`HBA_Variants_Presentation_Outline.md`](HBA_Variants_Presentation_Outline.md) — 11-slide, approximately 15-minute presentation outline.
- [`EHBA_Eq10_Ablation_Plan.md`](EHBA_Eq10_Ablation_Plan.md) — proposed experiment; it has **not** been run.

## Changes made while reconciling the two documentation sets

The modular chapters were retained rather than flattened or replaced. The following stale claims were corrected to match the project code and the reviewed paper:

1. The multi-seed runner uses 14 worker processes in the recorded run, but overrides KNN and CV `n_jobs` to 1 and limits native BLAS/OpenMP pools to one thread per worker. The TOML `knn.n_jobs = 10` value is not used by this execution path.
2. The telescope overview now states that **six of seven stochastic methods** have the exhaustive optimum as their median CV fitness; SFS also reaches it but is excluded from stochastic ranks.
3. The ODEHBA discussion now uses the corrected cancer dimensionality, D = 30 (not 31).
4. SFS's theoretical evaluation ceilings (465 / 595 / 55) are distinguished from the observed early-stopping counts (165 / 189 / 40).
5. IHBA is no longer labelled unverified. Its publisher-hosted article text and Algorithm 2 were re-audited; the remaining Eq. 13 and hybrid-block details are identified as implementation interpretations.
6. The actual notebook name, `2. training_&_evaluating.ipynb`, is used in the reproducibility instructions.
7. SciPy's direct imports are documented, along with its omission from the current `requirements.txt` and the recommendation to list it explicitly.

The standalone paper contains the corresponding expanded corrections and the detailed results narrative. The modular set remains useful for reading one topic at a time and preserves its full per-dataset tables.

## Items still requiring research or author input

- **EHBA Eq. 10 ablation:** proposed only; no result is claimed.
- **First-edit date:** not recoverable from the supplied repository snapshot.
- **SciPy requirement:** recommended repository change, not silently applied to the source project.
- **IHBA PDF:** the project repository does not bundle the PDF; this review used the publisher-hosted article text and Algorithm 2. The implementation choices that remain interpretive are disclosed in the IHBA chapter and the paper.
- **References:** a few bibliographic entries still use abbreviated author lists or explicitly request verification/completion before formal submission.

## Directory map

```text
HBA_Variants_Documentation_Complete/
├── HBA_Variants_Paper_Reviewed.md
├── HBA_Variants_Presentation_Outline.md
├── EHBA_Eq10_Ablation_Plan.md
├── README.md
├── figures/
│   ├── convergence-cancer.png
│   ├── convergence-ionosphere.png
│   └── convergence-telescope.png
└── docs/
    ├── README.md
    ├── 01-introduction.md
    ├── 02-problem-and-data.md
    ├── 03-algorithms/
    ├── 04-experimental-protocol.md
    ├── 05-results/
    ├── 06-discussion.md
    ├── 07-paper-flaws.md
    ├── 08-limitations.md
    ├── 09-reproducibility.md
    ├── references.md
    └── figures/
```

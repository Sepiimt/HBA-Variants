# Honey Badger Algorithm variants for KNN feature selection

**A comparison of six HBA variants — implementation, protocol and results**

*Original documentation draft: 14 December 2026 · Source-audited revision: 16 December 2026 · `Final_Fixed_HBA` project*

## Abstract

The Honey Badger Algorithm (HBA) is a recent swarm metaheuristic with many published improvements, usually benchmarked on continuous test functions with iteration-matched budgets. This project implements **six HBA variants from scratch** (HBA itself, α4CycρHBA, EHBA, IHBA, ODEHBA, DM-HBA — each representing a different line of improvement) and compares them on a practical task: **wrapper feature selection for a k-nearest-neighbour classifier** on three UCI datasets (30, 34 and 10 features). Every variant is run for 30 seeds under two protocols: its own natural configuration (Protocol B) and an **equal budget of objective calls** (Protocol A). Stratified random search and sequential forward selection (SFS) serve as baselines, and on the 10-feature dataset an exhaustive search provides the global optimum as ground truth. We report search quality, cost (calls, unique evaluations, time), stability of the selected subsets and held-out test performance, and we document where the source papers are ambiguous or wrong and how each ambiguity was resolved.

## Headline findings

* **EHBA and ODEHBA find the best subsets** (lowest cross-validation error) and keep their lead under an equal budget; they reach the exhaustive optimum on the small dataset in every run.
* **IHBA's gain over HBA vanishes at equal budget**; **DM-HBA** is excellent on one dataset and among the worst on another; **α4CycρHBA** is no better than random search.
* **Cost** depends strongly on what is counted: ODEHBA needs 3.3–4.1× HBA's objective calls but a smaller multiple of distinct evaluations.
* **Better search does not mean better test accuracy**: held-out differences between variants are mostly within noise; a cheap SFS run is competitive on the test set.
* Several published equations are **defective or ambiguous** (e.g. EHBA's dynamic opposite learning formula is a no-op on [0, 1] bounds); they are catalogued in [chapter 7](07-paper-flaws.md).

## How to read this documentation

| # | Chapter | Content |
|---|---|---|
| 1 | [Introduction](01-introduction.md) | Motivation, the six variants, research questions, scope |
| 2 | [Problem and data](02-problem-and-data.md) | Feature-selection formulation, fitness, classifier, datasets, splits |
| 3 | [Algorithms](03-algorithms/README.md) | Common conventions + one page per variant (equations, parameters, cost, deviations from the paper) |
| 4 | [Experimental protocol](04-experimental-protocol.md) | Seeds, Protocols A/B, metrics, statistics, exhaustive-search validation |
| 5 | [Results](05-results/README.md) | Overview plus [cancer](05-results/cancer.md), [ionosphere](05-results/ionosphere.md), [telescope](05-results/telescope.md) |
| 6 | [Discussion](06-discussion.md) | Per-variant evaluation of results, cost and benefits |
| 7 | [Flaws and ambiguities in the source papers](07-paper-flaws.md) | What was wrong/unclear and the resolution status of each item |
| 8 | [Limitations](08-limitations.md) | Threats to validity of this study |
| 9 | [Reproducibility](09-reproducibility.md) | Layout, commands, environment, data provenance |
| — | [References](references.md) | |

## Conventions

* *CV fitness*: the objective being minimised (§2.2 of chapter 2): a weighted sum of 5-fold cross-validated balanced error and the fraction of selected features. Lower is better.
* *Calls* are objective-function requests (cache hits included); *unique* counts distinct feature subsets.
* Variant names: **HBA**, **α4CycρHBA** (code name `alpha4`), **EHBA**, **IHBA**, **ODEHBA**, **DM-HBA** (`dmhba`), **Random**, **SFS**.
* Every table of results is generated from the stored `summary.json` files; none is typed by hand.
* This modular documentation is provided alongside the consolidated [reviewed research paper](../HBA_Variants_Paper_Reviewed.md) at the package root.

# 1. Introduction

## 1.1 Motivation

Wrapper feature selection searches the space of 2^D − 1 non-empty feature subsets for the one that a given classifier handles best. Because evaluating a subset means training and cross-validating a model, the search is dominated by the cost of the objective function. Population metaheuristics are a natural fit, and the Honey Badger Algorithm (HBA; Hashim et al., 2022) has attracted many "improved" variants. Those papers are typically validated on continuous benchmark suites (CEC functions) with **iteration-matched** comparisons: every algorithm runs for the same number of iterations, even when one of them evaluates the objective two or ten times per iteration. Whether such variants help on a real, expensive, discrete problem — and at what price in objective evaluations — is rarely examined.

## 1.2 The honey badger algorithm in brief

HBA keeps a population of *N* candidate positions and the best position found so far (the *prey*). In each iteration a badger either **digs** (probability ½; a cardioid-shaped move scaled by the smell *intensity* I) or follows the **honey guide** (a straight move towards the prey), with a *density factor* α = C·exp(−t/T) that shrinks the step over time and a direction flag F = ±1. Typical constants are β = 6 and C = 2. The equations are given in [chapter 3](03-algorithms/hba.md).

## 1.3 The six variants studied

The variants were chosen to represent different *lines of improvement* rather than six versions of the same idea:

| Variant | Source | Line of improvement | Main ingredients |
|---|---|---|---|
| **HBA** | Hashim et al., 2022 | baseline | digging + honey phases |
| **α4CycρHBA** | Zhang et al., *Artif. Intell. Rev.* 2024 | *search-trajectory modification* | new logarithmic density factor α4; cycloid spiral replaces the random cardioid term |
| **EHBA** | Huang & Hu, *Biomimetics* 2024 | *multi-strategy hybridisation* | dynamic opposite-learning initialisation, differential mutation, quantum local search, dynamic Laplace crossover |
| **IHBA** | He, Chang & Chen, *Processes* 2025 | *conditional hybrid search* | cubic chaotic initialisation, perturbation (random-individual guidance), elite tangent search and differential mutation when the search stagnates |
| **ODEHBA** | Huang et al., *Alexandria Eng. J.* 2024 | *opposition/orthogonal learning + DE* | orthogonal-experiment and Lévy-opposition learning, differential evolution, equilibrium pool of guides |
| **DM-HBA** | Yasear, *J. Comput. Des. Eng.* 2026 | *dynamic parameters and population guidance* | population-mean guidance in the digging phase, time-varying β |

Two baselines complete the study: **stratified random search** and **sequential forward selection (SFS)**.

> **A note on names.** "IHBA" is used by several unrelated papers (the DM-HBA paper compares against a different "IHBA", Ye et al., 2023). In this documentation IHBA always means the elite-tangent-search/differential-mutation algorithm of He, Chang & Chen (2025).

## 1.4 Research questions

1. **Search quality.** Which variants find feature subsets with lower cross-validated error, and is the difference statistically reliable?
2. **Cost.** What does each variant cost in objective calls, distinct evaluations and time — and do the quality differences survive when all variants get the **same number of calls**?
3. **Stability.** How consistent are the selected subsets across independent runs?
4. **Generalisation.** Does a better search score translate to better accuracy on held-out data?
5. **Reproducibility of the sources.** How complete and correct are the published descriptions, and how sensitive are the conclusions to the choices needed to fill the gaps?

## 1.5 Scope and contributions

* From-scratch Python implementations of all six variants behind one interface, with explicit documentation of every deviation from the source papers ([chapter 3](03-algorithms/README.md), [chapter 7](07-paper-flaws.md)).
* A two-protocol benchmark (own settings vs equal budget) on three datasets with 30 seeds per stochastic method.
* An exhaustive-search ground truth on the 10-feature dataset, used as an example of validating a metaheuristic against the true optimum.
* **Out of scope:** continuous benchmark functions, hyper-parameter tuning, other classifiers, multi-objective formulations and component-level ablations (the limitations chapter lists what that implies).

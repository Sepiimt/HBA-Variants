# Results overview

Three datasets, eight methods (six HBA variants + two baselines), 30 independent seeds per stochastic method, two budget protocols (see [chapter 4](../04-experimental-protocol.md)). Detailed tables: [cancer](cancer.md) · [ionosphere](ionosphere.md) · [telescope](telescope.md).

## 1. Ranking by median CV fitness (7 stochastic methods; 1 = best, ties share the average rank)

**Protocol B** (each variant with its own settings):

| Variant | Cancer | Ionosphere | Telescope | Mean rank |
|---|---:|---:|---:|---:|
| EHBA | 1 | 1 | 3.5 | 1.83 |
| ODEHBA | 2 | 2 | 3.5 | 2.50 |
| IHBA | 4 | 3 | 3.5 | 3.50 |
| HBA | 5 | 4 | 3.5 | 4.17 |
| DM-HBA | 3 | 6 | 3.5 | 4.17 |
| Random | 7 | 5 | 3.5 | 5.17 |
| α4CycρHBA | 6 | 7 | 7 | 6.67 |

**Protocol A** (equal budget of 3 030 objective calls):

| Variant | Cancer | Ionosphere | Telescope | Mean rank |
|---|---:|---:|---:|---:|
| EHBA | 2 | 1 | 3.5 | 2.17 |
| ODEHBA | 3 | 2 | 3.5 | 2.83 |
| DM-HBA | 1 | 6 | 3.5 | 3.50 |
| HBA | 5 | 3 | 3.5 | 3.83 |
| IHBA | 4 | 4 | 3.5 | 3.83 |
| Random | 7 | 5 | 3.5 | 5.17 |
| α4CycρHBA | 6 | 7 | 7 | 6.67 |

SFS is a single deterministic run and is excluded from ranks; where it appears below it is compared directly. On telescope, six of the seven stochastic methods have the exhaustive optimum as their median CV fitness; α4CycρHBA is the exception. SFS also reaches the optimum in its single deterministic run but is excluded from stochastic ranks. This compresses rank differences there.

## 2. Cost relative to HBA (range over the three datasets, Protocol B)

| Variant | Calls (× HBA) | Unique masks (× HBA) | Time (× HBA) |
|---|---:|---:|---:|
| HBA | 1.0–1.0 | 1.0–1.0 | 1.0–1.0 |
| α4CycρHBA | 1.0–1.0 | 0.4–0.7 | 0.4–0.7 |
| EHBA | 2.0–2.0 | 1.7–2.8 | 2.0–2.8 |
| IHBA | 1.8–1.9 | 3.0–3.4 | 3.0–3.5 |
| ODEHBA | 3.3–4.1 | 1.8–3.9 | 2.1–3.8 |
| DM-HBA | 1.0–1.0 | 0.9–1.0 | 1.0–1.2 |
| Random | 1.0–1.0 | 5.3–7.1 | 4.9–8.0 |

*Calls* count every evaluation request including cache hits; *unique masks* count distinct feature subsets actually evaluated; *time* is wall-clock per run. The recorded multi-seed execution used 14 worker processes on a 16-logical-CPU machine, with KNN/CV `n_jobs = 1` and native thread pools limited to one thread per worker. Timings remain machine-, scheduling- and cache-dependent.

## 3. Main observations

1. **EHBA and ODEHBA are the strongest variants in search quality** on both non-trivial datasets (cancer: ranks 1 and 2; ionosphere: ranks 1 and 2) and match the exhaustive optimum on telescope. Their lead persists under an equal budget of 3 030 calls, so it is not only a consequence of doing more evaluations per iteration.
2. **IHBA's advantage over HBA is a budget effect.** It beats HBA at its natural cost (≈ 1.8× calls) but ties or loses at equal cost (cancer 0.02986 vs 0.02993; ionosphere 0.10632 vs 0.10339).
3. **DM-HBA is dataset-dependent.** It ties ODEHBA on cancer at one third of the calls, but is among the two worst on ionosphere. **α4CycρHBA is the weakest variant** everywhere: indistinguishable from random search on cancer, significantly worse than random on ionosphere, and the least reliable on telescope (27 % of runs find the optimum). Its density-factor schedule decays fast (≈ 0.22 at mid-run against 1.2 for HBA, [chapter 3](../03-algorithms/alpha4cycrhohba.md)), which is the most plausible reason, but this was not isolated experimentally.
4. **Cost differs sharply between "calls" and real compute.** ODEHBA costs 3.3–4.1× HBA's calls but 1.8–3.9× its unique evaluations (cancer 2.4×, ionosphere 3.9×, telescope 1.8×), because 84–98 % of its calls are repeated masks (cache hits). Calls therefore overstate its real compute on the small search spaces and much less so on ionosphere.
5. **A cheap classical baseline is competitive.** SFS needs 40–189 calls (1–6 % of a 3 030-call budget), finds the telescope optimum, and has the best test balanced accuracy on ionosphere (0.8906); on cancer it has the worst CV fitness of all methods and a test balanced accuracy (0.957) just below the metaheuristic range (0.961–0.965). Being a single deterministic run, it cannot be tested statistically.
6. **Search quality hardly transfers to the test set.** Test balanced accuracy is statistically indistinguishable across variants on cancer and (after multiple-comparison correction) ionosphere; only telescope separates them, and only because weaker variants sometimes miss the optimum.

## 4. What the evidence does not support

* No claim of a universal winner: results come from three small datasets, one classifier and one fitness definition.
* No claim about *why* a variant wins; component-level ablations were not run (the EHBA opposite-learning fix, for instance, was applied together with the data fixes, so its individual effect is not isolated).
* The test-set differences on ionosphere and cancer are within the noise of 88- and 143-sample test sets.

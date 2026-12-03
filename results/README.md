# Numerical evidence

| Record | Contents |
| --- | --- |
| `conservative_readouts/splits.npz` | Original zero-based rMD17 frame indices. Four development partitions each contain 900 training and 100 validation indices. Partitions share the test frames for a given molecule and comparison. The primary and expanded test sets are disjoint. |
| `conservative_readouts/fits/*.json` | Molecule-specific coefficients, intercepts, selected ridge penalties and counts for each arm and partition. |
| `conservative_readouts/scores.json` | Primary and expanded scores. The primary arms are the count control (`lower_720`) and quadrupole replacement (`independent`). The larger arms are `radial_quadrupole` and `octupole`. Aggregate primary means give equal weight to each molecule and partition. |
| `measurements/` | Confirmation summaries, molecular dynamics, historical angular and neural controls, optimality checks, compact-head checks and hardware measurements accompanying the fitted readouts. |
| `molecular_runs/` | Per-run training, selection, conditioning, confirmation, timing and verification records. Original identifiers link individual records with the aggregate measurements. |
| `diagnostics/` | The within-study Clifford reference for the unrounded abstract comparison, coupling identities, direct-force trajectories, explicit-angle controls, architecture comparisons, transfer and long-training diagnostics. |
| `benchmarks/` | Historical rMD17, OC20 and OC22 measurements, external published comparators, ablations, larger-model evaluations, memory and wall-clock measurements. External-model accuracy in `published_comparison.json` comes from the published CliffordIP benchmark. `rmd17_multiseed.json` retains the separately cited larger-model reference. Timing and memory are measured locally. |

The molecular records use kcal/mol and kcal/mol/Å. Historical benchmark records carry their original units. Weak-force cosine uses reference norm below 1 kcal/mol/Å. An absent weak-force score indicates zero qualifying observations. Historical direct-force and later conservative experiments have distinct frame selections.

The [index](index.json) locates records and their associated code. The [manifest](manifest.json) records SHA-256 for every other file in this directory. Run `python3 experiments/verify_results.py` from the project root to check the full inventory.

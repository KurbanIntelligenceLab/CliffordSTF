# Numerical evidence

| Record | Contents |
| --- | --- |
| `conservative_readouts/splits.npz` | Original zero-based rMD17 frame indices. Four development partitions each contain 900 training and 100 validation indices. Partitions share the test frames for a given molecule and comparison. The primary and expanded test sets are disjoint. |
| `conservative_readouts/fits/*.json` | Molecule-specific coefficients, intercepts, selected ridge penalties and counts for each arm and partition. |
| `conservative_readouts/scores.json` | Primary and expanded scores. The primary arms are the count control (`lower_720`) and quadrupole replacement (`independent`). The larger arms are `radial_quadrupole` and `octupole`. Aggregate primary means give equal weight to each molecule and partition. |
| `measurements/` | Confirmation summaries, molecular dynamics, edge-tensor wiring controls, compact-head checks and hardware measurements accompanying the fitted readouts. |
| `diagnostics/` | Coupling identities, direct-force trajectories, explicit-angle controls, architecture comparisons, transfer and long-training diagnostics. |
| `benchmarks/` | CliffordSTF rMD17, OC20 and OC22 accuracy, ablations, larger-model evaluations, memory and wall-clock measurements. The external comparison tables are available in the cited papers. |

All rMD17 energy errors use kcal/mol and Cartesian force errors use kcal/mol/Å, including the original neural benchmarks, ablations and later molecular experiments. OC20 and OC22 energy and force errors use eV and eV/Å. Force cosine is dimensionless. For compact presentation, values may be divided by 1,000 and explicitly labeled in units of 10³ kcal/mol or 10³ kcal/mol/Å; the JSON records retain native units.

The rMD17 loader and evaluator preserve the native dataset scale; there is no kcal-to-eV conversion or target standardization in the original benchmark path. Earlier summaries incorrectly labeled native values as meV and divided some values by 1000 when reporting them as eV. The corrected summaries are calculated from the unchanged records in `benchmarks/source_results.json`.

In `cliffordstf_accuracy.json`, per-molecule standard deviations use the population convention across four seeds; aggregate standard deviations average those per-molecule values. The ablation summary instead reports the sample standard deviation of six seed-level molecule averages.

Weak-force cosine uses reference norm below 1 kcal/mol/Å. An absent weak-force score indicates zero qualifying observations. Historical direct-force and later conservative experiments have distinct frame selections.

The [rotation, reflection and dynamics record](diagnostics/direct_force_dynamics.json) contains the 24 checkpoints in SI Section S3: ethanol and aspirin, four training seeds, and three models (strict lower-order CliffordIP, `l1`; edge-only, `edge`; full CliffordSTF, `full`). Each `symmetry` entry reports the maximum absolute energy residual (kcal/mol) and force-component residual (kcal/mol/Å), in that order, over eight held-out structures and four axes per rotation angle or four reflection planes. Rotation angles are in degrees and `mirror` denotes reflection. The seed-1 strict lower-order and full-model records also contain the trajectories used in SI Section S13. The [evaluation script](../experiments/molecular/direct_force_dynamics.py) implements the transformations and runs the edge-only and full models with external checkpoints.

The [paired benchmark statistics](diagnostics/paired_benchmark_statistics.json) give the four paired seed differences and pointwise intervals for each molecule in SI Table S2 (`primary`). The `catalysis` block gives the matched strict lower-order and full-STF means for both arms of Table S7.

For SI Tables S4 and S5, the [force diagnostics](diagnostics/force_direction_diagnostics.json) give the direct-to-gradient discrepancy, gradient-force error, and results by force magnitude, element and atom index. The [checkpoint scores](diagnostics/direct_force_checkpoint_scores.json) give the direct prediction errors. Both files cover two molecules, four seeds and three architectures. The [transfer and weak-force records](diagnostics/cross_molecule_transfer.json) give the cross-molecule predictions in S6 and the separate weak-force sample in S7. Same-molecule entries describe the weak-force sample; cross-molecule entries describe the target test set.

The [architecture comparison records](diagnostics/architecture_comparison_scores.json) contain strict lower-order, edge-only and full-model runs for the short ten-molecule screen and the longer two-molecule comparison. The [index](index.json) locates records and their associated code. The [manifest](manifest.json) records SHA-256 for every other file in this directory. Run `python3 experiments/verify_results.py` from the project root to check the full inventory.

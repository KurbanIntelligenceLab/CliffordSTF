# Molecular force experiments

From the source checkout, verify the inventory, check the rMD17 summaries against the recorded run metrics, and summarize both fixed-capacity comparisons with `python3 experiments/verify_results.py`.

## Score the frozen energies

Use Python 3.12, NumPy, SciPy and PyTorch. Download the original molecule NPZ from [revised MD17](https://doi.org/10.6084/m9.figshare.12672038). The scorer selects the saved frame indices and writes JSON to standard output.

```sh
python experiments/molecular/score_readouts.py ethanol /path/to/rmd17_ethanol.npz
python experiments/molecular/score_readouts.py ethanol /path/to/rmd17_ethanol.npz --set expanded
```

Replace ethanol with any molecule identifier under `results/conservative_readouts/fits/`. Energies are in kcal/mol and Cartesian force components in kcal/mol/Å. The scorer differentiates the scalar energy in float64. Compare its rows with the same molecule, set, arm and partition in `scores.json`.

## Refit an energy model

```sh
python experiments/molecular/fit_readouts.py ethanol /path/to/rmd17_ethanol.npz independent 1
```

The last argument selects one of four training and validation partitions. The fit writes coefficients to standard output. Use `lower_720` for the count control, `independent` for rank two, and `radial_quadrupole` or `octupole` for the expanded comparison.

## Other experiments

`compare_force_architectures.py` implements the short ten-molecule comparison. `train_direct_force_models.py` implements the longer ethanol and aspirin runs. The force-direction, angular-control, transfer, edge-tensor and dynamics scripts describe the corresponding molecular experiments. Neural evaluations require saved checkpoints. The frozen conservative energy examples above use the distributed coefficients or the original trajectories.

`clebsch_gordan_verification.py` checks the eight Cartesian couplings against an independent calculation. `benchmark_angular_energies.py` compares pooled and explicit triplet evaluation at fixed coefficients. Use fresh output paths for measurements.

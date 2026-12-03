# Molecular force experiments

From the source checkout, verify the inventory and summarize both fixed-capacity comparisons with `python3 experiments/verify_results.py`.

## Score the frozen energies

Use Python 3.12, NumPy, SciPy and PyTorch. Download the original molecule NPZ from [revised MD17](https://doi.org/10.6084/m9.figshare.12672038). The scorer selects the saved frame indices and writes JSON to standard output.

```sh
python experiments/molecular/score_readouts.py ethanol /path/to/rmd17_ethanol.npz
python experiments/molecular/score_readouts.py ethanol /path/to/rmd17_ethanol.npz --set expanded
```

Replace ethanol with any molecule identifier under `results/conservative_readouts/fits/`. Energies are in kcal/mol and Cartesian force components in kcal/mol/Å. The scorer differentiates the scalar energy in float64. Compare its rows with the same molecule, set, arm and partition in `scores.json`.

## Experiment sources

The molecular directory includes feature construction and fitting (`rank2_molecular_screen.py`, `rank2_matched_capacity.py`), data selection, neural confirmation, dynamics, efficiency and verification scripts from the experiments. The installed sparse readout lives in `cliffordstf.models.pooled_energy`. The historical CUDA campaign scripts retain their checkpoint names, paths and hardware assumptions. Running them requires their corresponding inputs, and the neural comparator uses the CliffordIP revision identified in `rmd17_architecture.py`. Use a fresh output directory for experiments. The frozen-score commands above require only the trajectory and the released coefficients and indices.

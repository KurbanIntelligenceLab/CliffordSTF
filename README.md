# CliffordSTF

**Geometric algebra meets Cartesian tensors: higher-order equivariance for interatomic potentials**

CliffordSTF adds rank-two and rank-three symmetric traceless tensors to Clifford multivector message passing. The direct-force network improved aggregate rMD17 force cosine from 0.051 to 0.507 relative to CliffordIP. An edge-only configuration approached the full network in the four-molecule ablation.

A separate conservative energy model isolates angular order at fixed coefficient count. Replacing scalar neighbour counts with quadrupole correlations reduced mean force MAE from 2.513 to 2.192 kcal/mol/Å across ten rMD17 molecules. Force direction improved in all 40 paired fits. At the larger matched size, rank three gave lower force MAE on three molecules and distance-weighted rank two on seven. Both extensions completed eight 100 fs trajectory starts within the bond-stretch threshold. The original direct-force network crossed the threshold on all eight starts.

## Verify the results

Run `python3 experiments/verify_results.py` from a source checkout or extracted source distribution to verify the file hashes and reproduce the comparison from saved scores using only the Python standard library. To recalculate forces from coordinates and frozen coefficients, follow the [experiment instructions](experiments/README.md). The [results guide](results/README.md) describes the measurements, training partitions and controls.

## Installation

The package targets Python 3.12 and uses `uv` with the committed lock file:

```bash
uv sync --frozen
```

The optional baseline dependencies are installed with:

```bash
uv sync --frozen --extra baselines
```

MACE, NequIP and ICTP adapters import their upstream packages only when selected. Their dependencies may require separate environments. The adapters are available for independent experiments. Accuracy values for external models in the primary rMD17, OC20 and OC22 benchmark tables come from the [published CliffordIP study](https://doi.org/10.1038/s41524-026-02259-8). The larger-model rMD17 comparison uses the separately published references recorded in `results/benchmarks/rmd17_multiseed.json`.

## Data access

Download the original trajectories from [revised MD17](https://doi.org/10.6084/m9.figshare.12672038) and catalyst datasets from the [Open Catalyst Project](https://facebookresearch.github.io/fairchem/open-catalyst-project/). The release includes fitted conservative coefficients and frame indices. Neural training checkpoints are external. Set `dataset.data_root` to the downloaded data. The package exposes five dataset tasks:

| Configuration | Data and task |
| --- | --- |
| `md17` | Revised MD17 molecular energies and forces |
| `oc20_s2ef` | OC20 structure-to-energy-and-forces |
| `oc20_is2re` | OC20 initial-structure-to-relaxed-energy |
| `oc22_s2ef` | OC22 structure-to-energy-and-forces |
| `oc22_is2re` | OC22 initial-structure-to-relaxed-energy |

The loaders under `src/cliffordstf/data/` define the expected NPZ and LMDB layouts. The larger rMD17 runs also require the official split indices through `dataset.split_dir` and `dataset.split_id`.

## Training and evaluation

A primary-protocol rMD17 run can be launched from the repository root with:

```bash
uv run cliffordstf-train \
  dataset.name=md17 dataset.molecule=aspirin \
  dataset.data_root=/path/to/rmd17 \
  model.name=clifford_stf_full model.direct_forces=true \
  model.use_ema=false training.epochs=250 \
  training.batch_size=32 training.lr=1e-4 \
  training.optimizer=adam training.weight_decay=0 \
  training.grad_clip=10 training.early_stopping.patience=30 \
  seed=1 output_root=outputs
```

Use the corresponding settings in SI Section S13 for OC20 and OC22. The larger rMD17 comparison uses energy-gradient forces and the separate settings in SI Section S15. `clifford_stf_full_10m` retains the larger architecture required by that comparison; `clifford_stf` and the configurable STF flags support the ablations.

`load_config` merges packaged defaults, the selected dataset and model YAMLs, an optional `--config` file, and CLI overrides. The CLI supports the existing `legacy` and `lightning` training engines. It writes configuration snapshots, manifests, checkpoints and metrics under `output_root`. The legacy trainer evaluates the best checkpoint on the test loader when training ends; `src/cliffordstf/training/evaluate.py` contains the evaluation routines. GPU training is needed for the reported runs.

`reproduction/` retains the original large-model launch scripts, their training entry point, the source snapshot used by those scripts, and the memory benchmark. These launchers are records of the original CUDA/cloud setup: they require the external `md17_slim_bundle.tgz`, staged source files and the `/root/work` paths shown in the scripts. They are not local download-and-run wrappers. The archived source is retained to preserve the implementation used for those measurements.

## Development

`src/cliffordstf/` contains the active model, data, training and evaluation package. `baselines/` contains comparison-model adapters. `tests/` and `baselines/tests/` contain their checks. Run `uv run pytest` in a complete project environment. Optional baseline tests skip when their upstream package is unavailable.

## Citation

```bibtex
@article{polat2026geometric,
  title={Geometric Algebra Meets Cartesian Tensors: Higher-Order Equivariance for Interatomic Potentials},
  author={Polat, Can and Serpedin, Erchin and Kurban, Mustafa and Kurban, Hasan},
  journal={arXiv preprint arXiv:2606.29584},
  year={2026}
}
```

## License

[MIT](LICENSE).

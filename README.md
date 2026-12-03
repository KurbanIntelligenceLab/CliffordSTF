# Geometric algebra meets Cartesian tensors: higher-order equivariance for interatomic potentials

Can Polat<sup>a</sup>, Mustafa Kurban<sup>b,c</sup>, Erchin Serpedin<sup>a</sup>, and Hasan Kurban<sup>d</sup>

<sup>a</sup> Department of Electrical and Computer Engineering, Texas A&M University, College Station, Texas, USA.<br>
<sup>b</sup> Department of Electrical and Computer Engineering, Texas A&M University at Qatar, Doha, Qatar.<br>
<sup>c</sup> Department of Prosthetics and Orthotics, Ankara University, Ankara, Turkey.<br>
<sup>d</sup> College of Science and Engineering, Hamad Bin Khalifa University, Doha, Qatar.

## Abstract

Clifford-algebra interatomic potentials offer a compact equivariant representation, but their three-dimensional multivectors contain only scalar and vector angular channels ($L=0,1$), leaving higher-order channels absent. We investigate whether explicitly supplying these missing channels improves the accuracy of predicted force directions. To this end, we introduce CliffordSTF, which couples Clifford multivectors to symmetric traceless tensors of ranks two and three ($L=2,3$) through closed-form generation and contraction operations, extending their angular representation while retaining geometric-product message passing. The construction supplies explicit higher-order angular features without spherical-harmonic tensor products or Clebsch–Gordan tables. CliffordSTF increases aggregate force cosine similarity on revised MD17 by a factor of $10.0$ and reduces force mean absolute error by $13.9%$ relative to the base model, with lower force error on all ten molecules and unchanged aggregate energy error at the reported precision. The edge-only configuration approached the full network's force cosine in the four-molecule ablation. In conservative energies fitted separately to all ten molecules, replacing scalar neighbour counts with rank-two angle correlations at fixed coefficient count reduced mean force MAE by 12.8% and improved force cosine in all 40 paired fits. At a larger matched coefficient count, rank three gave lower force MAE on three molecules and distance-weighted rank two on seven. Both extensions completed all eight 100 fs trajectory starts within the bond-stretch threshold. The original direct-force network crossed it on every start. Catalyst results remained mixed.

## Verify the results

Run `python3 experiments/verify_results.py` from a source checkout or extracted source distribution to verify the file hashes and reproduce the comparison from saved scores using only the Python standard library. To recalculate forces from coordinates and frozen coefficients, follow the [experiment instructions](experiments/README.md). The [results guide](results/README.md) describes the measurements, training partitions and controls.

## Installation

The package targets Python 3.12 and uses `uv` with the committed lock file:

```bash
uv sync --frozen
```

The primary rMD17, OC20 and OC22 comparisons cite the [CliffordIP benchmark](https://doi.org/10.1038/s41524-026-02259-8). The release contains CliffordSTF measurements and the controls developed for this study.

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

## Development

`src/cliffordstf/` contains the active model, data, training and evaluation package. Run the package tests with `uv run pytest`.

## Preprint citation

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

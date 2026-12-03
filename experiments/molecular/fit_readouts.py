"""Fit conservative energies using the released molecular partitions."""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy.linalg
import torch

from angular_energy_basis import anchor_basis, indices, make_basis


def solve_ridge(matrix, rhs):
    """Solve the positive-definite normal equations and check their residual."""
    # Explicit Fortran storage avoids a failing upper-triangle factorization in
    # the host Accelerate path for some large, verified positive-definite Grams.
    factor, status = scipy.linalg.lapack.dpotrf(np.asfortranarray(matrix), lower=1)
    if status == 0:
        solution, status = scipy.linalg.lapack.dpotrs(factor, rhs, lower=1)
    if status != 0:
        solution = np.linalg.solve(matrix, rhs)
    residual = np.linalg.norm(matrix @ solution - rhs) / max(np.linalg.norm(rhs), 1e-14)
    if residual > 1e-8 or not np.isfinite(residual):
        raise ArithmeticError(f"Ridge normal-equation relative residual is {residual:g}")
    return solution


def fit(ef, ff, energy, force, split):
    tr, va, te = np.split(split,[900,1000])
    mean_e, scale_e = energy[tr].mean(), energy[tr].std()
    scale_f = np.sqrt((force[tr]**2).mean())
    mean_phi = ef[tr].mean(0)
    x = (ef[tr]-mean_phi)/scale_e
    f = ff[tr].reshape(-1,ff.shape[-1])/scale_f
    gram = x.T@x/len(x) + f.T@f/len(f)
    rhs = x.T@((energy[tr]-mean_e)/scale_e)/len(x) + f.T@(force[tr].ravel()/scale_f)/len(f)
    best = None
    scale = np.sqrt(np.maximum(np.diag(gram),0)).clip(1e-8)
    reg_gram = gram/scale[:,None]/scale[None,:]
    for penalty in (1e-6,1e-4,1e-2):
        weights = solve_ridge(reg_gram + penalty*np.eye(len(scale)), rhs/scale)/scale
        score = np.abs(ff[va]@weights-force[va].reshape(len(va),-1)).mean()
        if best is None or score < best[0]:
            best = (score,penalty,weights)
    val_error, penalty, weights = best
    intercept = mean_e-mean_phi@weights
    e_pred = ef[te]@weights+intercept
    f_pred = (ff[te]@weights).reshape(force[te].shape)
    diff = f_pred-force[te]
    cosine = (f_pred*force[te]).sum(-1)/(np.linalg.norm(f_pred,axis=-1)*np.linalg.norm(force[te],axis=-1)).clip(1e-16)
    return dict(ridge=penalty, validation_force_mae=float(val_error),
                energy_mae=float(abs(e_pred-energy[te]).mean()),force_mae=float(abs(diff).mean()),
                force_rmse=float(np.sqrt((diff**2).mean())),cosine=float(cosine.mean()),
                net_force_max=float(abs(f_pred.sum(1)).max()), weight=weights.tolist(), bias=float(intercept))


def fit_partition(molecule, trajectory, arm, partition):
    root = Path(__file__).resolve().parents[2] / "results/conservative_readouts"
    with np.load(root / "splits.npz") as splits:
        ids = splits[f"{molecule}_development"][partition - 1]
    with np.load(trajectory) as data:
        pos = torch.as_tensor(data["coords"][ids], dtype=torch.float64)
        elements = torch.from_numpy(data["nuclear_charges"])
        energy = data["energies"][ids].ravel()
        forces = data["forces"][ids]
    expanded = arm in ("octupole", "radial_quadrupole")
    columns = indices(len(torch.unique(elements)), arm, expanded)
    basis = make_basis(elements, False, expanded)

    if molecule in ("ethanol", "aspirin") and not expanded:
        # These two primary fits used the original H/C/O contraction order.
        basis = anchor_basis(elements)
        angular = np.arange(504).reshape(72, 7)
        final = angular[:, [2, 4, 6]].ravel() if arm == "independent" else np.arange(504, 936, 2)
        columns = np.r_[angular[:, [0, 1, 3, 5]].ravel(), np.arange(505, 936, 2), final]

    def features(coords):
        return basis(coords)[columns]

    energies = torch.vmap(features)
    jacobian = torch.vmap(torch.func.jacfwd(features))
    design = np.empty((len(ids), len(columns)))
    gradients = np.empty((len(ids), 3 * len(elements), len(columns)))
    for start in range(0, len(ids), 2):
        part = slice(start, start + 2)
        design[part] = energies(pos[part]).numpy()
        gradients[part] = -jacobian(pos[part]).flatten(2).transpose(1, 2).numpy()
    state = fit(design, gradients, energy, forces, np.r_[np.arange(1000), np.arange(900, 1000)])
    return {key: state[key] for key in ("weight", "bias", "ridge", "validation_force_mae")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("molecule")
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("arm", choices=("lower_720", "independent", "radial_quadrupole", "octupole"))
    parser.add_argument("partition", type=int, choices=range(1, 5))
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(fit_partition(args.molecule, args.trajectory, args.arm, args.partition), allow_nan=False))

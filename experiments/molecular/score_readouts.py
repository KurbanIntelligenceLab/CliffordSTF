"""Evaluate frozen conservative energy models on the supplied rMD17 frame indices."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rank2_molecular_screen import indices, make_basis

ROOT = Path(__file__).resolve().parents[2] / "results" / "conservative_readouts"


def evaluate(coords, truth_e, truth_f, z, states, expanded):
    atoms = torch.from_numpy(z)
    descriptor = torch.vmap(make_basis(atoms, False, expanded))
    species = len(np.unique(z))
    columns = 8 * species**2 * (1 + (6 if expanded else 4) * species)
    weights = torch.zeros(columns, len(states), dtype=torch.float64)
    for i, state in enumerate(states):
        weights[indices(species, state["arm"], expanded), i] = torch.tensor(state["weight"], dtype=torch.float64)
    biases = torch.tensor([s["bias"] for s in states], dtype=torch.float64)
    sums = np.zeros((len(states), 7))
    totals = np.zeros(3, dtype=int)
    for start in range(0, len(coords), 12):
        section = slice(start, start + 12)
        pos = torch.from_numpy(coords[section]).requires_grad_()
        energy = descriptor(pos) @ weights + biases
        force = -torch.autograd.grad(energy.sum(0), pos, grad_outputs=torch.eye(len(states), dtype=torch.float64),
                                     is_grads_batched=True)[0].detach().numpy()
        de = energy.detach().numpy().T - truth_e[section]
        ref = truth_f[section]
        df = force - ref
        norm = np.linalg.norm(ref, axis=-1)
        denom = np.linalg.norm(force, axis=-1) * norm
        cosine = (force * ref).sum(-1) / np.maximum(denom, 1e-16)
        weak = norm < 1.0
        sums[:,0] += np.abs(de).sum(1)
        sums[:,1] += (de**2).sum(1)
        sums[:,2] += np.abs(df).sum((1,2,3))
        sums[:,3] += (df**2).sum((1,2,3))
        sums[:,4] += cosine.sum((1,2))
        sums[:,5] += cosine[:,weak].sum(1)
        sums[:,6] += np.abs(df[:,weak]).sum((1,2))
        totals += [len(ref), norm.size, weak.sum()]
    frames, atom_rows, weak_rows = map(int, totals)
    scores = []
    for s, (ea, es, fa, fs, cs, cw, fw) in zip(states, sums):
        scores.append(dict(arm=s["arm"],seed=s["seed"],energy_mae=ea/frames,energy_rmse=np.sqrt(es/frames),
                           force_mae=fa/(3*atom_rows),force_rmse=np.sqrt(fs/(3*atom_rows)),cosine=cs/atom_rows,
                           weak_cosine=cw/weak_rows if weak_rows else None,weak_atom_rows=weak_rows,
                           weak_force_mae=fw/(3*weak_rows) if weak_rows else None))
    return scores


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("molecule", help="Molecule name as used under fits/")
    parser.add_argument("trajectory",type=Path,help="Original rMD17 NPZ file")
    parser.add_argument("--set", choices=("primary","expanded"),default="primary")
    args=parser.parse_args()
    torch.set_num_threads(2)
    states=json.loads((ROOT/"fits"/f"{args.molecule}.json").read_text())[args.set]
    with np.load(ROOT/"splits.npz") as splits, np.load(args.trajectory) as data:
        ids=splits[f"{args.molecule}_{args.set}"]
        rows=evaluate(data["coords"][ids],data["energies"][ids].ravel(),data["forces"][ids],
                      data["nuclear_charges"],states,args.set=="expanded")
    print(json.dumps(rows,indent=2,allow_nan=False))


if __name__=="__main__":
    main()

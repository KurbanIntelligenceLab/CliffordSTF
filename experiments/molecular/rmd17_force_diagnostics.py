"""Score held-out direct forces and coordinate derivatives of the same checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from rmd17_architecture import check_upstream, inspect_l1, model


def batch(z, coords, dtype):
    return Batch.from_data_list([Data(z=z, pos=torch.as_tensor(x, dtype=dtype))
                                 for x in coords]).cuda()


def finite_difference(net, z, xyz):
    """Use a deterministic unit displacement of one atom, in double precision."""
    net.double()
    direction = np.array([1., -2., 3.]) / np.sqrt(14.)
    sample = batch(z, xyz[:1], torch.float64)
    sample.pos.requires_grad_(True)
    grad = torch.autograd.grad(net(sample)[0].sum(), sample.pos)[0]
    analytical = float(grad[0].detach().cpu().numpy() @ direction)
    slopes = []
    with torch.no_grad():
        for h in (0.0001, 0.00005):
            delta = np.zeros_like(xyz[:1])
            delta[0, 0] = h * direction
            energies = [float(net(batch(z, xyz[:1] + s * delta, torch.float64))[0].item())
                        for s in (1, -1)]
            slopes.append((energies[0] - energies[1]) / (2*h))
    np.testing.assert_allclose(slopes, analytical, rtol=0.001, atol=0.0002)
    net.float()
    return dict(energy_derivative=analytical, centered_differences=slopes)


def score_molecule(molecule):
    with np.load(f"{molecule}.npz") as data:
        ids = torch.randperm(len(data["energies"]), generator=torch.Generator().manual_seed(0))[-1000:]
        xyz, truth = (data[key][ids.numpy()] for key in ("coords", "forces"))
        z = torch.as_tensor(data["nuclear_charges"], dtype=torch.long)
    norms = np.linalg.norm(truth, axis=-1)
    q10, q90 = np.quantile(norms, [.1, .9])
    masks = dict(all=np.ones_like(norms, dtype=bool), low=norms <= q10,
                 middle=(norms > q10) & (norms < q90), high=norms >= q90,
                 below_one=norms < 1.)
    for j, number in enumerate(z.tolist()):
        mask = np.broadcast_to(np.arange(len(z)) == j, norms.shape)
        masks[f"site_{j}_{number}"] = mask
        masks[f"Z_{number}"] = np.broadcast_to(z.numpy() == number, norms.shape)
    output = []
    for seed in range(1, 5):
        for variant in ("l1", "edge", "full"):
            directory = Path("manuscript250") / molecule / str(seed) / variant
            state = torch.load(directory / "best.pt", weights_only=True, map_location="cpu")
            opts = argparse.Namespace(**state["options"])
            assert (opts.seed, opts.molecule, opts.variant) == (seed, molecule, variant)
            assert torch.equal(ids, state["split_ids"][-1000:]) and opts.energy_readout_divisor == 1
            opts.fused = False
            net = model(opts).eval().requires_grad_(False)
            net.load_state_dict(state["model"])
            if variant == "l1":
                inspect_l1(net, batch(z, xyz[:2], torch.float32))
            direct, conservative = [], []
            for coords in np.array_split(xyz, 50):
                sample = batch(z, coords, torch.float32)
                sample.pos.requires_grad_(True)
                energy, f = net(sample)
                g = -torch.autograd.grad(energy.sum(), sample.pos)[0]
                for values, dest in ((f, direct), (g, conservative)):
                    dest.append(values.detach().cpu().double().numpy().reshape(coords.shape))
            f, g = np.concatenate(direct), np.concatenate(conservative)
            assert np.isfinite(f).all() and np.isfinite(g).all()
            pred_norm = np.linalg.norm(f, axis=-1)
            valid = (norms > 1e-8) & (pred_norm > 1e-8)
            cosine = (truth*f).sum(axis=-1) / np.where(valid, norms*pred_norm, 1.)
            gap = np.linalg.norm(f-g, axis=-1)
            bins = {}
            for name, mask in masks.items():
                good = valid & mask
                bins[name] = dict(n=int(mask.sum()), n_cos=int(good.sum()),
                                  cosine=float(cosine[good].mean()) if good.any() else None,
                                  force_mae=float(np.abs(f[mask]-truth[mask]).mean()) if mask.any() else None)
            recorded = json.loads((directory / "metrics.json").read_text())["test"]
            np.testing.assert_allclose(bins["all"]["force_mae"], recorded["force_mae"], atol=1e-4)
            stored_cos = np.mean((truth*f).sum(-1)/(np.maximum(norms,1e-8)*np.maximum(pred_norm,1e-8)))
            np.testing.assert_allclose(stored_cos, recorded["cosine"], atol=1e-4)
            check = finite_difference(net, z, xyz)
            row = dict(molecule=molecule, variant=variant, seed=seed, epoch=state["epoch"],
                       q10=q10, q90=q90, bins=bins, mean_gap=gap.mean(), median_gap=np.median(gap),
                       mean_direct_norm=pred_norm.mean(), mean_gradient_norm=np.linalg.norm(g,axis=-1).mean(),
                       mean_ref_norm=norms.mean(), gradient_mae=np.abs(g-truth).mean(),
                       fd=check)
            output.append(row)
            print(molecule, seed, variant, "gap", gap.mean(), flush=True)
    return output


if __name__ == "__main__":
    check_upstream()
    torch.use_deterministic_algorithms(True)
    rows = [row for mol in ("ethanol", "aspirin") for row in score_molecule(mol)]
    Path("rmd17_force_diagnostics.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")

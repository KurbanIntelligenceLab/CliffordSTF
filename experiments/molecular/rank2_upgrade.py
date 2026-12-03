"""Run the new direct-head ablations against archived rMD17 checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from reviewer_angular_control import features, ridge
from rmd17_architecture import check_upstream, model
from rmd17_architecture_250 import Frames, train

MOLECULES = ("ethanol", "aspirin")
SEEDS = (1, 2, 3, 4)
REFERENCE = Path("/workspace/rmd17-arch/manuscript250")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def reference(molecule, seed):
    return torch.load(REFERENCE / molecule / str(seed) / "full/best.pt",
                      map_location="cpu", weights_only=True)


def select_features(values, order):
    # Last axis in the archived descriptor is (species pair, radial basis, angle).
    angle_columns = (0, 1, 3, 5) if order == 1 else (0, 2, 4, 6)
    return values.unflatten(-1, (72, 7))[..., list(angle_columns)].flatten(-2)


def angle_fits(molecule):
    splits = {seed: reference(molecule, seed)["split_ids"] for seed in SEEDS}
    ids = splits[1].numpy()
    lookup = {index: i for i, index in enumerate(ids.tolist())}
    with np.load(f"{molecule}.npz") as data:
        z = torch.tensor(data["nuclear_charges"], device="cuda")
        pos = torch.tensor(data["coords"][ids], dtype=torch.float64, device="cuda")
        energy = torch.tensor(data["energies"][ids], dtype=torch.float64, device="cuda").flatten()
        force = torch.tensor(data["forces"][ids], dtype=torch.float64, device="cuda")
    # Equal-size radial comparator retains all original centers and adds 24 mid-bin centers.
    extra = .5 + (torch.arange(24, device="cuda") + .5) * (5. / 24)
    centers = torch.cat((torch.linspace(.5, 5.5, 8, device="cuda"), extra))
    for angular, arms in ((True, ("p1", "p2")), (False, ("radial32",))):
        pairs = [features(group, z, angular, radial_centers=None if angular else centers)
                 for group in pos.split(20)]
        all_e, all_f = (torch.cat(v) for v in zip(*pairs))
        del pairs
        for arm in arms:
            order = 1 if arm == "p1" else 2
            ef = select_features(all_e, order) if angular else all_e
            ff = select_features(all_f, order) if angular else all_f
            assert ef.shape[-1] == ff.shape[-1] == 288
            for seed, split in splits.items():
                path = Path("angle_fits") / molecule / str(seed) / f"{arm}.json"
                if path.exists():
                    continue
                tr, va, te = torch.tensor([lookup[i] for i in split.tolist()], device="cuda").split((900,100,1000))
                pe, le, ew = ridge(ef, energy, tr, va, te, True, return_parameters=True)
                pf, lf, fw = ridge(ff, force, tr, va, te, False, return_parameters=True)
                for pred, design, params in ((pe, ef, ew), (pf, ff, fw)):
                    weights = torch.tensor(params["weight"], device="cuda", dtype=torch.float64)
                    reloaded = design[te] @ weights + params["bias"]
                    torch.testing.assert_close(pred, reloaded.reshape_as(pred), atol=1e-7, rtol=1e-10)
                metrics = dict(energy_mae=(pe-energy[te]).abs().mean().item(),
                               force_mae=(pf-force[te]).abs().mean().item(),
                               force_rmse=(pf-force[te]).square().mean().sqrt().item(),
                               cosine=torch.nn.functional.cosine_similarity(pf,force[te],dim=-1).mean().item())
                result = dict(molecule=molecule, seed=seed, arm=arm, features=288,
                              split_sha256=hashlib.sha256(split.numpy().tobytes()).hexdigest(),
                              energy_ridge=le, force_ridge=lf, energy_parameters=ew,
                              force_parameters=fw, **metrics)
                write_json(path, result)
                print("ANGLE", molecule, seed, arm, metrics, flush=True)
            del ef, ff
        del all_e, all_f


def check_branch(frames):
    state = reference("ethanol", 1)
    opts = argparse.Namespace(**{**state["options"], "fused":False, "use_edge_stf2":True})
    net = model(opts).eval()
    net.load_state_dict(state["model"], strict=True)
    raw = net._get_raw_model()
    blocks = [layer.message_fn for layer in raw.interactions]
    assert len(blocks) == 5 and all(block.use_edge_stf2 for block in blocks)
    batch = frames.validation[0]
    energy, force = net(batch)
    force_grads = torch.autograd.grad(force.square().mean(), raw.edge_embed.stf2_net.parameters())
    grad_norms = [g.norm().item() for g in force_grads]
    for block in blocks:
        block.use_edge_stf2 = False
    old_e, old_f = net(batch)
    inactive = torch.autograd.grad(old_f.square().mean(), raw.edge_embed.stf2_net.parameters(), allow_unused=True)
    assert all(g is None or not torch.count_nonzero(g) for g in inactive)
    report = dict(force_max_change=(force-old_f).abs().max().item(),
                  energy_max_change=(energy-old_e).abs().max().item(), branch_force_gradient_norms=grad_norms)
    assert all(np.isfinite(grad_norms)) and min(grad_norms)>0 and report["force_max_change"]>0
    write_json(Path("branch_check.json"), report)
    print("BRANCH", report, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("angles","repair"))
    args = cli.parse_args()
    check_upstream()
    if args.phase == "angles":
        for mol in MOLECULES:
            angle_fits(mol)
    else:
        check_branch(Frames("ethanol", 1))
        for seed in SEEDS:
            for mol in MOLECULES:
                frames = Frames(mol,seed)
                assert torch.equal(frames.ids, reference(mol,seed)["split_ids"])
                train(mol,seed,"full",frames,use_edge_stf2=True)

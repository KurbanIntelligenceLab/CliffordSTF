"""Run the new direct-head ablations against archived rMD17 checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from compare_force_architectures import model
from train_direct_force_models import Frames, train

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
    check_branch(Frames("ethanol", 1))
    for seed in SEEDS:
        for mol in MOLECULES:
            frames = Frames(mol,seed)
            assert torch.equal(frames.ids, reference(mol,seed)["split_ids"])
            train(mol,seed,"full",frames,use_edge_stf2=True)

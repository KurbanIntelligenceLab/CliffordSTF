"""Four manuscript seeds on ethanol and aspirin, with the released random split rule."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from torch_geometric.data import Data

from rmd17_architecture import VARIANTS, UPSTREAM, check_upstream, inspect_l1, model, update


class Frames:
    """Keep the sampled molecular frames on device and assemble freshly shuffled batches."""
    def __init__(self, molecule, seed):
        with np.load(f"{molecule}.npz") as data:
            permutation = torch.randperm(len(data["energies"]), generator=torch.Generator().manual_seed(0))
            division = torch.randperm(1000, generator=torch.Generator().manual_seed(seed+1))
            self.ids = torch.cat([permutation[:1000][division], permutation[-1000:]])
            assert len(self.ids.unique()) == 2000
            indices = self.ids.numpy()
            self.z = torch.tensor(data["nuclear_charges"], dtype=torch.long, device="cuda")
            self.coordinates = torch.tensor(data["coords"][indices], dtype=torch.float32, device="cuda")
            self.energy = torch.tensor(data["energies"][indices], dtype=torch.float32, device="cuda").view(-1)
            self.force = torch.tensor(data["forces"][indices], dtype=torch.float32, device="cuda")
        self.templates = {}
        self.validation = [self.batch(c) for c in torch.arange(900, 1000).split(32)]
        self.test = [self.batch(c) for c in torch.arange(1000, 2000).split(32)]

    def batch(self, indices):
        size = len(indices)
        if size not in self.templates:
            self.templates[size] = (self.z.repeat(size),
                torch.arange(size, device="cuda").repeat_interleave(len(self.z)))
        z, batch = self.templates[size]
        idx = indices.to(self.z.device)
        return Data(z=z, batch=batch, pos=self.coordinates[idx].reshape(-1,3),
                    y=self.energy[idx], force=self.force[idx].reshape(-1,3))


@torch.no_grad()
def measure(net, batches):
    net.eval()
    errors_e, errors_f, cosines = [], [], []
    for d in batches:
        e, f = net(d)
        errors_e.append(e.double()-d.y)
        errors_f.append(f.double()-d.force)
        cosines.append(torch.nn.functional.cosine_similarity(f.double(), d.force.double(), dim=1))
    ed, fd = torch.cat(errors_e), torch.cat(errors_f)
    results = dict(energy_mae=float(ed.abs().mean()), force_mae=float(fd.abs().mean()),
                   energy_rmse=float(ed.square().mean().sqrt()), force_rmse=float(fd.square().mean().sqrt()),
                   cosine=float(torch.cat(cosines).mean()))
    assert all(math.isfinite(v) for v in results.values())
    return results


def save(data, path):
    tmp = path.with_suffix(".partial")
    torch.save(data, tmp)
    tmp.replace(path)


def train(molecule, seed, variant, frames, *, use_edge_stf2=False):
    if use_edge_stf2 and variant != "full":
        raise ValueError("Only the full model has the repaired STF message")
    label = "full_edge_stf2" if use_edge_stf2 else variant
    folder = Path("manuscript250")/molecule/str(seed)/label
    folder.mkdir(parents=True, exist_ok=True)
    result = folder/"metrics.json"
    if result.is_file():
        return
    opts = argparse.Namespace(variant=variant, energy_readout_divisor=1, seed=seed,
             molecule=molecule, fused=variant=="full", conservative=False, energy_weight=1., norm_eps=1e-8)
    opts.use_edge_stf2 = use_edge_stf2
    torch.manual_seed(seed)
    net = model(opts)
    leakage = inspect_l1(net, frames.validation[0]) if variant == "l1" else None
    adam = torch.optim.Adam(net.parameters(), lr=1e-4)
    order_rng = torch.Generator().manual_seed(seed+1)
    # Match persistent DataLoader's initial iterator/worker base seed and RandomSampler order.
    torch.empty((), dtype=torch.int64).random_(generator=order_rng)
    resume = folder/"resume.pt"
    history, best_epoch, best_val = [], 0, float("inf")
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        net.load_state_dict(state["weights"])
        adam.load_state_dict(state["adam"])
        history, best_epoch, best_val = state["history"], state["best_epoch"], state["best_val"]
        save(state["best_checkpoint"], folder/"best.pt")
        order_rng.set_state(state["order_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        torch.set_rng_state(state["cpu_rng"])
        del state
    for epoch in range(len(history)+1,251):
        if history and history[-1]["epoch"] - best_epoch >= 30:
            break
        net.train()
        permutation = torch.randperm(900, generator=order_rng)
        torch.randperm(900, generator=order_rng)  # RandomSampler's terminal empty slice.
        norms, times = [], []
        for indices in permutation.split(32):
            batch = frames.batch(indices)
            torch.cuda.synchronize()
            start = time.perf_counter()
            norms.append(update(net, adam, batch))
            torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
        val = measure(net, frames.validation)
        history.append(dict(epoch=epoch, val=val, clipped=sum(n>10 for n in norms),
                 max_grad=max(norms), median_step_s=statistics.median(times)))
        if val["energy_mae"] < best_val:
            best_epoch, best_val = epoch, val["energy_mae"]
            save(dict(model=net.state_dict(), options=vars(opts), epoch=epoch,
                      val=val, split_ids=frames.ids), folder/"best.pt")
        if epoch % 5 == 0 or epoch-best_epoch >= 30:
            best_checkpoint = torch.load(folder/"best.pt", map_location="cpu", weights_only=True)
            save(dict(weights=net.state_dict(), adam=adam.state_dict(), history=history, best_checkpoint=best_checkpoint,
                      best_epoch=best_epoch, best_val=best_val, order_rng=order_rng.get_state(),
                      cuda_rng=torch.cuda.get_rng_state(), cpu_rng=torch.get_rng_state()), resume)
            print(molecule, seed, variant, "epoch", epoch, "best", best_epoch, flush=True)
        if epoch-best_epoch >= 30:
            break
    state = torch.load(folder/"best.pt", map_location="cpu", weights_only=True)
    assert state["epoch"] == best_epoch
    np.testing.assert_array_equal(state["split_ids"], frames.ids)
    net.load_state_dict(state["model"])
    test = measure(net, frames.test)
    del net, adam
    opts.fused = False
    check = model(opts)
    check.load_state_dict(state["model"])
    if variant == "l1":
        leakage = inspect_l1(check, frames.test[0])
    check_val, check_test = measure(check, frames.validation), measure(check, frames.test)
    for key in test:
        np.testing.assert_allclose([check_val[key],check_test[key]], [state["val"][key],test[key]],
                                   rtol=5e-4, atol=.025 if "energy" in key else 1e-4)
    output = dict(molecule=molecule, seed=seed, variant=label, params=sum(p.numel() for p in check.parameters()),
            source_commit=UPSTREAM if variant=="l1" else None, epoch_cap=250, best_epoch=best_epoch,
            epochs=len(history), steps=29*len(history), clipped=sum(row["clipped"] for row in history),
            test=check_test, validation=check_val, split_sha256=hashlib.sha256(frames.ids.numpy().tobytes()).hexdigest(),
            grade_leakage=leakage, energy_unit="kcal/mol", force_unit="kcal/mol/angstrom", epochs_log=history)
    tmp = result.with_suffix(".tmp")
    tmp.write_text(json.dumps(output, allow_nan=False)+"\n")
    tmp.replace(result)
    print("DONE",molecule,seed,variant,check_test,flush=True)


if __name__ == "__main__":
    check_upstream()
    for seed in (1, 2, 3, 4):
        for mol in ("ethanol", "aspirin"):
            data = Frames(mol,seed)
            for kind in VARIANTS:
                train(mol,seed,kind,data)

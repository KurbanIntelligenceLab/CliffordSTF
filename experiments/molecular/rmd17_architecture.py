"""Matched molecular comparison, using the upstream March CliffordIP release as the L=1 control."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from cliffordip import interaction, cliffordip as original_algebra, wrapper
from cliffordstf.models._algebra.clifford import compute_layer_grades
from cliffordstf.models.wrapper import CliffordSTFWrapper
from aspirin_readout import score_file
from train_stability import make_model as make_full

MOLECULES = ("ethanol", "aspirin", "uracil", "benzene", "paracetamol", "salicylic",
             "azobenzene", "toluene", "malonaldehyde", "naphthalene")
VARIANTS = ("l1", "edge", "full")
UPSTREAM = "88c918ea60b8a6b8ab9602194f159e8043a58d9a"


def check_upstream():
    for module, expected in (
        (interaction, "0aa7e575ab15a54436dfc65106fb734da1f7694b4763497d52e5e9eeb1f3208e"),
        (original_algebra, "67a4cc5845b7587a4febc066d04a4a5428f2c75e947e3d81b5fcb12a9dc5d6e7"),
        (wrapper, "2246a4059b79996cb65ad18929f4f110ee55adb8c5abd86b688a44bbb9c03b13"),
    ):
        assert hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == expected, module.__file__


class CliffordIPReadout(wrapper.CliffordIPWrapper):
    def _build_edges(self, data):
        edges, shifts = CliffordSTFWrapper._build_edges(self, data)
        assert shifts is None
        return edges

    def forward(self, data):
        energy, forces = super().forward(data)
        return energy / self.energy_divisor, forces


def model(opts):
    if opts.variant == "full":
        return make_full(opts)
    if opts.variant == "edge":
        return CliffordSTFWrapper(n_channels=76, n_hidden_output=76, n_interactions=5, n_rbf=50,
            cutoff=6, max_neighbors=50, direct_forces=True, use_l2=True, use_edge_qv=False,
            stf_mode="none", use_hodge_forces=False, use_adaptive_routing=False, routing_mode="none",
            use_self_interaction=False, use_gp_readout=False, use_cross_track=False,
            energy_readout_divisor=opts.energy_readout_divisor).cuda()
    assert opts.variant == "l1"
    def capped_schedule(n_layers, edge_grades):
        return compute_layer_grades(n_layers, edge_grades, max_grade=1)
    with patch.object(interaction, "compute_layer_grades", capped_schedule):
        net = CliffordIPReadout(n_channels=80, n_hidden_output=80, n_interactions=5, n_rbf=50,
             cutoff=6, max_neighbors=50, direct_forces=True, use_l2=False, use_ema=False)
    net.energy_divisor = opts.energy_readout_divisor
    return net.cuda()


@torch.no_grad()
def inspect_l1(net, batch):
    raw = net._get_raw_model()
    assert raw._grade_schedule == [(0, 1)] * 5
    assert not raw.edge_embed.use_l2 and raw.edge_embed.scalar_net[0].in_features == 50
    maxima = []
    signal = []
    def check(module, args, output):
        assert output.shape[-1] == 8
        maxima.append(float(output[..., 4:].abs().max()))
        signal.append(float(output[..., 1:4].abs().max()))
    handles = [m.register_forward_hook(check) for m in (raw.edge_embed, *raw.interactions)]
    try:
        net(batch)
    finally:
        for handle in handles:
            handle.remove()
    assert len(maxima) == 6 and max(maxima) == 0 and min(signal) > 0, (maxima, signal)
    return maxima


def batch_data(molecule):
    with np.load(f"{molecule}.npz") as data:
        ids = np.random.default_rng(345).permutation(len(data["energies"]))[:1536]
        xyz, y, f = data["coords"][ids], data["energies"][ids].reshape(-1), data["forces"][ids]
        z = torch.as_tensor(data["nuclear_charges"], dtype=torch.long)
    assert len(np.unique(ids)) == 1536
    center, scale = y[:896].mean(), y[:896].std()
    force_scale = np.mean(f[:896]**2)**0.5
    batches = [Batch.from_data_list([Data(z=z, pos=torch.tensor(xyz[i], dtype=torch.float32),
                   y=torch.tensor([(y[i]-center)/scale], dtype=torch.float32),
                   force=torch.tensor(f[i]/force_scale, dtype=torch.float32)) for i in group]).cuda()
               for group in np.arange(1536).reshape(-1, 32)]
    return ids, y, f, len(z), (float(center), float(scale), float(force_scale)), batches


def update(net, opt, d):
    opt.zero_grad(set_to_none=True)
    e, f = net(d)
    loss = (e-d.y).square().mean() + (f-d.force).square().mean()
    if not loss.isfinite():
        raise FloatingPointError("nonfinite loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 10, error_if_nonfinite=True)
    opt.step()
    return float(norm)


@torch.no_grad()
def metrics(net, batches, y, f, scales):
    mean, scale, fs = scales
    pairs = [net(b) for b in batches]
    e = torch.cat([p[0] for p in pairs]).cpu().double().numpy() * scale + mean
    force = torch.cat([p[1] for p in pairs]).cpu().double().reshape(f.shape)
    force *= fs
    target = torch.as_tensor(f)
    diff, energy = force-target, e-y
    cosine = torch.nn.functional.cosine_similarity(force, target, dim=-1)
    return dict(energy_mae=float(np.abs(energy).mean()), force_mae=float(diff.abs().mean()),
                energy_rmse=float(np.sqrt(np.mean(energy**2))), force_rmse=float(diff.square().mean().sqrt()),
                cosine=float(cosine.mean()))


def profile(opts, ckpt, batches):
    # Same eager execution, data, optimizer and warmup across all three architectures.
    net = model(argparse.Namespace(**{**vars(opts), "fused": False}))
    net.load_state_dict(ckpt["model"])
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    for b in batches[:4]:
        update(net, opt, b)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for b in batches[4:12]:
        start = time.perf_counter()
        update(net, opt, b)
        torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-start))
    return statistics.median(times), torch.cuda.max_memory_allocated()/2**20


def run(mol, seed, variant, dataset):
    folder = Path("runs") / mol / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / f"{variant}.json"
    if result.exists():
        return
    ids, y, f, atoms, scales, batches = dataset
    opts = argparse.Namespace(variant=variant, energy_readout_divisor=atoms, seed=seed,
                              molecule=mol, conservative=False, fused=variant=="full",
                              norm_eps=1e-8, energy_weight=1.)
    path = folder / f"{variant}.pt"
    refit_path = folder / f"{variant}-refit.pt"
    prior = Path("/workspace/rmd17-long/results") / mol / str(seed)
    reused = variant == "full" and (prior/"atoms.json").is_file()
    if reused:
        source = prior/"atoms.pt"
        record = json.loads((prior/"atoms.json").read_text())
        assert record["refit_version"] == 2 and record["steps"] == 560
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
        assert checkpoint["options"]["energy_readout_divisor"] == atoms
        assert checkpoint["stage2_weight"] == 1 and checkpoint["options"]["seed"] == seed
        clipped, max_grad = record["clipped"], record["max_grad"]
        checkpoint["options"] = vars(opts)
        checkpoint.update(clipped=clipped, max_grad=max_grad)
        torch.save(checkpoint, path)
    elif not path.exists():
        torch.manual_seed(seed)
        net = model(opts)
        if variant == "l1":
            inspect_l1(net, batches[0])
        opt = torch.optim.Adam(net.parameters(), lr=1e-4)
        rng = np.random.default_rng(555)
        order = np.concatenate([rng.permutation(28) for _ in range(20)])
        norms = [update(net, opt, batches[i]) for i in order]
        net.eval()
        val = metrics(net, batches[28:32], y[896:1024], f[896:1024], scales)
        checkpoint = dict(model=net.state_dict(), options=vars(opts), energy_mean=scales[0],
                 energy_scale=scales[1], force_scale=scales[2], train_ids=torch.from_numpy(ids[:896]),
                 validation_ids=torch.from_numpy(ids[896:1024]), validation=val,
                 clipped=sum(n>10 for n in norms), max_grad=max(norms))
        torch.save(checkpoint, path.with_suffix(".partial"))
        path.with_suffix(".partial").replace(path)
        del net, opt, checkpoint
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    np.testing.assert_array_equal(ckpt["train_ids"], ids[:896])
    np.testing.assert_array_equal(ckpt["validation_ids"], ids[896:1024])
    np.testing.assert_allclose([ckpt["energy_mean"], ckpt["energy_scale"], ckpt["force_scale"]], scales)
    torch.use_deterministic_algorithms(True)
    try:
        if reused:
            refit = torch.load(prior/"atoms-refit.pt", map_location="cpu", weights_only=True)
            refit["options"] = vars(opts)
            torch.save(refit, refit_path)
            del refit
        else:
            _, _, record, _, _ = score_file(path, batches, ids, atoms, y, f, output_path=refit_path,
                     recipe=variant, feature_scale_floor=.001, wide_pool=True, model_factory=model)
        eager = argparse.Namespace(**{**vars(opts), "fused": False})
        net = model(eager).eval()
        audit = {}
        for kind, file in (("raw", path), ("refit", refit_path)):
            state = torch.load(file, map_location="cpu", weights_only=True)
            net.load_state_dict(state["model"], strict=True)
            audit[kind] = metrics(net, batches[32:], y[1024:], f[1024:], scales)
            np.testing.assert_allclose([audit[kind]["energy_mae"], audit[kind]["force_mae"]],
                                      record[kind+"_test"], rtol=0.00025, atol=0.0002)
        assert audit["raw"]["force_mae"] == audit["refit"]["force_mae"]
        grade_leak = inspect_l1(net,batches[32]) if variant == "l1" else None
        params = sum(p.numel() for p in net.parameters())
        del net, state
    finally:
        torch.use_deterministic_algorithms(False)
    train_ms, peak = profile(opts, ckpt, batches)
    output = dict(molecule=mol, seed=seed, variant=variant, steps=560, atoms=atoms, params=params,
          raw=audit["raw"], refit=audit["refit"], ridge_penalty=record["penalty"],
          clipped=ckpt["clipped"], max_grad=ckpt["max_grad"], median_train_ms=train_ms,
          peak_allocated_mib=peak, upstream=UPSTREAM if variant=="l1" else None,
          edge_and_layer_high_grade_max=grade_leak, reused_full=reused)
    temp = result.with_suffix(".tmp")
    temp.write_text(json.dumps(output, allow_nan=False)+"\n")
    temp.replace(result)
    print(mol, seed, variant, output["refit"], flush=True)


if __name__ == "__main__":
    check_upstream()
    for molecule in MOLECULES:
        data = batch_data(molecule)
        for random_seed in (42, 43):
            for architecture in VARIANTS:
                run(molecule, random_seed, architecture, data)

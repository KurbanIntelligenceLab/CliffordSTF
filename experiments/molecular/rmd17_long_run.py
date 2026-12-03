"""Matched 20-epoch readout and energy-tail comparison. Run from the data directory."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from aspirin_readout import score_file
from train_stability import make_model

MOLECULES = ("ethanol","toluene","uracil","benzene","malonaldehyde","naphthalene","salicylic","azobenzene","paracetamol")


def run(molecule, seed):
    out=Path("results")/molecule/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    def finished(recipe):
        path = out / f"{recipe}.json"
        return path.is_file() and json.loads(path.read_text()).get("refit_version") == 2

    if all(finished(r) for r in ("original","atoms","stage2")):
        return
    data=np.load(f"{molecule}.npz")
    ids=np.random.default_rng(345).permutation(len(data["energies"]))[:1536]
    assert len(np.unique(ids))==1536
    z=torch.tensor(data["nuclear_charges"],dtype=torch.long)
    xyz=data["coords"][ids]
    y=data["energies"][ids].reshape(-1)
    target=data["forces"][ids]
    mean,std=y[:896].mean(),y[:896].std()
    fs=np.mean(target[:896]**2)**.5
    batches=[Batch.from_data_list([Data(z=z,pos=torch.tensor(xyz[i],dtype=torch.float32),
                y=torch.tensor([(y[i]-mean)/std],dtype=torch.float32),
                force=torch.tensor(target[i]/fs,dtype=torch.float32)) for i in chunk]).cuda()
             for chunk in np.arange(1536).reshape(-1,32)]
    rng=np.random.default_rng(555)
    order=np.concatenate([rng.permutation(28) for _ in range(20)])

    def score(recipe, metadata):
        divisor = 1 if recipe == "original" else len(z)
        floor = 0.001 * len(z) / divisor
        torch.use_deterministic_algorithms(True)
        try:
            _, _, scores, _, _ = score_file(
                out / f"{recipe}.pt", batches, ids, len(z), y, target,
                output_path=out / f"{recipe}-refit.pt", recipe=recipe,
                feature_scale_floor=floor, wide_pool=True,
            )
        finally:
            torch.use_deterministic_algorithms(False)
        record = {**metadata, **scores, "feature_scale_floor": floor, "refit_version": 2}
        tmp = out / f"{recipe}.tmp"
        tmp.write_text(json.dumps(record, allow_nan=False) + "\n")
        tmp.replace(out / f"{recipe}.json")
        print(molecule, seed, recipe, record["raw_test"], record["refit_test"], record["clipped"], flush=True)

    for divisor in (1,len(z)):
        recipes=["original"] if divisor==1 else ["atoms","stage2"]
        if all((out / f"{r}.json").is_file() or (out / f"{r}.training").is_file() for r in recipes):
            continue
        torch.manual_seed(seed)
        opts=argparse.Namespace(conservative=False,fused=True,norm_eps=1e-8,
                    energy_readout_divisor=divisor,energy_weight=1.,seed=seed,molecule=molecule)
        net=make_model(opts)
        adam=torch.optim.Adam(net.parameters(),lr=.0001)

        def train(start,end,energy_weight):
            norms=[]
            for i in range(start,end):
                d=batches[order[i]]
                adam.zero_grad(set_to_none=True)
                e,f=net(d)
                loss=energy_weight*(e-d.y).square().mean()+(f-d.force).square().mean()
                if not loss.isfinite():
                    raise FloatingPointError((molecule,seed,i))
                loss.backward()
                norms.append(float(torch.nn.utils.clip_grad_norm_(net.parameters(),10,error_if_nonfinite=True)))
                adam.step()
            return norms

        prefix=train(0,476,1.)
        if divisor!=1:
            fork=(copy.deepcopy(net.state_dict()),copy.deepcopy(adam.state_dict()),torch.cuda.get_rng_state())
        for recipe in recipes:
            if recipe=="stage2":
                net.load_state_dict(fork[0])
                adam.load_state_dict(fork[1])
                torch.cuda.set_rng_state(fork[2])
            net.train()
            tail=train(476,560,2. if recipe=="stage2" else 1.)
            net.eval()
            with torch.no_grad():
                errors=[(e-d.y,f-d.force) for d in batches[28:32] for e,f in [net(d)]]
                val=dict(energy_mae=float(torch.cat([e for e,f in errors]).abs().mean()*std),
                         force_mae=float(torch.cat([f for e,f in errors]).abs().mean()*fs))
            path=out/f"{recipe}.pt"
            torch.save(dict(model=net.state_dict(),options=vars(opts),stage2_weight=2. if recipe=="stage2" else 1.,
                  energy_mean=float(mean),energy_scale=float(std),force_scale=float(fs),
                  train_ids=torch.from_numpy(ids[:896]),validation_ids=torch.from_numpy(ids[896:1024]),validation=val),path)
            metadata = dict(molecule=molecule,seed=seed,recipe=recipe,atoms=len(z),steps=560,
                          clipped=sum(n>10 for n in prefix+tail),tail_clipped=sum(n>10 for n in tail),
                          max_grad=max(prefix+tail),median_grad=float(np.median(prefix+tail)))
            (out / f"{recipe}.training").write_text(json.dumps(metadata))

    for recipe in ("original", "atoms", "stage2"):
        if finished(recipe):
            continue
        metadata = out / f"{recipe}.training"
        if not metadata.exists():
            metadata = out / f"{recipe}.json"
        try:
            score(recipe, json.loads(metadata.read_text()))
        except AssertionError as exc:
            # Preserve the raw checkpoint and clipping record for independent diagnosis.
            print("Refit check failed", molecule, seed, recipe, str(exc), flush=True)


if __name__=="__main__":
    for mol in MOLECULES:
        for seed_value in (42,43):
            run(mol,seed_value)
    for mol in MOLECULES:
        for seed_value in (42, 43):
            for recipe in ("original", "atoms", "stage2"):
                path = Path("results") / mol / str(seed_value) / f"{recipe}.json"
                assert path.exists() and json.loads(path.read_text()).get("refit_version") == 2, path

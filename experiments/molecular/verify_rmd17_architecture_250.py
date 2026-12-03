"""Independently score published-unit predictions from saved 250-epoch pilot checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from rmd17_architecture import check_upstream, model, inspect_l1


@torch.no_grad()
def verify_molecule(mol):
    rows = []
    with np.load(f"{mol}.npz") as f:
        count = len(f["energies"])
        ids = torch.randperm(count, generator=torch.Generator().manual_seed(0))[-1000:]
        xyz, truth, forces = (f[k][ids.numpy()] for k in ("coords","energies","forces"))
        truth = truth.reshape(-1)
        z = torch.as_tensor(f["nuclear_charges"], dtype=torch.long)
    batches = [Batch.from_data_list([Data(z=z, pos=torch.tensor(p, dtype=torch.float32))
               for p in group]).cuda() for group in np.array_split(xyz,50)]
    reference = float(np.abs(forces).mean())
    for seed in (1,2,3,4):
        for kind in ("l1","edge","full"):
            path=Path("manuscript250")/mol/str(seed)/kind
            record=json.loads((path/"metrics.json").read_text())
            best=torch.load(path/"best.pt", map_location="cpu", weights_only=True)
            split=best["split_ids"]
            assert len(split.unique()) == 2000 and torch.equal(split[-1000:],ids)
            assert hashlib.sha256(split.numpy().tobytes()).hexdigest()==record["split_sha256"]
            opts=argparse.Namespace(**best["options"])
            assert (seed,kind,mol)==(opts.seed,opts.variant,opts.molecule)
            opts.fused=False
            net=model(opts).eval()
            net.load_state_dict(best["model"])
            if kind=="l1":
                inspect_l1(net,batches[0])
            pred=[net(batch) for batch in batches]
            e=torch.cat([v[0] for v in pred]).cpu().double().numpy().reshape(-1)
            f=torch.cat([v[1] for v in pred]).cpu().double().numpy().reshape(forces.shape)
            ed=e-truth
            fd=f-forces
            denom=np.maximum(np.linalg.norm(f,axis=-1),1e-8)*np.maximum(np.linalg.norm(forces,axis=-1),1e-8)
            score=dict(energy_mae=float(np.abs(ed).mean()),force_mae=float(np.abs(fd).mean()),
                       energy_rmse=float(np.sqrt(np.mean(ed**2))),force_rmse=float(np.sqrt(np.mean(fd**2))),
                       cosine=float(((f*forces).sum(-1)/denom).mean()))
            for key,value in score.items():
                np.testing.assert_allclose(value,record["test"][key],rtol=5e-4,atol=.025 if key.startswith("energy") else 1e-4)
            rows.append(dict(molecule=mol,seed=seed,variant=kind,raw_float64_target_scores=score,
                 zero_force_mae=reference,delta={k:score[k]-record["test"][k] for k in score}))
    return rows


if __name__=="__main__":
    check_upstream()
    torch.use_deterministic_algorithms(True)
    records=[]
    for molecule in ("ethanol","aspirin"):
        records.extend(verify_molecule(molecule))
    Path("independent250.json").write_text(json.dumps(records,indent=2,allow_nan=False)+"\n")

"""Rescore the eight newly trained direct-head checkpoints in fresh graph batches."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from rmd17_architecture import check_upstream, model


@torch.no_grad()
def check(mol, source, results):
    out=[]
    with np.load(source/f"{mol}.npz") as d:
        test=torch.randperm(len(d["energies"]),generator=torch.Generator().manual_seed(0))[-1000:]
        xyz,e,f=(d[k][test.numpy()] for k in ("coords","energies","forces"))
        z=torch.from_numpy(d["nuclear_charges"]).long()
    e=e.ravel()
    for seed in range(1,5):
        path=results/"manuscript250"/mol/str(seed)/"full_edge_stf2"
        metrics=json.loads((path/"metrics.json").read_text())
        best=torch.load(path/"best.pt",map_location="cpu",weights_only=True)
        assert best["options"]["use_edge_stf2"] and best["options"]["variant"]=="full"
        assert metrics["best_epoch"]==best["epoch"] and torch.equal(best["split_ids"][-1000:],test)
        assert metrics["split_sha256"]==hashlib.sha256(best["split_ids"].numpy().tobytes()).hexdigest()
        net=model(argparse.Namespace(**{**best["options"],"fused":False})).eval()
        net.load_state_dict(best["model"],strict=True)
        pred_e=[];pred_f=[]
        for group in np.array_split(xyz,50):
            batch=Batch.from_data_list([Data(z=z,pos=torch.tensor(p,dtype=torch.float32)) for p in group]).cuda()
            energy,force=net(batch)
            pred_e.append(energy.cpu().double().numpy().ravel())
            pred_f.append(force.cpu().double().numpy().reshape(group.shape))
        delta_e=np.concatenate(pred_e)-e
        y=np.concatenate(pred_f)
        delta_f=y-f
        norm=np.linalg.norm(y,axis=-1).clip(1e-8)*np.linalg.norm(f,axis=-1).clip(1e-8)
        independent=dict(energy_mae=float(abs(delta_e).mean()),force_mae=float(abs(delta_f).mean()),
            cosine=float(((y*f).sum(-1)/norm).mean()),energy_rmse=float(np.sqrt(np.mean(delta_e**2))),
            force_rmse=float(np.sqrt(np.mean(delta_f**2))))
        for key,value in independent.items():
            np.testing.assert_allclose(value,metrics["test"][key],rtol=5e-4,atol=.025 if "energy" in key else 1e-4)
        reference=torch.load(source/"manuscript250"/mol/str(seed)/"full/best.pt",map_location="cpu",weights_only=True)
        assert torch.equal(best["split_ids"],reference["split_ids"])
        branch_delta={k:float((v-reference["model"][k]).norm()) for k,v in best["model"].items() if "edge_embed.stf2_net" in k}
        assert len(branch_delta)==4 and min(branch_delta.values())>0
        out.append(dict(molecule=mol,seed=seed,scores=independent,
                        branch_parameter_changes=branch_delta,
                        best_sha256=hashlib.sha256((path/"best.pt").read_bytes()).hexdigest()))
        print(mol,seed,independent,flush=True)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--results",type=Path,required=True)
    args=parser.parse_args()
    check_upstream()
    torch.use_deterministic_algorithms(True)
    verified=[]
    for molecule in ("ethanol","aspirin"):
        verified.extend(check(molecule,args.reference,args.results))
    path=args.results/"neural_verification.json"
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(verified,allow_nan=False,indent=2)+"\n");tmp.replace(path)

"""Rescore mixed-model weights with explicit triplets and reverse-mode gradients."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rank2_matched_capacity import atomic
from rank2_mixed import canonical_weights, path_for
from verify_rank2_capacity import designs


def check(root,data,mol,original):
    split_name="matched" if original else "confirmation2"
    with np.load(data/f"{split_name}_{mol}.npz") as d:
        group=slice(1000,None) if original else slice(None)
        xyz,e,f=(torch.from_numpy(d[k][group]) for k in ("coords","e","f"))
        z=torch.from_numpy(d["z"])
    if original:
        records=[json.loads(p.read_text()) for p in sorted((root/"mixed_fits"/mol).glob("*/*.json"))]
        assert len(records)==20
    else:
        records=json.loads((root/"mixed_confirmation"/f"{mol}.json").read_text())["records"]
    states=[json.loads(path_for(root,mol,r["seed"],r["arm"]).read_text()) for r in records]
    weights=torch.from_numpy(np.stack([canonical_weights(st) for st in states])).T
    bias=torch.tensor([st["bias"] for st in states],dtype=torch.float64)
    eye=torch.eye(len(states),dtype=torch.float64)
    ed=[];fd=[]
    for start in range(0,len(xyz),6):
        pos=xyz[start:start+6].requires_grad_()
        energy=designs(pos,z)@weights+bias
        gradients=torch.autograd.grad(energy.sum(0),pos,grad_outputs=eye,is_grads_batched=True)[0]
        ed.append((energy.detach().T-e[start:start+len(pos)]).abs())
        fd.append((-gradients-f[start:start+len(pos)]).abs().mean((2,3)))
    delta_e=torch.cat(ed,1).numpy();delta_f=torch.cat(fd,1).numpy()
    differences=[]
    for row,derr,ferr in zip(records,delta_e,delta_f):
        differences.extend((abs(derr.mean()-row["energy_mae"]),abs(ferr.mean()-row["force_mae"])))
        if not original:
            np.testing.assert_allclose(derr,row["energy_mae_per_frame"],atol=1e-8,rtol=1e-8)
            np.testing.assert_allclose(ferr,row["force_mae_per_frame"],atol=1e-8,rtol=1e-8)
    assert max(differences)<1e-8
    return dict(molecule=mol,split=split_name,models=len(records),frames=len(xyz),max_delta=float(max(differences)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--root",required=True,type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    checks=[]
    for mol in ("ethanol","aspirin"):
        for original in (True,False):
            checks.append(check(args.root,args.data,mol,original))
            print(checks[-1],flush=True)
    atomic(args.root/"mixed_verification.json",checks)

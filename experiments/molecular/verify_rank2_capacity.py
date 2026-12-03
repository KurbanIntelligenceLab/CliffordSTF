"""Independently rescore the equal-size potentials by explicitly enumerating neighbor pairs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from reviewer_angular_control import features


def designs(pos,z):
    # Enumerate every distinct j,k pair around center i.
    direction=pos[:,None,:,:]-pos[:,:,None,:]
    r=direction.norm(dim=-1)
    unit=direction/r.clamp_min(1e-12)[...,None]
    cutoff=(.5+.5*torch.cos(torch.pi*r/6))*((r>0)&(r<6))
    radial=torch.exp(-.5*((r[...,None]-torch.linspace(.5,5.5,8))/.65)**2)*cutoff[...,None]
    cos=torch.einsum("bijd,bikd->bijk",unit,unit)
    other=~torch.eye(len(z),dtype=torch.bool)
    parts=[]
    for elem in (1,6,8):
        kweight=other*(z==elem)*cutoff[:,:,None,:]
        count=kweight.sum(-1).expand_as(r)
        linear=(cos*kweight*r[:,:,None,:]/6).sum(-1)
        parts.append(torch.stack([count,linear],-1))
    extras=torch.stack(parts,-2)
    vec=radial[...,None,None]*extras[:,:,:,None,:,:]
    energies=[]
    for first in (1,6,8):
        for second in (1,6,8):
            center_pair=(z==first)[:,None]&(z==second)[None,:]
            energies.append((vec*center_pair[None,:,:,None,None,None]).sum((1,2)).flatten(1))
    old=features(pos,z,True)[0]
    return torch.cat([old,torch.cat(energies,-1)],-1)


def check(root,data,mol,source):
    fresh=source=="confirmation"
    selection=json.loads((root/"capacity_selection.json").read_text())["selection"][mol]
    metric_files=(root/"capacity_confirmation"/f"{mol}.json")
    saved=json.loads(metric_files.read_text()) if fresh else {}
    with np.load(data/f"{'confirmation' if fresh else 'matched'}_{mol}.npz") as d:
        subset=slice(None) if fresh else slice(1000,None)
        z=torch.tensor(d["z"])
        pos,e,f=(torch.tensor(d[k][subset]) for k in ("coords","e","f"))
        ids=d["ids"] if fresh else d["ids"][0,1000:]
    if fresh:
        np.testing.assert_array_equal(saved["ids"],ids)
    grid=torch.arange(504).reshape(72,7)
    base=grid[:,[0,1,3,5]].flatten()
    ix={"p1_p2":torch.arange(504),"count":torch.cat((base,torch.arange(504,936,2))),
        "weighted_p1":torch.cat((base,torch.arange(505,936,2)))}
    rows=[];weights=[];bias=[]
    arms=(selection["control"],"p1_p2") if fresh else ("count","weighted_p1")
    for arm in arms:
        for seed in range(1,5):
            file=root/("conservative_ridge" if arm=="p1_p2" else "capacity_controls")/mol/str(seed)/f"{arm}.json"
            state=json.loads(file.read_text())
            assert hashlib.sha256(file.read_bytes()).hexdigest()==selection["weight_file_sha256"][str(file.relative_to(root))]
            result=next(r for r in saved["results"] if r["arm"]==arm and r["seed"]==seed) if fresh else state
            w=torch.zeros(936,dtype=torch.float64)
            w[ix[arm]]=torch.tensor(state["weight"],dtype=torch.float64)
            weights.append(w);bias.append(state["bias"]);rows.append(result)
    weights=torch.stack(weights).T
    bias=torch.tensor(bias,dtype=torch.float64)
    energy_error=[];force_error=[]
    for start in range(0,len(pos),8):
        x=pos[start:start+8].requires_grad_()
        prediction=designs(x,z)@weights+bias
        gradients=torch.autograd.grad(prediction.sum(0),x,
            grad_outputs=torch.eye(len(rows),dtype=torch.float64),is_grads_batched=True)[0]
        energy_error.append((prediction.detach().T-e[start:start+len(x)]).abs())
        force_error.append((-gradients-f[start:start+len(x)]).abs().mean((2,3)))
    ed=torch.cat(energy_error,1).numpy();fd=torch.cat(force_error,1).numpy()
    deviations=[]
    for r,errors_e,errors_f in zip(rows,ed,fd):
        deviations.extend([abs(errors_e.mean()-r["energy_mae"]),abs(errors_f.mean()-r["force_mae"])])
        if fresh:
            np.testing.assert_allclose(errors_e,r["energy_mae_per_frame"],atol=1e-8,rtol=1e-8)
            np.testing.assert_allclose(errors_f,r["force_mae_per_frame"],atol=1e-8,rtol=1e-8)
    assert max(deviations)<1e-8
    return dict(molecule=mol,set=source,records=len(rows),test_frames=len(ids),
                ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),maximum_metric_discrepancy=max(deviations))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    result=[]
    for molecule in ("ethanol","aspirin"):
        for source in ("matched","confirmation"):
            result.append(check(args.root,args.data,molecule,source))
            print(result[-1],flush=True)
    path=args.root/"capacity_verification.json"
    temp=path.with_suffix(".partial")
    temp.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n");temp.replace(path)

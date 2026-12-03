"""Reload the sparse compact-STF implementation on every molecular confirmation frame."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cliffordstf.models.pooled_energy import MixedPooledAngularEnergy
from rank2_molecular_screen import make_basis
from rank2_screen_splits import MOLECULES


def verify(root,anchor_data,screen_data,mol,rank3=False):
    anchor=mol in ("ethanol","aspirin") and not rank3
    prefix="screen3" if rank3 else ("confirmation2" if anchor else "screen")
    with np.load((anchor_data if anchor else screen_data)/f"{prefix}_{mol}.npz") as d:
        section=slice(None) if anchor else slice(1000,None)
        xyz,e,f=(torch.from_numpy(d[k][section]) for k in ("coords","e","f"))
        z=torch.from_numpy(d["z"]).long()
    if anchor:
        reference=json.loads((root/"mixed_confirmation"/f"{mol}.json").read_text())["records"]
    # All architectures saw identical positions and sparse edge lists.
    batch_size=10
    batches=[]
    for coords in xyz.split(batch_size):
        disp=coords[:,None]-coords[:,:,None]
        r2=disp.square().sum(-1)
        bi,target,src=((r2>0)&(r2<36)).nonzero(as_tuple=True)
        edges=torch.stack([bi*len(z)+src,bi*len(z)+target])
        batches.append((coords,edges))
    s=len(torch.unique(z))
    channels=1+(6 if rank3 else 4)*s
    grid=np.arange(s*s*8*channels).reshape(-1,channels)
    base=grid[:,:1+s].ravel()
    linear=grid[:,1+s:1+2*s].ravel()
    quad=grid[:,1+2*s:1+3*s].ravel()
    count=grid[:,1+3*s:1+4*s].ravel()
    row=[]
    arms=("lower_720","independent","mix_75") if mol=="ethanol" else ("lower_720","independent")
    if rank3:
        arms=("radial_quadrupole","octupole")
    for arm in arms:
        for seed in range(1,5):
            folder="rank3_screen" if rank3 else ("mixed_fits" if anchor else "molecular_screen")
            state=json.loads((root/folder/mol/str(seed)/f"{arm}.json").read_text())
            expected=(next(rec for rec in reference if (rec["arm"],rec["seed"])==(arm,seed))
                      if anchor else state["test"])
            head=MixedPooledAngularEnergy.from_ridge(state).requires_grad_(False)
            assert sum(p.numel() for p in head.parameters())==state["features"]+1
            pred_e=[];pred_f=[]
            for b,(coords,edges) in enumerate(batches):
                p=coords.reshape(-1,3).requires_grad_()
                batch=torch.arange(len(coords)).repeat_interleave(len(z))
                energy=head(z.repeat(len(coords)),p,edges,batch,len(coords))
                grad=torch.autograd.grad(energy.sum(),p)[0].reshape(coords.shape)
                if b==0:
                    # Independently enumerate triplets and differentiate the scalar energy.
                    w=torch.from_numpy(np.asarray(state["weight"]))
                    full=torch.zeros(grid.size,dtype=w.dtype)
                    full[base]=w[:len(base)]
                    remaining=w[len(base):]
                    if rank3:
                        full[linear]=remaining[:len(linear)]
                        full[quad]=remaining[len(linear):2*len(linear)]
                        block=5 if arm=="octupole" else 4
                        full[grid[:,1+block*s:1+(block+1)*s].ravel()]=remaining[2*len(linear):]
                    elif arm.startswith("mix_"):
                        alpha=state["mix_fraction"]
                        full[linear]=(1-alpha)*remaining
                        full[quad]=alpha*remaining
                    else:
                        full[linear]=remaining[:len(linear)]
                        full[quad if arm=="independent" else count]=remaining[len(linear):]
                    pos=coords.detach().requires_grad_()
                    dense=torch.vmap(make_basis(z,True,rank3))(pos)@full+state["bias"]
                    dense_grad=torch.autograd.grad(dense.sum(),pos)[0]
                    probe_delta=float((dense_grad-grad).abs().max())
                    torch.testing.assert_close(dense,energy,atol=2e-7,rtol=1e-12)
                    assert probe_delta<2e-7
                pred_e.append(energy.detach());pred_f.append(-grad)
            de=(torch.cat(pred_e)-e).abs().numpy()
            df=(torch.cat(pred_f)-f).abs().mean((1,2)).numpy()
            err_e=float(abs(de-expected["energy_mae_per_frame"]).max())
            err_f=float(abs(df-expected["force_mae_per_frame"]).max())
            assert max(err_e,err_f)<2e-7,(mol,seed,arm,err_e,err_f)
            row.append(dict(molecule=mol,seed=seed,arm=arm,frames=len(e),
                energy_mae=float(de.mean()),force_mae=float(df.mean()),force_component_delta_probe=probe_delta,
                max_frame_energy_error_delta=err_e,max_frame_force_mae_delta=err_f))
    return row


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","anchor-data","screen-data"):
        parser.add_argument("--"+arg,required=True,type=Path)
    parser.add_argument("--rank3",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    result=[]
    for molecule in ("ethanol","aspirin",*MOLECULES):
        result.extend(verify(args.root,args.anchor_data,args.screen_data,molecule,args.rank3))
        print(molecule,"sparse head scores verified",flush=True)
    filename="rank3_head_verification.json" if args.rank3 else "mixed_head_verification.json"
    path=args.root/filename
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n");tmp.replace(path)

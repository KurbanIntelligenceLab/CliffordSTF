"""Compare equal-size additions to a fixed radial plus first-order energy basis."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rank2_conservative_ridge import columns, fit, make_descriptor


def descriptor_for(z):
    original=make_descriptor(z)
    types=(z[:,None]==torch.tensor([1,6,8])).double()
    pairs=torch.einsum("ia,jb->abij",types,types).reshape(9,-1)
    eye=torch.eye(len(z),dtype=torch.float64)
    centers=torch.linspace(.5,5.5,8).double()

    def descriptor(pos):
        d=pos[None,:,:]-pos[:,None,:]
        r=(d.square().sum(-1)+eye).sqrt()
        u=d/r[...,None]
        cutoff=(.5+.5*torch.cos(torch.pi*r/6))*((r<6)*(1-eye))
        radial=torch.exp(-.5*((r[...,None]-centers)/.65)**2)*cutoff[...,None]
        p0=(cutoff@types)[:,None,:]-cutoff[...,None]*types[None,:,:]
        wc=cutoff*r/6
        moment1=torch.einsum("ij,ijd,jc->icd",wc,u,types)
        p1_extra=torch.einsum("ijd,icd->ijc",u,moment1)-wc[...,None]*types[None,:,:]
        add=torch.stack((p0,p1_extra),-1)
        feats=pairs@(radial[...,None,None]*add[:,:,None,:,:]).reshape(len(z)**2,48)
        return torch.cat((original(pos)[:504],feats.flatten()))
    return descriptor


def arm_indices(arm):
    if arm=="p1_p2":
        return np.arange(504)
    extra=np.arange(504,936).reshape(-1,2)
    return np.r_[columns("p1"),extra[:,{"count":0,"weighted_p1":1}[arm]]]


def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(value,allow_nan=False)+"\n")
    tmp.replace(path)


def fit_controls(root, data, mol):
    with np.load(data/f"matched_{mol}.npz") as d:
        pos,e,f,ids,z=(d[k] for k in ("coords","e","f","ids","z"))
    desc=descriptor_for(torch.tensor(z))
    ef=np.empty((len(pos),936))
    ff=np.empty((len(pos),3*len(z),936))
    values=torch.vmap(desc)
    derivatives=torch.vmap(torch.func.jacfwd(desc))
    for start in range(0,len(pos),2):
        group=torch.tensor(pos[start:start+2])
        ef[start:start+2]=values(group).numpy()
        ff[start:start+2]=-derivatives(group).flatten(2).transpose(1,2).numpy()
    lookup={int(v):k for k,v in enumerate(ids[0])}
    for arm in ("count","weighted_p1"):
        select=arm_indices(arm)
        assert len(select)==504
        x = np.ascontiguousarray(ef[:,select])
        df = np.ascontiguousarray(ff[:,:,select])
        for seed,index in enumerate(ids,1):
            path=root/"capacity_controls"/mol/str(seed)/f"{arm}.json"
            if path.exists():
                continue
            split=np.array([lookup[i] for i in index])
            fitted=fit(x,df,e,f,split)
            fitted.update(molecule=mol,seed=seed,arm=arm,features=504,
                split_sha256=hashlib.sha256(index.tobytes()).hexdigest())
            atomic(path,fitted)
            print(mol,seed,arm,"validation",fitted["validation_force_mae"],flush=True)


def conditioning(root,data,mol):
    with np.load(data/f"matched_{mol}.npz") as archive:
        pos,e,f,ids,z=(archive[k] for k in ("coords","e","f","ids","z"))
    desc=descriptor_for(torch.from_numpy(z))
    energies=torch.vmap(desc)
    derivatives=torch.vmap(torch.func.jacfwd(desc))
    phi=np.empty((1000,936))
    jac=np.empty((1000,3*len(z),936))
    for start in range(0,1000,2):
        group=torch.from_numpy(pos[start:start+2])
        phi[start:start+2]=energies(group).numpy()
        jac[start:start+2]=derivatives(group).flatten(2).transpose(1,2).numpy()
    lookup={v:i for i,v in enumerate(ids[0,:1000])}
    rows=[]
    for seed,index in enumerate(ids,1):
        train=np.array([lookup[i] for i in index[:900]])
        x=phi[train]-phi[train].mean(0)
        x/=e[train].std()
        df=jac[train].reshape(-1,936)/np.sqrt((f[train]**2).mean())
        gram=x.T@x/len(x)+df.T@df/len(df)
        for arm in ("count","weighted_p1","p1_p2"):
            selection=arm_indices(arm)
            folder="conservative_ridge" if arm=="p1_p2" else "capacity_controls"
            state=json.loads((root/folder/mol/str(seed)/f"{arm}.json").read_text())
            penalty=state["ridge"]
            g=gram[np.ix_(selection,selection)]
            scale=np.sqrt(np.maximum(np.diag(g),0)).clip(1e-8)
            eig=np.linalg.eigvalsh(g/scale[:,None]/scale[None,:])
            assert eig.min()>-1e-9*eig.max()
            eig=eig.clip(0)
            rows.append(dict(molecule=mol,seed=seed,arm=arm,features=len(eig),ridge=penalty,
                effective_degrees_of_freedom=float(np.sum(eig/(eig+penalty))),
                columns_with_variation=int((np.diag(g)>1e-16).sum())))
    atomic(root/"capacity_conditioning"/f"{mol}.json",rows)


def freeze(root):
    selection={}
    for mol in ("ethanol","aspirin"):
        paths={arm:[root/("conservative_ridge" if arm=="p1_p2" else "capacity_controls")/
                    mol/str(seed)/f"{arm}.json" for seed in range(1,5)]
               for arm in ("count","weighted_p1","p1_p2")}
        val={arm:np.mean([json.loads(p.read_text())["validation_force_mae"] for p in files])
             for arm,files in paths.items()}
        best=min(("count","weighted_p1"),key=val.get)
        selection[mol]=dict(control=best,validation_force_mae=val,
            weight_file_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                                for files in paths.values() for p in files})
    spec=dict(relative_force_gain=.05,maximum_relative_energy_increase=.05,required_molecules=2,
        primary="Force MAE averaged over the four fixed weights per molecule",
        frame_recipe="PCG64 seed 20261202, 1000 without replacement excluding the 2000 matched and 1536 standardized protocol frames",
        selection=selection)
    path=root/"capacity_selection.json"
    if path.exists():
        assert json.loads(path.read_text())==spec
    else:
        atomic(path,spec)


def confirm(root, data, mol):
    frozen=json.loads((root/"capacity_selection.json").read_text())["selection"][mol]
    for filename,digest in frozen["weight_file_sha256"].items():
        assert hashlib.sha256((root/filename).read_bytes()).hexdigest()==digest
    with np.load(data/f"confirmation_{mol}.npz") as d:
        pos,e,f,z,ids=(d[k] for k in ("coords","e","f","z","ids"))
    with np.load(data/f"matched_{mol}.npz") as d:
        assert not np.intersect1d(ids,d["ids"]).size and len(np.unique(ids))==1000
    desc=descriptor_for(torch.tensor(z))
    results=[]
    for arm in (frozen["control"],"p1_p2"):
        for seed in range(1,5):
            folder="conservative_ridge" if arm=="p1_p2" else "capacity_controls"
            state=json.loads((root/folder/mol/str(seed)/f"{arm}.json").read_text())
            v=torch.zeros(936,dtype=torch.float64)
            v[arm_indices(arm)]=torch.tensor(state["weight"],dtype=torch.float64)
            def energy(x):
                return desc(x)@v+state["bias"]
            evaluate=torch.vmap(torch.func.grad_and_value(energy))
            preds=[evaluate(torch.tensor(group)) for group in np.array_split(pos,125)]
            g,energy_pred=(torch.cat(arr).numpy() for arr in zip(*preds))
            force_err=(-g-f)
            energy_err=energy_pred-e
            results.append(dict(molecule=mol,seed=seed,arm=arm,energy_mae=float(abs(energy_err).mean()),
                force_mae=float(abs(force_err).mean()),force_rmse=float(np.sqrt(np.mean(force_err**2))),
                force_mae_per_frame=abs(force_err).mean((1,2)).tolist(),
                energy_mae_per_frame=abs(energy_err).tolist()))
    atomic(root/"capacity_confirmation"/f"{mol}.json",dict(ids=ids.tolist(),results=results))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["fit","confirm","conditioning"])
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(3)
    for molecule in ("ethanol","aspirin"):
        {"fit":fit_controls,"confirm":confirm,"conditioning":conditioning}[args.action](args.root,args.data,molecule)
    if args.action=="fit":
        freeze(args.root)

"""Fit conservative mixtures of the distance-weighted dipole and quadrupole features."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rank2_conservative_ridge import columns, fit
from rank2_matched_capacity import arm_indices, atomic, descriptor_for

MOLECULES = ("ethanol","aspirin")
GRID = {"mix_25":0.25, "mix_50":0.5, "mix_75":0.75}
BASE = columns("p1")
QUAD = np.arange(504).reshape(72,7)[:,[2,4,6]].ravel()
DIPOLE = np.arange(505,936,2)
COUNT = np.arange(504,936,2)


def design(features, arm):
    base = features[...,BASE]
    low = features[...,DIPOLE]
    if arm in GRID:
        fraction = GRID[arm]
        extra = (1-fraction)*low + fraction*features[...,QUAD]
        return np.concatenate([base,extra],axis=-1)
    last = QUAD if arm=="independent" else COUNT
    return np.concatenate([base,low,features[...,last]],axis=-1)


def canonical_weights(state):
    arm=state["arm"]
    w=np.asarray(state["weight"])
    output=np.zeros(936)
    if arm in ("weighted_p1","p1_p2"):
        output[arm_indices(arm)] = w
    else:
        output[BASE]=w[:288]
        if arm in GRID:
            a=GRID[arm]
            output[DIPOLE]=(1-a)*w[288:]
            output[QUAD]=a*w[288:]
        else:
            output[DIPOLE]=w[288:504]
            output[QUAD if arm=="independent" else COUNT]=w[504:]
    return output


def path_for(root,mol,seed,arm):
    folder={"weighted_p1":"capacity_controls","p1_p2":"conservative_ridge"}.get(arm,"mixed_fits")
    return root/folder/mol/str(seed)/f"{arm}.json"


def fit_options(data,root,mol):
    with np.load(data/f"matched_{mol}.npz") as d:
        xyz,e,f,ids,z=(d[k] for k in ("coords","e","f","ids","z"))
    desc=descriptor_for(torch.from_numpy(z))
    values=torch.vmap(desc)
    gradients=torch.vmap(torch.func.jacfwd(desc))
    phi=np.empty((len(xyz),936))
    forces=np.empty((len(xyz),3*len(z),936))
    for start in range(0,len(xyz),2):
        group=torch.from_numpy(xyz[start:start+2])
        phi[start:start+2]=values(group).numpy()
        forces[start:start+2]=-gradients(group).flatten(2).transpose(1,2).numpy()
    lookup={i:k for k,i in enumerate(ids[0])}
    for arm in (*GRID,"independent","lower_720"):
        x=np.ascontiguousarray(design(phi,arm))
        grad=np.ascontiguousarray(design(forces,arm))
        for seed,index in enumerate(ids,1):
            p=path_for(root,mol,seed,arm)
            if p.exists():
                continue
            split=np.asarray([lookup[i] for i in index])
            state=fit(x,grad,e,f,split)
            state.update(arm=arm,molecule=mol,seed=seed,features=x.shape[-1],
                split_sha256=hashlib.sha256(index.tobytes()).hexdigest())
            if arm in GRID:
                state["mix_fraction"]=GRID[arm]
            # Independent check of how the shared coefficients expand in the full space.
            w=canonical_weights(state)
            np.testing.assert_allclose(phi[:2]@w,x[:2]@state["weight"],atol=1e-8,rtol=1e-10)
            np.testing.assert_allclose(forces[:2]@w,grad[:2]@state["weight"],atol=1e-8,rtol=1e-10)
            atomic(p,state)
            print(mol,seed,arm,"validation",state["validation_force_mae"],flush=True)


def freeze(root):
    result={}
    for mol in MOLECULES:
        endpoint=("weighted_p1","p1_p2")
        arms=(*endpoint,*GRID,"independent","lower_720")
        val={}
        digests={}
        for arm in arms:
            files=[path_for(root,mol,seed,arm) for seed in range(1,5)]
            val[arm]=float(np.mean([json.loads(p.read_text())["validation_force_mae"] for p in files]))
            for p in files:
                digests[str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
        result[mol]=dict(best_endpoint=min(endpoint,key=val.get),
            mixed_504=min((*endpoint,*GRID),key=val.get),mean_validation_force_mae=val,
            weight_sha256=digests)
    destination=root/"mixed_selection.json"
    if destination.exists():
        assert result==json.loads(destination.read_text())
    else:
        atomic(destination,result)


def confirm(data,root,mol):
    frozen=json.loads((root/"mixed_selection.json").read_text())[mol]
    for path,digest in frozen["weight_sha256"].items():
        assert hashlib.sha256((root/path).read_bytes()).hexdigest()==digest
    with np.load(data/f"confirmation2_{mol}.npz") as d:
        xyz,e,f,z,ids=(d[k] for k in ("coords","e","f","z","ids"))
    for name in ("matched","confirmation"):
        with np.load(data/f"{name}_{mol}.npz") as d:
            assert not np.intersect1d(d["ids"],ids).size
    assert len(np.unique(ids))==1000
    rows=[]
    for arm in dict.fromkeys(("weighted_p1","p1_p2",frozen["mixed_504"],"independent","lower_720")):
        for seed in range(1,5):
            state=json.loads(path_for(root,mol,seed,arm).read_text())
            w=torch.from_numpy(canonical_weights(state))
            desc=descriptor_for(torch.from_numpy(z))
            def energy(p):
                return desc(p)@w+state["bias"]
            scorer=torch.vmap(torch.func.grad_and_value(energy))
            values=[scorer(torch.from_numpy(x)) for x in np.array_split(xyz,125)]
            g,pred=(torch.cat(v).numpy() for v in zip(*values))
            de=abs(pred-e);df=abs(-g-f).mean((1,2))
            rows.append(dict(molecule=mol,seed=seed,arm=arm,energy_mae=float(de.mean()),
                force_mae=float(df.mean()),force_mae_per_frame=df.tolist(),energy_mae_per_frame=de.tolist()))
    atomic(root/"mixed_confirmation"/f"{mol}.json",dict(ids=ids.tolist(),records=rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("fit","confirm"))
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(3)
    for molecule in MOLECULES:
        (fit_options if args.action=="fit" else confirm)(args.data,args.root,molecule)
    if args.action=="fit":
        freeze(args.root)

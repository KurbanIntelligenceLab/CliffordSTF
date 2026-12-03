"""Evaluate the same two conservative feature families across rMD17 molecules."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rank2_conservative_ridge import fit
from rank2_matched_capacity import atomic
from rank2_screen_splits import MOLECULES


ARMS=("lower_720","independent")  # Names of the original three-species fits.


def indices(nspecies,arm,rank3=False):
    # Columns per center type, first neighbor type and radial bin.
    k=1+(6 if rank3 else 4)*nspecies
    rows=np.arange(nspecies**2*8*k).reshape(-1,k)
    common=rows[:,:1+nspecies].ravel()
    weighted=rows[:,1+nspecies:1+2*nspecies].ravel()
    if rank3:
        quadrupole=rows[:,1+2*nspecies:1+3*nspecies].ravel()
        base=np.r_[common,weighted,quadrupole]
        if arm=="independent":
            return base
        block={"radial_quadrupole":4,"octupole":5}[arm]
        return np.r_[base,rows[:,1+block*nspecies:1+(block+1)*nspecies].ravel()]
    high=2 if arm=="independent" else 3
    extra=rows[:,1+high*nspecies:1+(high+1)*nspecies].ravel()
    return np.r_[common,weighted,extra]


def make_basis(z,explicit,rank3=False):
    elements=torch.unique(z,sorted=True)
    types=(z[:,None]==elements).double()
    s=len(elements)
    pairs=torch.einsum("ia,jb->abij",types,types).reshape(s*s,-1)
    eye=torch.eye(len(z),dtype=torch.float64)
    centers=torch.linspace(.5,5.5,8,dtype=torch.float32).double()
    def evaluate(pos):
        vector=pos[None,:,:]-pos[:,None,:]
        r=(vector.square().sum(-1)+eye).sqrt()
        u=vector/r[...,None]
        c=(.5+.5*torch.cos(torch.pi*r/6))*((r<6)*(1-eye))
        radial=torch.exp(-.5*((r[...,None]-centers)/.65).square())*c[...,None]
        if explicit:
            cosine=torch.einsum("ijd,ikd->ijk",u,u)
            mask=c[:,None,:,None]*types[None,None,:,:]*(1-eye)[None,:,:,None]
            p1=(cosine[...,None]*mask).sum(2)
            wp1=(cosine[...,None]*mask*(r/6)[:,None,:,None]).sum(2)
            p2=((1.5*cosine.square()-.5)[...,None]*mask).sum(2)
            count=mask.sum(2)
            if rank3:
                weighted_p2=((1.5*cosine.square()-.5)[...,None]*mask*(r/6)[:,None,:,None]).sum(2)
                p3=((2.5*cosine.pow(3)-1.5*cosine)[...,None]*mask).sum(2)
        else:
            diagonal=c[...,None]*types[None,:,:]
            totals=c@types
            count=totals[:,None,:]-diagonal
            vectors=torch.einsum("ij,ijd,jc->icd",c,u,types)
            weighted=torch.einsum("ij,ijd,jc->icd",c*r/6,u,types)
            tensor=torch.einsum("ij,ijd,ije,jc->icde",c,u,u,types)
            p1=torch.einsum("ijd,icd->ijc",u,vectors)-diagonal
            wp1=torch.einsum("ijd,icd->ijc",u,weighted)-diagonal*(r/6)[...,None]
            p2=1.5*torch.einsum("ijd,icde,ije->ijc",u,tensor,u)-.5*totals[:,None,:]-diagonal
            if rank3:
                wc=c*r/6
                wt=torch.einsum("ij,ijd,ije,jc->icde",wc,u,u,types)
                weighted_p2=1.5*torch.einsum("ijd,icde,ije->ijc",u,wt,u)-.5*(wc@types)[:,None,:]-diagonal*(r/6)[...,None]
                third=torch.einsum("ij,ijd,ije,ijf,jc->icdef",c,u,u,u,types)
                p3=2.5*torch.einsum("ijd,ije,ijf,icdef->ijc",u,u,u,third)-1.5*(p1+diagonal)-diagonal
        extra=(weighted_p2,p3) if rank3 else ()
        angular=torch.cat((torch.ones_like(r)[...,None],p1,wp1,p2,count,*extra),-1)
        products=(radial[...,None]*angular[:,:,None,:]).reshape(len(z)**2,-1)
        return (pairs@products).flatten()
    return evaluate


def score(xyz,e,f,z,states,rank3=False):
    nspecies=len(np.unique(z))
    size=nspecies**2*8*(1+(6 if rank3 else 4)*nspecies)
    coeff=np.zeros((size,len(states)))
    for i,state in enumerate(states):
        coeff[indices(nspecies,state["arm"],rank3),i]=state["weight"]
    w=torch.from_numpy(coeff)
    bias=torch.tensor([s["bias"] for s in states],dtype=torch.float64)
    seeds=torch.eye(len(states),dtype=torch.float64)
    basis=[torch.vmap(make_basis(torch.from_numpy(z),explicit,rank3)) for explicit in (False,True)]
    energy_error=[];force_error=[]
    max_energy=max_force=0.
    for start in range(0,len(xyz),6):
        pos=torch.from_numpy(xyz[start:start+6]).requires_grad_()
        predictions=[]
        for method in basis:
            pred=method(pos)@w+bias
            gradient=torch.autograd.grad(pred.sum(0),pos,grad_outputs=seeds,is_grads_batched=True)[0]
            predictions.append((pred.detach().T,-gradient.detach()))
        (energy,force),(alt_energy,alt_force)=predictions
        max_energy=max(max_energy,float((energy-alt_energy).abs().max()))
        max_force=max(max_force,float((force-alt_force).abs().max()))
        de=energy-torch.from_numpy(e[start:start+len(pos)])
        df=force-torch.from_numpy(f[start:start+len(pos)])
        energy_error.append(de.abs().numpy())
        force_error.append(df.abs().mean((2,3)).numpy())
    assert max(max_energy,max_force)<5e-7, (max_energy,max_force)
    ed,fd=np.concatenate(energy_error,1),np.concatenate(force_error,1)
    return [dict(energy_mae=float(v.mean()),force_mae=float(u.mean()),
                 energy_mae_per_frame=v.tolist(),force_mae_per_frame=u.tolist())
            for v,u in zip(ed,fd)],dict(max_energy_delta=max_energy,max_force_component_delta=max_force)


def check_anchors(data,root):
    report=[]
    for mol in ("ethanol","aspirin"):
        with np.load(data/f"confirmation2_{mol}.npz") as d:
            xyz,e,f,z=(d[k] for k in ("coords","e","f","z"))
        states=[json.loads((root/"mixed_fits"/mol/str(seed)/f"{arm}.json").read_text())
                for arm in ARMS for seed in range(1,5)]
        prior=json.loads((root/"mixed_confirmation"/f"{mol}.json").read_text())["records"]
        scores,checks=score(xyz,e,f,z,states)
        for state,scored in zip(states,scores):
            saved=next(v for v in prior if (v["seed"],v["arm"])==(state["seed"],state["arm"]))
            for key in ("energy_mae_per_frame","force_mae_per_frame"):
                np.testing.assert_allclose(scored[key],saved[key],atol=1e-8,rtol=1e-9)
        report.append(dict(molecule=mol,**checks))
    atomic(root/"screen_anchor_check.json",report)


def screen(data,root,mol,rank3=False):
    prefix="screen3" if rank3 else "screen"
    folder="rank3_screen" if rank3 else "molecular_screen"
    arms=("radial_quadrupole","octupole") if rank3 else ARMS
    with np.load(data/f"{prefix}_{mol}.npz") as d:
        xyz,e,f,ids,z=(d[k] for k in ("coords","e","f","ids","z"))
    nspecies=len(np.unique(z))
    size=nspecies**2*8*(1+(6 if rank3 else 4)*nspecies)
    outputs=[root/folder/mol/str(seed)/f"{arm}.json" for arm in arms for seed in range(1,5)]
    def ready(p):
        return p.exists() and "test" in json.loads(p.read_text())
    baseline_path=root/"rank3_base"/f"{mol}.json"
    if all(ready(p) for p in outputs) and (not rank3 or baseline_path.exists()):
        return
    if any(not p.exists() for p in outputs):
        desc=make_basis(torch.from_numpy(z),False,rank3)
        values=torch.vmap(desc)
        gradients=torch.vmap(torch.func.jacfwd(desc))
        phi=np.empty((1000,size))
        jac=np.empty((1000,3*len(z),size))
        for start in range(0,1000,2):
            x=torch.from_numpy(xyz[start:start+2])
            phi[start:start+2]=values(x).numpy()
            jac[start:start+2]=-gradients(x).flatten(2).transpose(1,2).numpy()
        lookup={i:k for k,i in enumerate(ids[0,:1000])}
        for arm in arms:
            c=indices(nspecies,arm,rank3)
            x=np.ascontiguousarray(phi[:,c])
            df=np.ascontiguousarray(jac[:,:,c])
            for seed,row_ids in enumerate(ids,1):
                p=root/folder/mol/str(seed)/f"{arm}.json"
                if p.exists():continue
                dev=np.asarray([lookup[i] for i in row_ids[:1000]])
                # The fit helper predicts on the supplied final indices. Reuse validation
                # here so no confirmation geometry or label enters fitting or selection.
                state=fit(x,df,e[:1000],f[:1000],np.r_[dev,dev[900:]])
                state={k:state[k] for k in ("weight","bias","ridge","validation_force_mae")}
                state.update(molecule=mol,arm=arm,seed=seed,elements=np.unique(z).tolist(),
                    features=len(c),split_sha256=hashlib.sha256(row_ids.tobytes()).hexdigest())
                atomic(p,state)
        del x,df,phi,jac
    states=[json.loads(p.read_text()) for p in outputs]
    base_states=[]
    if rank3:
        base_folder="mixed_fits" if mol in ("ethanol","aspirin") else "molecular_screen"
        for seed in range(1,5):
            base_path=root/base_folder/mol/str(seed)/"independent.json"
            base=json.loads(base_path.read_text())
            base_states.append(base)
    scores,checks=score(xyz[1000:],e[1000:],f[1000:],z,states+base_states,rank3)
    if rank3:
        atomic(baseline_path,[dict(seed=base["seed"],scores=scored) for base,scored in zip(base_states,scores[len(states):])])
    digest=hashlib.sha256(ids[0,1000:].tobytes()).hexdigest()
    for p,state,scores_i in zip(outputs,states,scores):
        state.update(test=scores_i,verification=checks,test_ids_sha256=digest)
        atomic(p,state)
    print(mol,'features',states[0]["features"],'MAE lower, mixed',
          [float(np.mean([state["test"]["force_mae"] for state in states if state["arm"]==a])) for a in arms],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--check-anchors",action="store_true")
    parser.add_argument("--rank3",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(3)
    if args.check_anchors:
        check_anchors(args.data,args.root)
    else:
        molecules=("ethanol","aspirin",*MOLECULES) if args.rank3 else MOLECULES
        for molecule in molecules:
            screen(args.data,args.root,molecule,args.rank3)

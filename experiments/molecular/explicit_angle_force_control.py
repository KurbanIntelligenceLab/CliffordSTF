"""Fit a simple non-Clifford angular control on the original matched rMD17 splits."""
import json
from pathlib import Path
import numpy as np
import torch


def features(pos,z,angular,*,radial_centers=None):
    # Features are type-pair-resolved smooth radial sums. The angular version augments
    # each directed edge with sums of P1 and P2 of its angles to other neighbours.
    d=pos[:,None,:,:]-pos[:,:,None,:]
    radii=d.norm(dim=-1)
    valid=(radii>0)&(radii<6)
    unit=d/radii.clamp_min(1e-12)[...,None]
    cutoff=(.5+.5*torch.cos(torch.pi*radii/6))*valid
    if radial_centers is None:
        radial_centers=torch.linspace(.5,5.5,8,device=d.device)
    radial=torch.exp(-.5*((radii[...,None]-radial_centers)/.65)**2)*cutoff[...,None]
    angular_weights=[torch.ones_like(radii)]
    if angular:
        cos=torch.einsum('bijc,bikc->bijk',unit,unit).clamp(-1,1)
        different=~torch.eye(len(z),dtype=torch.bool,device=d.device)
        for element in (1,6,8):
            mask=cutoff[:,:,None,:]*different*(z==element)
            angular_weights.extend([(cos*mask).sum(-1),((1.5*cos.square()-.5)*mask).sum(-1)])
    weights=radial[...,None]*torch.stack(angular_weights,-1)[...,None,:]
    ener=[];force=[]
    for a in (1,6,8):
        for b in (1,6,8):
            w=weights*((z==a)[:,None]&(z==b)[None,:])[None,:,:,None,None]
            ener.append(w.sum((1,2)).flatten(1))
            force.append(torch.einsum('bijrw,bijc->bicrw',w,unit).flatten(3))
    return torch.cat(ener,-1),torch.cat(force,-1)


def ridge(x,y,train,val,test,intercept,*,return_parameters=False):
    x,y=x.flatten(1,-2) if x.ndim>3 else x,y
    a=x[train].reshape(-1,x.shape[-1]); b=y[train].reshape(-1)
    xm=a.mean(0) if intercept else 0.
    ym=b.mean() if intercept else 0.
    a=a-xm
    scale=a.square().mean(0).sqrt().clamp_min(1e-8)
    a=a/scale
    n=len(b)
    gram=a.T@a/n
    rhs=a.T@(b-ym)/n
    best=None
    for lam in (1e-6,1e-4,1e-2):
        coef=torch.linalg.solve(gram+lam*torch.eye(len(rhs),device=x.device,dtype=x.dtype),rhs)/scale
        pred=(x[val]-xm)@coef+ym
        metric=float((pred.reshape(-1)-y[val].reshape(-1)).abs().mean())
        if best is None or metric<best[0]:
            best=(metric,lam,coef)
    h=(x[test]-xm)@best[2]+ym
    output=h.reshape(y[test].shape),best[1]
    if return_parameters:
        bias=float(ym-xm@best[2]) if intercept else 0.
        return (*output, {"weight":best[2].tolist(),"bias":bias})
    return output


def main():
    rows=[]
    for mol in ('ethanol','aspirin'):
        with np.load(mol+'.npz') as d:
            z=torch.tensor(d['nuclear_charges'],device='cuda')
            states=[torch.load(Path('manuscript250')/mol/str(seed)/'full/best.pt',map_location='cpu',weights_only=True)['split_ids'] for seed in (1,2,3,4)]
            ids=states[0].numpy()
            pos=torch.tensor(d['coords'][ids],device='cuda',dtype=torch.float64)
            e=torch.tensor(d['energies'][ids],device='cuda',dtype=torch.float64).flatten()
            f=torch.tensor(d['forces'][ids],device='cuda',dtype=torch.float64)
        lookup={v:i for i,v in enumerate(ids.tolist())}
        for angular in (False,True):
            ef,ff=zip(*(features(group,z,angular) for group in pos.split(20)))
            ef,ff=torch.cat(ef),torch.cat(ff)
            for seed,state in enumerate(states,1):
                train,val,test=torch.tensor([lookup[i] for i in state.tolist()],device='cuda').split([900,100,1000])
                pe,le=ridge(ef,e,train,val,test,True)
                pf,lf=ridge(ff,f,train,val,test,False)
                assert pe.shape==e[test].shape and pf.shape==f[test].shape and torch.isfinite(pf).all()
                rows.append(dict(molecule=mol,seed=seed,angular=angular,features=ef.shape[-1],
                                 energy_mae=float((pe-e[test]).abs().mean()),force_mae=float((pf-f[test]).abs().mean()),
                                 cosine=float(torch.nn.functional.cosine_similarity(pf,f[test],dim=-1).mean()),energy_ridge=le,force_ridge=lf))
    Path('explicit_angle_force_control.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    main()

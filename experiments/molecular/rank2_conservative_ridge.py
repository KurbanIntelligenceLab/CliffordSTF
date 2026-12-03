"""Fit a common scalar energy to energy and force labels on the archived splits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.linalg
import torch

from reviewer_angular_control import features


def make_descriptor(z):
    species = (z[:, None] == torch.tensor([1, 6, 8])).double()
    if not torch.all(species.sum(1) == 1):
        raise ValueError("This matched comparator supports H, C and O")
    pair_species = torch.einsum("ia,jb->abij", species, species).reshape(9, -1)
    eye = torch.eye(len(z), dtype=torch.float64)
    # These centers match the float32 linspace used inside the archived radial basis.
    centers = torch.linspace(.5, 5.5, 8).double()
    extra = (.5 + (torch.arange(24) + .5) * (5./24)).double()

    def descriptor(pos):
        d = pos[None, :, :] - pos[:, None, :]
        r = (d.square().sum(-1) + eye).sqrt()
        u = d / r[..., None]
        cutoff = (.5 + .5 * torch.cos(torch.pi*r/6)) * ((r < 6) * (1-eye))
        radial = torch.exp(-.5*((r[...,None]-centers)/.65)**2) * cutoff[...,None]
        radial_extra = torch.exp(-.5*((r[...,None]-extra)/.65)**2) * cutoff[...,None]
        count = cutoff @ species
        dipole = torch.einsum("ij,ijd,jc->icd", cutoff, u, species)
        moment2 = torch.einsum("ij,ijd,ije,jc->icde", cutoff, u, u, species)
        diagonal = cutoff[...,None] * species[None,:,:]
        p1 = torch.einsum("ijd,icd->ijc",u,dipole) - diagonal
        p2 = 1.5*torch.einsum("ijd,icde,ije->ijc",u,moment2,u) - .5*count[:,None,:] - diagonal
        angles = torch.cat((torch.ones_like(r)[...,None],torch.stack((p1,p2),-1).flatten(-2)),dim=-1)
        angular = (radial[...,None]*angles[...,None,:]).flatten(2)
        main = pair_species @ angular.reshape(-1,56)
        added = pair_species @ radial_extra.reshape(-1,24)
        return torch.cat((main.flatten(),added.flatten()))

    return descriptor


def columns(arm):
    grid = np.arange(504).reshape(72,7)
    if arm == "radial32":
        return np.r_[grid[:,0], np.arange(504,720)]
    which = {"radial":[0], "p1":[0,1,3,5], "p2":[0,2,4,6], "p1_p2":range(7)}
    return grid[:,which[arm]].ravel()


def solve_ridge(matrix, rhs):
    """Solve the positive-definite normal equations and check their residual."""
    # Explicit Fortran storage avoids a failing upper-triangle factorization in
    # the host Accelerate path for some large, verified positive-definite Grams.
    factor, status = scipy.linalg.lapack.dpotrf(np.asfortranarray(matrix), lower=1)
    if status == 0:
        solution, status = scipy.linalg.lapack.dpotrs(factor, rhs, lower=1)
    if status != 0:
        solution = np.linalg.solve(matrix, rhs)
    residual = np.linalg.norm(matrix @ solution - rhs) / max(np.linalg.norm(rhs), 1e-14)
    if residual > 1e-8 or not np.isfinite(residual):
        raise ArithmeticError(f"Ridge normal-equation relative residual is {residual:g}")
    return solution


def fit(ef, ff, energy, force, split):
    tr, va, te = np.split(split,[900,1000])
    mean_e, scale_e = energy[tr].mean(), energy[tr].std()
    scale_f = np.sqrt((force[tr]**2).mean())
    mean_phi = ef[tr].mean(0)
    x = (ef[tr]-mean_phi)/scale_e
    f = ff[tr].reshape(-1,ff.shape[-1])/scale_f
    gram = x.T@x/len(x) + f.T@f/len(f)
    rhs = x.T@((energy[tr]-mean_e)/scale_e)/len(x) + f.T@(force[tr].ravel()/scale_f)/len(f)
    best = None
    scale = np.sqrt(np.maximum(np.diag(gram),0)).clip(1e-8)
    reg_gram = gram/scale[:,None]/scale[None,:]
    for penalty in (1e-6,1e-4,1e-2):
        weights = solve_ridge(reg_gram + penalty*np.eye(len(scale)), rhs/scale)/scale
        score = np.abs(ff[va]@weights-force[va].reshape(len(va),-1)).mean()
        if best is None or score < best[0]:
            best = (score,penalty,weights)
    val_error, penalty, weights = best
    intercept = mean_e-mean_phi@weights
    e_pred = ef[te]@weights+intercept
    f_pred = (ff[te]@weights).reshape(force[te].shape)
    diff = f_pred-force[te]
    cosine = (f_pred*force[te]).sum(-1)/(np.linalg.norm(f_pred,axis=-1)*np.linalg.norm(force[te],axis=-1)).clip(1e-16)
    return dict(ridge=penalty, validation_force_mae=float(val_error),
                energy_mae=float(abs(e_pred-energy[te]).mean()),force_mae=float(abs(diff).mean()),
                force_rmse=float(np.sqrt((diff**2).mean())),cosine=float(cosine.mean()),
                net_force_max=float(abs(f_pred.sum(1)).max()), weight=weights.tolist(), bias=float(intercept))


def run(args,molecule):
    with np.load(args.data / f"matched_{molecule}.npz") as d:
        z,xyz,e,f,indices=(d[k] for k in ("z","coords","e","f","ids"))
    xyz_t=torch.as_tensor(xyz,dtype=torch.float64)
    z_t=torch.as_tensor(z)
    desc=make_descriptor(z_t)
    derivative=torch.func.jacfwd(desc)
    probe=xyz_t[0].clone().requires_grad_()
    value=desc(probe)
    ref=features(probe[None],z_t,True)[0].ravel()
    torch.testing.assert_close(value[:504],ref,atol=1e-10,rtol=1e-9)
    weights=torch.linspace(-.3,.7,504,dtype=torch.float64)
    first=torch.autograd.grad(value[:504]@weights,probe)[0]
    second=torch.autograd.grad(ref@weights,probe)[0]
    torch.testing.assert_close(first,second,atol=1e-9,rtol=1e-9)
    torch.testing.assert_close((derivative(probe.detach())[:504]*weights[:,None,None]).sum(0),second)
    dir_test=torch.sin(torch.arange(probe.numel(),dtype=torch.float64)).view_as(probe)
    dh=1e-5
    fd=(desc(probe.detach()+dh*dir_test)[:504]-desc(probe.detach()-dh*dir_test)[:504])/(2*dh)
    torch.testing.assert_close(fd@weights,(second*dir_test).sum(),atol=1e-7,rtol=1e-7)
    count=min(len(e),args.limit or len(e))
    ef=np.empty((count,720))
    ff=np.empty((count,3*len(z),720))
    energy_batch=torch.vmap(desc)
    grad_batch=torch.vmap(derivative)
    for start in range(0,count,args.batch):
        batch=xyz_t[start:min(start+args.batch,count)]
        ef[start:start+len(batch)]=energy_batch(batch).numpy()
        ff[start:start+len(batch)]=-grad_batch(batch).reshape(len(batch),720,-1).transpose(1,2).numpy()
    print('Features checked and evaluated',molecule,count,flush=True)
    if args.limit:
        return
    lookup={i:j for j,i in enumerate(indices[0].tolist())}
    for arm in ("radial","radial32","p1","p2","p1_p2"):
        cs=columns(arm)
        subset_e=np.ascontiguousarray(ef[:,cs]);subset_f=np.ascontiguousarray(ff[:,:,cs])
        for seed,ids in enumerate(indices,1):
            path=args.output/molecule/str(seed)/f"{arm}.json"
            if path.exists():
                continue
            split=np.array([lookup[i] for i in ids])
            result=fit(subset_e,subset_f,e,f,split)
            result.update(molecule=molecule,seed=seed,arm=arm,features=len(cs),
                          split_sha256=hashlib.sha256(ids.tobytes()).hexdigest())
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(".partial")
            tmp.write_text(json.dumps(result,allow_nan=False)+'\n');tmp.replace(path)
            print(molecule,seed,arm,result["energy_mae"],result["force_mae"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--molecules",nargs="+",default=["ethanol","aspirin"])
    parser.add_argument("--batch",type=int,default=2)
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    torch.set_num_threads(3)
    for molecule in args.molecules:
        run(args,molecule)

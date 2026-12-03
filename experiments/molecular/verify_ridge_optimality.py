"""Check each fitted energy's training optimality without forming the ridge Gram matrix."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rank2_matched_capacity import atomic
from rank2_molecular_screen import make_basis
from rank2_screen_splits import MOLECULES


def audit(root,data,mol):
    with np.load(data/f"screen3_{mol}.npz") as d:
        pos,e,f,z,ids=(d[k] for k in ("coords","e","f","z","ids"))
    n=len(np.unique(z))
    cols=1+6*n
    size=n*n*8*cols
    basis=make_basis(torch.from_numpy(z),False,True)
    values=torch.vmap(basis);derivatives=torch.vmap(torch.func.jacfwd(basis))
    phi=np.empty((1000,size))
    jac=np.empty((1000,len(z)*3,size))
    for k in range(0,1000,2):
        coords=torch.from_numpy(pos[k:k+2])
        phi[k:k+2]=values(coords).numpy()
        jac[k:k+2]=-derivatives(coords).flatten(2).transpose(1,2).numpy()
    grid=np.arange(size).reshape(-1,cols)
    core=grid[:,:1+n].ravel()
    angular=[grid[:,1+j*n:1+(j+1)*n].ravel() for j in range(1,6)]
    weighted,quad,count,weighted_quad,octupole=angular
    selections={"lower_720":np.r_[core,weighted,count], "independent":np.r_[core,weighted,quad],
        "radial_quadrupole":np.r_[core,weighted,quad,weighted_quad], "octupole":np.r_[core,weighted,quad,octupole]}
    lookup={i:k for k,i in enumerate(ids[0,:1000])}
    report=[]
    for arm,selection in selections.items():
        group="rank3_screen" if arm in ("octupole","radial_quadrupole") else (
            "mixed_fits" if mol in ("ethanol","aspirin") else "molecular_screen")
        sample=np.ascontiguousarray(phi[:,selection])
        gradients=np.ascontiguousarray(jac[:,:,selection])
        for seed,row in enumerate(ids,1):
            state=json.loads((root/group/mol/str(seed)/f"{arm}.json").read_text())
            tr=np.asarray([lookup[i] for i in row[:900]])
            w=np.asarray(state["weight"])
            mean_e=e[tr].mean();scale_e=e[tr].std();scale_f=np.sqrt((f[tr]**2).mean())
            mean_sample=sample[tr].mean(0)
            x=(sample[tr]-mean_sample)/scale_e
            j=gradients[tr].reshape(-1,len(w))/scale_f
            y=(e[tr]-mean_e)/scale_e
            force=f[tr].ravel()/scale_f
            scale=np.sqrt(np.einsum("ij,ij->j",x,x)/len(x)+np.einsum("ij,ij->j",j,j)/len(j)).clip(1e-8)
            rhs=(x.T@y/len(x)+j.T@force/len(j))/scale
            grad=(x.T@(x@w-y)/len(x)+j.T@(j@w-force)/len(j)+state["ridge"]*scale**2*w)/scale
            residual=float(np.linalg.norm(grad)/max(np.linalg.norm(rhs),1e-14))
            bias_delta=float(abs(state["bias"]-(mean_e-mean_sample@w)))
            report.append(dict(molecule=mol,arm=arm,seed=seed,relative_residual=residual,bias_delta=bias_delta))
        del j,gradients
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(3)
    rows=[]
    for molecule in ("ethanol","aspirin",*MOLECULES):
        rows.extend(audit(args.root,args.data,molecule))
        print(molecule,max(r["relative_residual"] for r in rows if r["molecule"]==molecule),flush=True)
    atomic(args.root/"ridge_optimality.json",rows)
    assert max(r["relative_residual"] for r in rows)<1e-7
    assert max(r["bias_delta"] for r in rows)<1e-7

"""Test compact STF forces and energies at the saved weights on disjoint molecular frames."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cliffordstf.models.pooled_energy import PooledAngularEnergy
from reviewer_angular_control import features


def verify(root,data,molecule):
    with np.load(data/f"confirmation_{molecule}.npz") as d:
        xyz,e,f,z,ids=(d[k] for k in ("coords","e","f","z","ids"))
    record=json.loads((root/"capacity_confirmation"/f"{molecule}.json").read_text())
    assert np.array_equal(ids,record["ids"])
    source=torch.from_numpy(z).long()
    baseline={r["seed"]:r for r in record["results"] if r["arm"]=="p1_p2"}
    rows=[]
    for seed in (1,2,3,4):
        fit=json.loads((root/"conservative_ridge"/molecule/str(seed)/"p1_p2.json").read_text())
        head=PooledAngularEnergy.from_ridge(fit).requires_grad_(False)
        out_e=[];out_f=[]
        max_component_delta=0.0
        for start in range(0,len(e),10):
            shape=xyz[start:start+10].shape
            pos=torch.from_numpy(xyz[start:start+10]).reshape(-1,3).requires_grad_()
            batch=torch.arange(len(pos))//len(z)
            # Match the sphere of the released nonperiodic graph, directed symmetrically.
            neighbor_lists=torch.cdist(pos.detach().reshape(shape),pos.detach().reshape(shape))
            graph,center,neighbor=((neighbor_lists>0)&(neighbor_lists<6)).nonzero(as_tuple=True)
            edges=torch.stack([graph*len(z)+neighbor,graph*len(z)+center])
            energy=head(source.repeat(shape[0]),pos,edges,batch,shape[0])
            grad=torch.autograd.grad(energy.sum(),pos)[0]
            if start==0:
                explicit_pos=pos.detach().reshape(shape).requires_grad_()
                design=features(explicit_pos,source,True)[0]
                explicit_energy=design@torch.tensor(fit["weight"],dtype=torch.float64)+fit["bias"]
                explicit_gradient=torch.autograd.grad(explicit_energy.sum(),explicit_pos)[0]
                torch.testing.assert_close(explicit_energy,energy,atol=1e-8,rtol=1e-12)
                max_component_delta=float((explicit_gradient-grad.reshape(shape)).abs().max())
                assert max_component_delta<1e-8
            out_e.append(energy.detach().numpy())
            out_f.append(-grad.numpy().reshape(shape))
        ed=abs(np.concatenate(out_e)-e)
        fd=abs(np.concatenate(out_f)-f).mean((1,2))
        err_e=abs(ed-np.asarray(baseline[seed]["energy_mae_per_frame"])).max()
        err_f=abs(fd-np.asarray(baseline[seed]["force_mae_per_frame"])).max()
        assert max(err_e,err_f)<2e-8, (molecule,seed,err_e,err_f)
        rows.append(dict(molecule=molecule,seed=seed,frames=len(e),energy_mae=float(ed.mean()),
            force_mae=float(fd.mean()),max_force_component_delta_probe=max_component_delta,
            max_frame_energy_error_delta=float(err_e),
            max_frame_force_mae_delta=float(err_f),ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest()))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    rows=[]
    for molecule in ("ethanol","aspirin"):
        rows.extend(verify(args.root,args.data,molecule))
    path=args.root/"pooled_head_verification.json"
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(rows,allow_nan=False,indent=2)+"\n");tmp.replace(path)
    print([(r["molecule"],r["seed"],r["force_mae"]) for r in rows],flush=True)

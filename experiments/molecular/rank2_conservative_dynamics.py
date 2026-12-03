"""Score new conservative potentials with the archived seed-1 velocity-Verlet protocol."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ase.data import atomic_masses, covalent_radii

from rank2_conservative_ridge import columns, make_descriptor
from rank2_matched_capacity import arm_indices, descriptor_for
from rank2_mixed import canonical_weights
from rank2_molecular_screen import indices as screen_indices, make_basis


CONVERSION = .0004184


def simulate(root, data, molecule, arms):
    with np.load(data/f"matched_{molecule}.npz") as archive:
        xyz, z = archive["coords"][1000:],archive["z"]
    masses=torch.tensor(atomic_masses[z])[None,:,None]
    pos=torch.tensor(xyz[:4])
    velocities=torch.tensor(np.random.default_rng(701).normal(size=pos.shape))/masses.sqrt()
    velocities-=(velocities*masses).sum(1,keepdim=True)/masses.sum()
    initial_k=(velocities.square()*masses).sum((1,2),keepdim=True)/(2*CONVERSION)
    velocities*=((3*len(z)-3)*.00198720425864*300/(2*initial_k)).sqrt()
    ai,aj=np.triu_indices(len(z),1)
    distances=np.linalg.norm(xyz[:,ai]-xyz[:,aj],axis=-1)
    bonds=np.median(distances,axis=0)<1.2*(covalent_radii[z[ai]]+covalent_radii[z[aj]])
    ai,aj=ai[bonds],aj[bonds]
    reference=torch.tensor(np.median(distances[:,bonds],axis=0))
    report=[]
    for arm in arms:
        if arm in ("radial_quadrupole","octupole"):
            state=json.loads((root/"rank3_screen"/molecule/"1"/f"{arm}.json").read_text())
            descriptor=make_basis(torch.from_numpy(z),False,True)
            n=len(np.unique(z))
            w=torch.zeros(n*n*8*(1+6*n),dtype=torch.float64)
            w[screen_indices(n,arm,True)]=torch.tensor(state["weight"],dtype=torch.float64)
        elif arm in ("independent","lower_720"):
            state=json.loads((root/"mixed_fits"/molecule/"1"/f"{arm}.json").read_text())
            descriptor=descriptor_for(torch.from_numpy(z))
            w=torch.from_numpy(canonical_weights(state))
        else:
            expanded=arm in ("weighted_p1","count")
            folder="capacity_controls" if expanded else "conservative_ridge"
            descriptor=(descriptor_for if expanded else make_descriptor)(torch.from_numpy(z))
            state=json.loads((root/folder/molecule/"1"/f"{arm}.json").read_text())
            w=torch.zeros(936 if expanded else 720,dtype=torch.float64)
            w[(arm_indices if expanded else columns)(arm)]=torch.tensor(state["weight"],dtype=torch.float64)
        def energy(r):
            return descriptor(r)@w+state["bias"]
        gradients=torch.vmap(torch.func.grad_and_value(energy))
        # Independent parity, rigid translation, rotation and energy-force check.
        transform=torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,0.,-1.]],dtype=pos.dtype)
        g0,e0=gradients(pos)
        gt,et=gradients(pos@transform.T+torch.tensor([.7,-1.8,2.4],dtype=pos.dtype))
        torch.testing.assert_close(e0,et,atol=1e-8,rtol=0)
        torch.testing.assert_close(g0@transform.T,gt,atol=1e-8,rtol=1e-8)
        for dt in (.5,.25):
            x,v=pos.clone(),velocities.clone()
            g,e=g0,e0
            history=[]
            for step in range(round(100/dt)+1):
                if step%round(1/dt)==0:
                    h=e+(v.square()*masses).sum((1,2))/(2*CONVERSION)
                    if step==0:
                        h0=h.clone()
                    lengths=(x[:,ai]-x[:,aj]).norm(dim=-1)
                    history.append(dict(fs=step*dt,delta_energy=(h-h0).tolist(),
                        bond_rms=(lengths-reference).square().mean(1).sqrt().tolist(),
                        max_length_ratio=(lengths/reference).amax(1).tolist()))
                if step<round(100/dt):
                    v=v-.5*dt*g*CONVERSION/masses
                    x=x+dt*v
                    g,e=gradients(x)
                    v=v-.5*dt*g*CONVERSION/masses
                    assert torch.isfinite(x).all() and torch.isfinite(e).all()
            ratios=np.array([h["max_length_ratio"] for h in history])
            first=[next((row["fs"] for k,row in enumerate(history) if ratios[k,i]>1.5),None) for i in range(4)]
            report.append(dict(molecule=molecule,seed=1,arm=arm,dt_fs=dt,reference_bonds=int(bonds.sum()),
                first_crossing_fs=first,reference_bond_rms=float(np.sqrt(np.mean((distances[:,bonds]-reference.numpy())**2))),
                history=history))
            print(molecule,arm,dt,first,np.mean(np.abs(history[-1]["delta_energy"])),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--arms",nargs="+",choices=("radial32","p1","p2","p1_p2","count","weighted_p1","independent","lower_720","radial_quadrupole","octupole"),
                        default=("radial32","p1","p2","p1_p2"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    p=args.root/"conservative_dynamics.json"
    rows=json.loads(p.read_text()) if p.exists() else []
    for molecule in ("ethanol","aspirin"):
        completed={r["arm"] for r in rows if r["molecule"]==molecule}
        remaining=[arm for arm in args.arms if arm not in completed]
        if not remaining:
            continue
        rows.extend(simulate(args.root,args.data,molecule,remaining))
        tmp=p.with_suffix(".partial")
        tmp.write_text(json.dumps(rows,allow_nan=False)+"\n");tmp.replace(p)

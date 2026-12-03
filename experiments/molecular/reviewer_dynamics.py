"""Held-out symmetry checks and paired microcanonical trajectories with saved weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ase.data import atomic_masses, covalent_radii
from scipy.spatial.transform import Rotation

from rmd17_architecture import check_upstream, model
from rmd17_force_diagnostics import batch

CONVERSION = 0.0004184  # kcal/mol divided by amu -> A^2/fs^2


def symmetry(net, xyz, z):
    rng = np.random.default_rng(9403)
    base = batch(z, xyz, torch.float64)
    with torch.no_grad():
        energy, force = net(base)
        rows = []
        for label in (1, 45, 90, 179, "mirror"):
            errors = []
            for _ in range(4):
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                mat = (np.eye(3) - 2*np.outer(axis, axis) if label == "mirror"
                       else Rotation.from_rotvec(np.deg2rad(label)*axis).as_matrix())
                e, f = net(batch(z, xyz @ mat.T, torch.float64))
                q = torch.tensor(mat, device=f.device)
                errors.append([float((e-energy).abs().max()), float((f-force@q.T).abs().max())])
            rows.append(dict(transform=label, maximum=np.max(errors,axis=0).tolist()))
    return rows


def trajectories(net, xyz, z, dt):
    # First four fixed test conformations. Same positions and velocities for both heads.
    count = 4
    masses = torch.tensor(atomic_masses[z.numpy()], device="cuda").reshape(1,-1,1)
    rng = np.random.default_rng(701)
    vel = torch.tensor(rng.normal(size=xyz[:count].shape),device="cuda") / masses.sqrt()
    vel -= (vel*masses).sum(1,keepdim=True)/masses.sum()
    initial_kinetic = ((vel**2*masses).sum((1,2), keepdim=True)/(2*CONVERSION))
    vel *= ((3*len(z)-3)*.00198720425864*300/(2*initial_kinetic)).sqrt()
    template = batch(z, np.concatenate([xyz[:count]]*2), torch.float64)
    pos = template.pos.reshape(2*count,len(z),3)
    vel = vel.repeat(2,1,1)
    ai,aj = np.triu_indices(len(z),1)
    ds = np.linalg.norm(xyz[:,ai]-xyz[:,aj],axis=-1)
    selected = np.median(ds,axis=0) < 1.2*(covalent_radii[z.numpy()[ai]]+covalent_radii[z.numpy()[aj]])
    ai, aj = ai[selected], aj[selected]
    reference = np.median(ds[:,selected],axis=0)
    ci,cj = torch.tensor(ai,device="cuda"),torch.tensor(aj,device="cuda")
    ref=torch.tensor(reference,device="cuda")
    def evaluate(x):
        template.pos=x.detach().reshape(-1,3).requires_grad_(True)
        e,f=net(template)
        g=-torch.autograd.grad(e.sum(),template.pos)[0]
        f=f.detach().reshape(x.shape)
        g=g.detach().reshape(x.shape)
        return e.detach().reshape(-1),torch.cat((f[:count],g[count:]))
    e,f=evaluate(pos)
    history=[]
    for step in range(round(100/dt)+1):
        if step % round(1/dt)==0:
            total=e+(vel**2*masses).sum((1,2))/(2*CONVERSION)
            lengths=(pos[:,ci]-pos[:,cj]).norm(dim=-1)
            if step==0:
                h0=total.clone()
            delta=lengths-ref
            history.append(dict(fs=step*dt,delta_energy=(total-h0).tolist(),
                                bond_rms=delta.square().mean(1).sqrt().tolist(),
                                max_length_ratio=(lengths/ref).amax(1).tolist()))
        if step==round(100/dt):
            break
        vel=vel+0.5*dt*f*CONVERSION/masses
        pos=pos.detach()+dt*vel
        e,f=evaluate(pos)
        vel=vel+0.5*dt*f*CONVERSION/masses
        assert torch.isfinite(e).all() and torch.isfinite(vel).all()
    return dict(dt_fs=dt, bonds=len(ai),reference_bond_rms=float(np.sqrt(np.mean((ds[:,selected]-reference)**2))),
                history=history)


def main():
    check_upstream()
    torch.use_deterministic_algorithms(True)
    out=[]
    for mol in ['ethanol','aspirin']:
        with np.load(mol+'.npz') as data:
            ids=torch.randperm(len(data['energies']),generator=torch.Generator().manual_seed(0))[-1000:]
            xyz=data['coords'][ids.numpy()]
            z=torch.as_tensor(data['nuclear_charges'],dtype=torch.long)
        for seed in range(1,5):
            for variant in ['l1','edge','full']:
                state=torch.load(Path('manuscript250')/mol/str(seed)/variant/'best.pt',map_location='cpu',weights_only=True)
                assert torch.equal(ids,state['split_ids'][-1000:])
                opts=argparse.Namespace(**state['options'])
                opts.fused=False
                net=model(opts).eval().requires_grad_(False)
                net.load_state_dict(state['model'])
                net.double()
                row=dict(molecule=mol,variant=variant,seed=seed, symmetry=symmetry(net,xyz[:8],z))
                if seed==1 and variant in ('l1','full'):
                    row['trajectories']=[trajectories(net,xyz,z,dt) for dt in (.5,.25)]
                out.append(row)
                dst=Path('reviewer_dynamics.json')
                tmp=dst.with_suffix('.partial')
                tmp.write_text(json.dumps(out,allow_nan=False)+'\n')
                tmp.replace(dst)
                print(mol,seed,variant,flush=True)
                net.float()
if __name__=='__main__':
    main()

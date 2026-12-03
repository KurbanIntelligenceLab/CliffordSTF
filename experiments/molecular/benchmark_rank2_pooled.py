"""Compare compact pooling and explicit neighbor-pair contraction at identical weights."""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from cliffordstf.models.pooled_energy import MixedPooledAngularEnergy, PooledAngularEnergy


def topology(xyz,device):
    batch_size,atoms,_=xyz.shape
    graph,center,neighbor=np.nonzero((np.linalg.norm(xyz[:,None,:,:]-xyz[:,:,None,:],axis=-1)<6)
                                    & ~np.eye(atoms,dtype=bool)[None])
    c=graph*atoms+center
    edge=torch.tensor(np.stack((graph*atoms+neighbor,c)),device=device)
    pairs=[]
    for slot in np.split(np.arange(len(c)),np.flatnonzero(np.diff(c))+1):
        left,right=np.where(~np.eye(len(slot),dtype=bool))
        pairs.append(np.stack([slot[left],slot[right]]))
    triplet=torch.tensor(np.concatenate(pairs,axis=1),device=device)
    return edge,triplet


def run(root,data,molecule,device,arm):
    with np.load(data/f"confirmation_{molecule}.npz") as d:
        xyz,z=d["coords"][:32],d["z"]
    batch_size,atoms,_=xyz.shape
    mixed=arm!="p1_p2"
    folder={"p1_p2":"conservative_ridge","independent":"mixed_fits",
            "radial_quadrupole":"rank3_screen","octupole":"rank3_screen"}[arm]
    state=json.loads((root/folder/molecule/"1"/f"{arm}.json").read_text())
    head_type=MixedPooledAngularEnergy if mixed else PooledAngularEnergy
    head=head_type.from_ridge(state).to(device).requires_grad_(False)
    pos=torch.tensor(xyz,device=device).reshape(-1,3).requires_grad_()
    elements=torch.tensor(z,device=device).repeat(batch_size)
    batch=torch.arange(batch_size,device=device).repeat_interleave(atoms)
    edge,triplet=topology(xyz,device)
    neighbor,center=edge
    j,k=triplet

    def explicit():
        membership=elements[:,None]==head.elements
        if not membership.any(dim=1).all():
            raise ValueError("unexpected species")
        species=membership.long().argmax(dim=1)
        vector=pos[neighbor]-pos[center]
        distance=vector.norm(dim=-1)
        u=vector/distance.clamp_min(1e-12)[:,None]
        cutoff=(.5+.5*torch.cos(torch.pi*distance/6))*((distance>0)&(distance<6))
        cos=(u[j]*u[k]).sum(-1)
        p2=1.5*cos.square()-.5
        channels=[cos,(distance[k]/6)*cos,p2] if mixed else [cos,p2]
        if arm=="radial_quadrupole":
            channels.append((distance[k]/6)*p2)
        elif arm=="octupole":
            channels.append(2.5*cos.pow(3)-1.5*cos)
        pair_value=cutoff[k,None]*torch.stack(channels,-1)
        slot=j*3+species[neighbor[k]]
        angular=pos.new_zeros((len(center)*3,len(channels))).index_add(0,slot,pair_value)
        angular=angular.reshape(len(center),3,len(channels))
        if mixed:
            angular=angular.transpose(1,2)
        angular=angular.reshape(len(center),-1)
        basis=torch.cat((torch.ones_like(distance)[:,None],angular),-1)
        radial=torch.exp(-.5*((distance[:,None]-head.centers)/.65).square())*cutoff[:,None]
        coeff=head.coefficients[species[center],species[neighbor]]
        energy=torch.einsum("er,ea,era->e",radial,basis,coeff)
        return pos.new_zeros(batch_size).index_add(0,batch[center],energy)+head.offset

    def pooled():
        return head(elements,pos,edge,batch,batch_size)

    def evaluate(fn):
        energy=fn()
        force=-torch.autograd.grad(energy.sum(),pos)[0]
        return energy.detach(),force.detach()

    eref,fref=evaluate(explicit)
    e,f=evaluate(pooled)
    max_e=float((e-eref).abs().max()); max_f=float((f-fref).abs().max())
    assert max(max_e,max_f)<2e-8,(max_e,max_f)
    functions={"pooled":pooled,"explicit":explicit}
    times={key:[] for key in functions}
    peak={key:[] for key in functions}
    gpu=device=="cuda"
    for rep in range(26):
        names=("pooled","explicit") if rep%2==0 else ("explicit","pooled")
        for name in names:
            if gpu:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                baseline=torch.cuda.memory_allocated()
            start=time.perf_counter()
            evaluate(functions[name])
            if gpu:
                torch.cuda.synchronize()
            elapsed=(time.perf_counter()-start)*1000
            if rep>=6:
                times[name].append(elapsed)
                if gpu:
                    peak[name].append(torch.cuda.max_memory_allocated()-baseline)
    return dict(molecule=molecule,positions=batch_size,dtype="float64",
        edges=int(edge.shape[1]),ordered_distinct_triplets=int(j.numel()),
        extra_triplet_index_bytes=triplet.numel()*triplet.element_size(),
        max_energy_component_delta=max_e,max_force_component_delta=max_f,
        median_ms={k:statistics.median(v) for k,v in times.items()},
        samples_ms=times,incremental_peak_bytes={k:max(v) for k,v in peak.items() if v})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),required=True)
    parser.add_argument("--arm",choices=("p1_p2","independent","radial_quadrupole","octupole"),default="p1_p2")
    args=parser.parse_args()
    torch.set_num_threads(2)
    rows=[run(args.root,args.data,mol,args.device,args.arm) for mol in ("ethanol","aspirin")]
    report=dict(arm=args.arm,device=args.device,hardware=(torch.cuda.get_device_name(0) if args.device=="cuda" else platform.machine()),
                torch=torch.__version__,threads=torch.get_num_threads(),rows=rows)
    prefix={"p1_p2":"pooled_benchmark","independent":"mixed_benchmark"}.get(args.arm,args.arm+"_benchmark")
    path=args.root/f"{prefix}_{args.device}.json"
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n");tmp.replace(path)
    print([(r["molecule"],r["median_ms"]) for r in rows],flush=True)

"""Bounded single-molecule rMD17 force/energy stability run on a single CUDA GPU."""
import argparse
import json
import time
import numpy as np
import torch
from torch_geometric.data import Batch, Data
from cliffordstf.models.wrapper import CliffordSTFWrapper


def make_model(args):
    return CliffordSTFWrapper(energy_readout_divisor=getattr(args,"energy_readout_divisor",1.),
            use_edge_stf2=getattr(args,"use_edge_stf2",False),
            direct_forces=not args.conservative, norm_eps=args.norm_eps,
            use_compile=args.fused,compile_mode="stf_blocks",n_channels=60,n_hidden_output=60,n_interactions=5,n_rbf=50,cutoff=6.,
            stf_mode="stf2+stf3",use_hodge_forces=True,use_cross_track=True,use_adaptive_routing=True,
            routing_mode="learned",use_self_interaction=False,use_gp_readout=False).cuda()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--conservative", action="store_true")
    parser.add_argument("--norm-eps", type=float, default=1e-8)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clip", type=float, default=10.)
    parser.add_argument("--molecule", default="ethanol")
    scales = parser.add_mutually_exclusive_group()
    scales.add_argument("--energy-scale-atoms",action="store_true")
    scales.add_argument("--energy-divisor",type=float,default=1.)
    parser.add_argument("--energy-weight",type=float,default=1.)
    parser.add_argument("--robust-energy",action="store_true")
    parser.add_argument("--diagnose",action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.energy_weight) or args.energy_weight <= 0:
        raise ValueError("energy-weight must be positive and finite")
    if (args.energy_scale_atoms or args.energy_divisor != 1.) and args.conservative:
        raise ValueError("Per-atom standardized readout pilot requires a direct force head")
    if args.diagnose and args.fused:
        from torch._functorch import config as autograd_config
        autograd_config.donated_buffer = False  # Probe both losses before the joint backward.
    torch.manual_seed(args.seed)
    raw = np.load(args.molecule+".npz")
    ids = np.random.default_rng(345).permutation(len(raw["energies"]))[:1024]
    coords, forces = raw["coords"][ids], raw["forces"][ids]
    energy = raw["energies"][ids].reshape(-1)
    emean, escale = energy[:896].mean(), energy[:896].std()
    fscale = np.mean(forces[:896]**2)**.5
    z = torch.tensor(raw["nuclear_charges"],dtype=torch.long)
    energy_scale = len(z) if args.energy_scale_atoms else args.energy_divisor
    args.energy_readout_divisor = energy_scale
    batches = [Batch.from_data_list([Data(z=z,pos=torch.tensor(coords[i],dtype=torch.float32),
               y=torch.tensor([(energy[i]-emean)/escale],dtype=torch.float32),
               force=torch.tensor(forces[i]/fscale,dtype=torch.float32)) for i in chunk]).cuda()
               for chunk in np.arange(1024).reshape(-1,32)]
    net = make_model(args)
    opt = torch.optim.Adam(net.parameters(),lr=1e-4)
    rng = np.random.default_rng(555)
    norms, times = [], []
    def validate():
        net.eval()
        ep, fp, ft = [], [], []
        for d in batches[28:]:
            with torch.set_grad_enabled(args.conservative):
                e,f=net(d)
            e,f=e.detach(),f.detach()
            if args.conservative:
                f = f * (escale/fscale)
            ep.append((e-d.y).abs())
            fp.append(f)
            ft.append(d.force)
        f,t=torch.cat(fp),torch.cat(ft)
        net.train()
        return dict(force_mae=float((f-t).abs().mean()*fscale),
                    energy_mae=float(torch.cat(ep).mean()*escale),
                    cosine=float(torch.nn.functional.cosine_similarity(f,t).mean()))
    print("initial",validate(),flush=True)
    torch.cuda.reset_peak_memory_stats()
    for i in range(args.steps):
        if i%28==0:
            order=rng.permutation(28)
        d=batches[order[i%28]]
        start=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        e,f=net(d)
        if args.conservative:
            f = f * (escale/fscale)
        energy_loss = torch.nn.functional.smooth_l1_loss(e,d.y) if args.robust_energy else (e-d.y).square().mean()
        force_loss = (f-d.force).square().mean()
        energy_loss = energy_loss * args.energy_weight
        loss = energy_loss + force_loss
        if not loss.isfinite():
            raise FloatingPointError(f"nonfinite loss at {i}")
        probe_step = args.diagnose and i in (0,15,63,127,255)
        if probe_step:
            groups = {}
            for name,param in net.named_parameters():
                group = ".".join(name.split(".")[1:4]) if ".interactions." in name else name.split(".")[1]
                if name.startswith("_model.layer_readouts.") or name.startswith("_model.edge_embed."):
                    group = ".".join(name.split(".")[1:3])
                groups.setdefault(group,[]).append(param)
            params = [p for group in groups.values() for p in group]
            for label,term in [("energy",energy_loss),("force",force_loss)]:
                grads = iter(torch.autograd.grad(term,params,allow_unused=True,retain_graph=True))
                sizes = {}
                for group,ps in groups.items():
                    parts=[g.norm() for g in [next(grads) for _ in ps] if g is not None]
                    sizes[group]=float(torch.stack(parts).norm()) if parts else 0.
                print(json.dumps(dict(probe=i+1,term=label,norms=sizes)),flush=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),args.clip,error_if_nonfinite=True)
        norms.append(float(norm))
        opt.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter()-start)
        if (i+1)%128==0 or i+1==args.steps:
            assert all(torch.isfinite(p).all() for p in net.parameters())
            print(json.dumps(dict(step=i+1, max_grad=max(norms),median_grad=float(np.median(norms)),
                    p99_grad=float(np.percentile(norms,99)), clipped=sum(x>args.clip for x in norms),
                    ms=float(np.median(times[10:])*1000),peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                    **validate())),flush=True)

    if args.diagnose:
        return

    # Probe a known sensitive periodic geometry at the final trained weights.
    net.eval()
    cell = torch.diag(torch.tensor([8.,7.,9.]))
    base = Data(pos=torch.tensor([[.1,.1,.1],[7.9,.2,.1],[.1,.1,8.9]]),
                z=torch.tensor([1,6,8]),cell=cell,pbc=torch.tensor([[True,True,False]]))
    wrapped = base.clone()
    wrapped.pos[1] -= cell[0]
    perturbed = wrapped.clone()
    perturbed.pos[1,0] += 2e-7
    fixture = Batch.from_data_list([base,wrapped,perturbed]).cuda()
    with torch.set_grad_enabled(args.conservative):
        _, probe = net(fixture)
    a,b,c = probe.detach().chunk(3)
    print(json.dumps(dict(check="trained_geometry",wrap=float((a-b).abs().max()),
                          perturb=float((b-c).abs().max()))),flush=True)

    weights_path = f"{args.molecule}-energydiv{energy_scale}-ew{args.energy_weight:g}-robust{int(args.robust_energy)}-seed{args.seed}-steps{args.steps}-fused{int(args.fused)}-eps{args.norm_eps:g}.pt"
    torch.save(dict(model={k:v.cpu() for k,v in net.state_dict().items()},
                    options=vars(args), train_ids=torch.from_numpy(ids[:896]),
                    validation_ids=torch.from_numpy(ids[896:]), energy_mean=float(emean),
                    energy_output_divisor=energy_scale, energy_scale=float(escale), force_scale=float(fscale),
                    validation=validate()), weights_path)
    print("saved",weights_path,flush=True)

if __name__=="__main__":
    main()

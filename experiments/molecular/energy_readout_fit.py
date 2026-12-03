"""Fit only final energy weights on training frames and evaluate disjoint aspirin frames."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, Data
from full_force_model import make_model


def by_frame(e, f, y, target):
    return np.column_stack((np.abs(e-y), np.abs(f-target).mean(axis=(1,2))))


@torch.no_grad()
def evaluate(net, batches, heads, atoms, divisor, *, wide_pool=False):
    energies, forces, features = [], [], []
    captured = []
    def capture(_, inputs):
        hidden = inputs[0].reshape(-1,atoms,inputs[0].shape[-1])
        captured.append(hidden.sum(1, dtype=torch.float64 if wide_pool else hidden.dtype)/divisor)
    hooks = [h.register_forward_pre_hook(capture) for h in heads]
    try:
        for batch in batches:
            captured.clear()
            e,f = net(batch)
            energies.append(e.cpu())
            forces.append(f.reshape(-1,atoms,3).cpu())
            if heads:
                features.append(torch.cat(captured,dim=1).cpu())
    finally:
        for hook in hooks:
            hook.remove()
    return (torch.cat(energies).numpy().astype(float), torch.cat(forces).numpy(),
            torch.cat(features).numpy().astype(float) if features else None)


def score_file(path, batches, ids, atoms, y, target, *, output_path=None, recipe=None, feature_scale_floor=1e-6, wide_pool=False, model_factory=make_model):
    ckpt = torch.load(path,map_location="cpu",weights_only=True)
    opts = argparse.Namespace(**ckpt["options"])
    assert np.array_equal(ids[:896],ckpt["train_ids"].numpy())
    assert np.array_equal(ids[896:1024],ckpt["validation_ids"].numpy())
    opts.fused = False
    net = model_factory(opts).eval()
    net.load_state_dict(ckpt["model"])
    raw = net._get_raw_model()
    heads = [r.head[-1] for r in raw.layer_readouts]+[raw.output.energy_head[-1]]
    div=opts.energy_readout_divisor
    e,f,x=evaluate(net,batches,heads,atoms,div,wide_pool=wide_pool)
    fscale,escale,emean=ckpt["force_scale"],ckpt["energy_scale"],ckpt["energy_mean"]
    residual=(y-emean)/escale-e
    center=x[:896].mean(0)
    scale=x[:896].std(0).clip(feature_scale_floor)
    xz=(x-center)/scale
    intercept=residual[:896].mean()
    u,s,vt=np.linalg.svd(xz[:896],full_matrices=False)
    projected=u.T@(residual[:896]-intercept)
    candidates=[]
    val=slice(896,1024)
    for penalty in (0.0001,0.001,0.01,0.1,1.,10.):
        w=vt.T@((s/(s*s+896*penalty))*projected)
        error=np.abs(residual[val]-intercept-xz[val]@w).mean()
        candidates.append((error,penalty,w))
    _,penalty,w=min(candidates,key=lambda item:item[0])
    coefficients=w/scale
    offset=0
    for head in heads:
        width=head.in_features
        section = slice(offset, offset + width)
        head.weight.data.add_(head.weight.new_tensor(coefficients[section]))
        if wide_pool:
            head.bias.data.add_(float(-(center[section] @ coefficients[section]) * div / atoms))
        offset+=width
    bias_correction = intercept if wide_pool else intercept - center @ coefficients
    heads[-1].bias.data.add_(float(bias_correction * div / atoms))
    calibrated, fc, _=evaluate(net,batches[28:],[],atoms,div)
    np.testing.assert_allclose(calibrated,e[896:]+intercept+xz[896:]@w,atol=0.002,rtol=0.0001)
    np.testing.assert_allclose(fc,f[896:],atol=1e-4,rtol=1e-4)
    before=by_frame(e[896:]*escale+emean,f[896:]*fscale,y[896:],target[896:])
    after=by_frame(calibrated*escale+emean,fc*fscale,y[896:],target[896:])
    np.testing.assert_allclose(before[:128].mean(0),[ckpt["validation"]["energy_mae"],ckpt["validation"]["force_mae"]],rtol=.001)
    name=recipe or ('weighted' if opts.energy_weight==2 else {1:'base',9:'nine',21:'atoms'}[div])
    ckpt.update(model={k:v.cpu() for k,v in net.state_dict().items()},ridge_penalty=penalty)
    ckpt["validation"]["energy_mae"]=float(after[:128,0].mean())
    torch.save(ckpt,output_path or f"refit-{opts.seed}-{name}.pt")
    return name,opts.seed,dict(penalty=penalty,raw_val=before[:128].mean(0).tolist(),
           refit_val=after[:128].mean(0).tolist(),raw_test=before[128:].mean(0).tolist(),
           refit_test=after[128:].mean(0).tolist(),
           max_force_delta=float(np.abs(fc-f[896:]).max()*fscale)),before[128:],after[128:]


if __name__=="__main__":
    dataset=np.load("aspirin.npz")
    ids=np.random.default_rng(345).permutation(len(dataset["energies"]))[:1536]
    assert len(np.unique(ids))==1536
    z=torch.tensor(dataset["nuclear_charges"],dtype=torch.long)
    pos=dataset["coords"][ids]
    y=dataset["energies"][ids].reshape(-1)
    target=dataset["forces"][ids]
    batches=[Batch.from_data_list([Data(z=z,pos=torch.tensor(p,dtype=torch.float32)) for p in chunk]).cuda()
             for chunk in np.split(pos,48)]
    summary,errors={},{}
    for path in sorted(Path(".").glob("aspirin-*.pt")):
        name,seed,metrics,before,after=score_file(path,batches,ids,len(z),y,target)
        key=f"{seed}-{name}"
        summary[key]=metrics
        errors[key]=(before,after)
        print(key,metrics,flush=True)
    assert len(summary)==8
    # Select the recipe on validation across seeds, before using test metrics.
    choices=["nine","atoms","weighted"]
    eligible=[mode for mode in choices if all(np.all(np.array(summary[f"{seed}-{mode}"]["refit_val"])
              <=summary[f"{seed}-base"]["raw_val"]) for seed in (42,43))]
    selected=min(eligible,key=lambda m:np.mean([summary[f"{s}-{m}"]["refit_val"][1] for s in (42,43)])) if eligible else None
    if selected:
        rng=np.random.default_rng(7)
        draws=rng.integers(0,512,(4000,512))
        for seed in (42,43):
            key=f"{seed}-{selected}"
            for tag,index in (("raw",0),("refit",1)):
                delta=errors[key][1]-errors[f"{seed}-base"][index]
                summary[key][f"delta_vs_{tag}_base"]=delta.mean(0).tolist()
                summary[key][f"interval_vs_{tag}_base"]=np.percentile(delta[draws].mean(1),[2.5,97.5],axis=0).tolist()
    Path("aspirin-results.json").write_text(json.dumps(dict(selected=selected,runs=summary),indent=2)+"\n")

"""Reload a stability checkpoint in eager mode and recalculate its held-out metrics."""
import argparse
import numpy as np
import torch
from torch_geometric.data import Batch, Data
from train_stability import make_model

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
args = parser.parse_args()
ckpt = torch.load(args.checkpoint,map_location="cpu",weights_only=True)
opts = argparse.Namespace(**ckpt["options"])
opts.fused = False
model = make_model(opts).eval()
model.load_state_dict(ckpt["model"],strict=True)
raw = np.load(getattr(opts,"molecule","ethanol")+".npz")
idx = ckpt["validation_ids"].numpy()
assert not np.intersect1d(ckpt["train_ids"].numpy(),idx).size
z = torch.tensor(raw["nuclear_charges"],dtype=torch.long)
pos = raw["coords"][idx]
forces = raw["forces"][idx]
energy = raw["energies"][idx].reshape(-1)
pred_e,pred_f=[],[]
for chunk in np.array_split(pos,4):
    batch=Batch.from_data_list([Data(z=z,pos=torch.tensor(x,dtype=torch.float32)) for x in chunk]).cuda()
    with torch.set_grad_enabled(opts.conservative):
        e,f=model(batch)
    pred_e.append(e.detach().cpu().double()*ckpt["energy_scale"]+ckpt["energy_mean"])
    pred_f.append(f.detach().cpu().double()*(ckpt["energy_scale"] if opts.conservative else ckpt["force_scale"]))
f,t=torch.cat(pred_f),torch.from_numpy(forces).reshape(-1,3)
scores=dict(energy_mae=float((torch.cat(pred_e)-torch.from_numpy(energy)).abs().mean()),
            force_mae=float((f-t).abs().mean()),
            cosine=float(torch.nn.functional.cosine_similarity(f,t).mean()))
for key,value in scores.items():
    assert np.isclose(value,ckpt["validation"][key],rtol=.001,atol=.0001),(key,value,ckpt["validation"][key])
print(scores)

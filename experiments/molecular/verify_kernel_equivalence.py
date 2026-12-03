"""Save or compare output and backward tensors using the selected PYTHONPATH."""
import argparse
from pathlib import Path
import torch
from torch_geometric.data import Batch, Data
from cliffordstf.models.wrapper import CliffordSTFWrapper


def collect(dtype, direct):
    torch.manual_seed(24)
    net = CliffordSTFWrapper(n_channels=12, n_hidden_output=12, n_interactions=3, n_heads=3,
        direct_forces=direct, stf_mode="stf2+stf3", use_adaptive_routing=True, routing_mode="learned",
        max_body_order=4).to(device="cuda", dtype=dtype)
    batch = Batch.from_data_list([Data(pos=torch.randn(9,3), z=torch.arange(1,10))]).cuda()
    batch.pos = batch.pos.to(dtype).requires_grad_()
    energy, force = net(batch)
    (energy.square().mean()+force.square().mean()).backward()
    values = {"energy":energy, "force":force, "position_gradient":batch.pos.grad}
    values.update({k:p.grad for k,p in net.named_parameters()})
    return {k:v.detach().cpu() if v is not None else None for k,v in values.items()}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    for dtype in [torch.float64, torch.float32]:
        for direct in [True,False]:
            path = args.reference / f"{dtype}-{direct}.pt"
            result = collect(dtype,direct)
            if args.record:
                args.reference.mkdir(exist_ok=True)
                torch.save(result,path)
                continue
            reference = torch.load(path)
            assert reference.keys()==result.keys()
            errors={}
            for key, expected in reference.items():
                current=result[key]
                if expected is None:
                    assert current is None, key
                    continue
                assert torch.isfinite(current).all(), key
                rel=(current-expected).norm()/expected.norm().clamp_min(1e-8)
                errors[key]=float(rel)
            print(dtype,direct,"output errors", {k:errors[k] for k in ("energy","force","position_gradient")},
                  "worst",max(errors.items(),key=lambda p:p[1]),flush=True)
            assert max(errors.values()) < (2e-7 if dtype==torch.float64 else .01)

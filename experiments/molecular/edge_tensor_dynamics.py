"""Use the archived four-start dynamics protocol on each repaired seed-1 checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from direct_force_dynamics import trajectories
from compare_force_architectures import model


def run(results, reference):
    output=[]
    for mol in ("ethanol","aspirin"):
        best_file=results/"manuscript250"/mol/"1/full_edge_stf2/best.pt"
        state=torch.load(best_file,map_location="cpu",weights_only=True)
        verified=json.loads((results/"neural_verification.json").read_text())
        digest=next(r["best_sha256"] for r in verified if (r["molecule"],r["seed"])==(mol,1))
        assert digest==hashlib.sha256(best_file.read_bytes()).hexdigest()
        with np.load(reference/f"{mol}.npz") as raw:
            indices=state["split_ids"][-1000:].numpy()
            xyz=raw["coords"][indices]
            z=torch.as_tensor(raw["nuclear_charges"],dtype=torch.long)
        opts=argparse.Namespace(**{**state["options"],"fused":False})
        assert opts.use_edge_stf2
        net=model(opts).eval().requires_grad_(False)
        net.load_state_dict(state["model"],strict=True)
        net.double()
        out=dict(molecule=mol,seed=1,variant="full_edge_stf2",best_sha256=digest,
                 trajectories=[trajectories(net,xyz,z,dt) for dt in (.5,.25)])
        output.append(out)
        path=results/"neural_dynamics.json"
        tmp=path.with_suffix(".partial")
        tmp.write_text(json.dumps(output,allow_nan=False)+"\n");tmp.replace(path)
        print(mol,"repaired seed-1 trajectories scored",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",required=True,type=Path)
    parser.add_argument("--results",required=True,type=Path)
    args=parser.parse_args()
    torch.use_deterministic_algorithms(True)
    run(args.results,args.reference)

"""Compare repaired neural checkpoints with archived controls on additional rMD17 frames."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from compare_force_architectures import model


@torch.no_grad()
def evaluate_molecule(reference,results,molecule):
    with np.load(results/f"confirmation_{molecule}.npz") as data:
        xyz,energy,force,z,ids=(data[k] for k in ("coords","e","f","z","ids"))
    z=torch.from_numpy(z).long()
    frames=[Data(z=z,pos=torch.from_numpy(p).float()) for p in xyz]
    verified=json.loads((results/"neural_verification.json").read_text())
    records=[]
    for seed in range(1,5):
        for variant in ("edge","full","full_edge_stf2"):
            repaired=variant=="full_edge_stf2"
            path=(results if repaired else reference)/"manuscript250"/molecule/str(seed)/variant/"best.pt"
            state=torch.load(path,map_location="cpu",weights_only=True)
            assert not np.intersect1d(state["split_ids"].numpy(),ids).size
            assert bool(state["options"].get("use_edge_stf2",False))==repaired
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if repaired:
                assert digest==next(v["best_sha256"] for v in verified if (v["molecule"],v["seed"])==(molecule,seed))
            net=model(argparse.Namespace(**{**state["options"],"fused":False})).eval()
            net.load_state_dict(state["model"],strict=True)
            def predict(group):
                e,f=net(Batch.from_data_list(group).cuda())
                return e.cpu().double().numpy().ravel(),f.cpu().double().numpy().reshape(len(group),len(z),3)
            batches=[predict(frames[k:k+32]) for k in range(0,len(frames),32)]
            e,f=(np.concatenate(arr) for arr in zip(*batches))
            # Independently rebatch part of every new evaluation.
            check_e,check_f=predict(frames[:11])
            np.testing.assert_allclose(check_e,e[:11],rtol=5e-6,atol=.025)
            np.testing.assert_allclose(check_f,f[:11],rtol=5e-4,atol=3e-3)
            de=e-energy; df=f-force
            frame_force=abs(df).mean((1,2));frame_energy=abs(de)
            np.testing.assert_allclose(frame_force.mean(),np.sum(abs(df))/df.size)
            record=dict(molecule=molecule,seed=seed,variant=variant,checkpoint_sha256=digest,
                energy_mae=float(frame_energy.mean()),force_mae=float(frame_force.mean()),
                force_rmse=float(np.sqrt(np.mean(df**2))),
                cosine=float(((f*force).sum(-1)/(np.linalg.norm(f,axis=-1).clip(1e-8)*
                   np.linalg.norm(force,axis=-1).clip(1e-8))).mean()),
                force_mae_per_frame=frame_force.tolist(),energy_mae_per_frame=frame_energy.tolist())
            records.append(record)
            print(molecule,seed,variant,record["force_mae"],flush=True)
    return dict(ids=ids.tolist(),records=records)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",required=True,type=Path)
    parser.add_argument("--results",required=True,type=Path)
    args=parser.parse_args()
    torch.use_deterministic_algorithms(True)
    for mol in ("ethanol","aspirin"):
        record=evaluate_molecule(args.reference,args.results,mol)
        path=args.results/"neural_confirmation"/f"{mol}.json"
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".partial")
        tmp.write_text(json.dumps(record,allow_nan=False)+"\n");tmp.replace(path)

"""Score saved ridge weights on held-out frames using explicit neighbor triplets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from reviewer_angular_control import features


def unpack(row, name, dimension, indices):
    if name is None:
        coefficients, bias = row["weight"], row["bias"]
    else:
        coefficients, bias = row[name]["weight"], row[name]["bias"]
    parameters = torch.zeros(dimension, dtype=torch.float64)
    parameters[indices] = torch.tensor(coefficients, dtype=torch.float64)
    return parameters, bias


def verify(data, root, molecule):
    with np.load(data / f"matched_{molecule}.npz") as archive:
        positions, energies, forces = (torch.from_numpy(archive[k][1000:]) for k in ("coords", "e", "f"))
        z, ids = torch.from_numpy(archive["z"]), archive["ids"]
    assert all(np.array_equal(seed[1000:], ids[0, 1000:]) for seed in ids)
    grid = torch.arange(504).reshape(-1,7)
    indices = {k:grid[:,v].reshape(-1) for k,v in {
        "p1":[0,1,3,5], "p2":[0,2,4,6], "p1_p2":list(range(7)), "radial":[0]}.items()}
    # The conservative 32-center model stores 72 original coefficients, then the extra 216.
    indices["radial32"] = torch.cat([grid[:,0], torch.arange(504,720)])
    centers = torch.cat([torch.linspace(.5,5.5,8), .5 + (torch.arange(24)+.5)*(5./24)])
    direct = sorted((root/"angle_fits"/molecule).glob("*/*.json"))
    conservative = sorted((root/"conservative_ridge"/molecule).glob("*/*.json"))
    assert (len(direct),len(conservative)) == (12,20)
    records = [json.loads(p.read_text()) for p in direct + conservative]
    for row in records:
        assert row["split_sha256"] == hashlib.sha256(ids[row["seed"]-1].tobytes()).hexdigest()
    de, df, ce, db, cb = [], [], [], [], []
    for row in records[:len(direct)]:
        # Direct radial32 uses 32 contiguous centers for every type pair.
        if row["arm"] == "radial32":
            select = torch.cat([grid[:,0].reshape(9,8),torch.arange(504,720).reshape(9,24)],1).ravel()
        else:
            select = indices[row["arm"]]
        weights, bias = unpack(row,"energy_parameters",720,select)
        de.append(weights); db.append(bias)
        weights, bias = unpack(row,"force_parameters",720,select)
        assert bias == 0
        df.append(weights)
    for row in records[len(direct):]:
        weights, bias = unpack(row,None,720,indices[row["arm"]])
        ce.append(weights); cb.append(bias)
    de, df, ce = map(torch.stack, (de,df,ce))
    db, cb = [torch.tensor(b,dtype=torch.float64) for b in (db,cb)]
    energy_errors, force_errors = [], []
    for start in range(0,len(positions),8):
        pos = positions[start:start+8].requires_grad_()
        main, fmain = features(pos,z,True)
        extra, fextra = features(pos,z,False,radial_centers=centers[8:])
        design = torch.cat([main,extra],-1)
        direct_force = torch.einsum("bacd,md->mbac",torch.cat([fmain,fextra],-1).detach(),df)
        ec = design@ce.T + cb
        gradients = torch.autograd.grad(ec.sum(0),pos,
            grad_outputs=torch.eye(len(ce),dtype=torch.float64),is_grads_batched=True)[0]
        prediction_e = torch.cat([(design.detach()@de.T+db).T,ec.detach().T])
        prediction_f = torch.cat([direct_force,-gradients],0)
        energy_errors.append(prediction_e-energies[start:start+len(pos)])
        force_errors.append(prediction_f-forces[start:start+len(pos)])
    error_e = torch.cat(energy_errors,1)
    error_f = torch.cat(force_errors,1)
    scores = torch.stack([error_e.abs().mean(1),error_f.abs().mean((1,2,3))],1)
    out = []
    for i,(row,(emae,fmae)) in enumerate(zip(records,scores.tolist())):
        differences = np.abs(np.array([emae,fmae]) - [row["energy_mae"],row["force_mae"]])
        # CPU/GPU float32 linspace rounding can differ, amplified by large ridge coefficients.
        tolerance = 1e-3 if i < len(direct) else 1e-7
        assert differences.max() < tolerance, (row["arm"], differences)
        out.append(dict(molecule=molecule,seed=row["seed"],arm=row["arm"],
            head="direct" if i<len(direct) else "conservative",energy_mae=emae,
            force_mae=fmae, max_abs_metric_delta=float(max(differences))))
    return out


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--root",required=True,type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    result=[]
    for molecule in ("ethanol","aspirin"):
        verified=verify(args.data,args.root,molecule)
        result.extend(verified)
        print(molecule,len(verified),max(row["max_abs_metric_delta"] for row in verified),flush=True)
    destination=args.root/"ridge_verification.json"
    temporary=destination.with_suffix(".partial")
    temporary.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    temporary.replace(destination)

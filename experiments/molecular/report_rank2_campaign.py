"""Collect paired native-unit results from scored checkpoints and trajectory records."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


MOLECULES=("ethanol","aspirin")
VARIANTS=("edge","full","full_edge_stf2")
METRICS=("force_mae","energy_mae","force_rmse","cosine")


def average_records(records):
    summary={}
    differences={name:[] for name in ("edge","full")}
    for molecule in MOLECULES:
        metrics={}
        for name in VARIANTS:
            scores=[records[molecule,seed,name] for seed in range(1,5)]
            metrics[name]={k:float(np.mean([s[k] for s in scores])) for k in METRICS}
        contrasts={}
        for control in differences:
            delta=np.array([records[molecule,s,control]["force_mae"]-
                records[molecule,s,"full_edge_stf2"]["force_mae"] for s in range(1,5)])
            differences[control].append(delta)
            contrasts[control]=dict(control_minus_repair_by_seed=delta.tolist(),
                repair_wins=int((delta>0).sum()),mean_gain=float(delta.mean()),
                percent_gain=100*float(delta.mean())/metrics[control]["force_mae"])
        summary[molecule]=dict(means=metrics,force_comparisons=contrasts)
    equal_molecule={}
    for control,data in differences.items():
        seed_means=np.mean(data,axis=0)
        mean=float(seed_means.mean())
        half=float(t.ppf(.975,df=3))*float(seed_means.std(ddof=1))/2
        equal_molecule[control]=dict(equal_molecule_gain=mean,per_seed_gain=seed_means.tolist(),
            paired_t_interval_fixed_molecules=[mean-half,mean+half],
            repair_wins_of_8=int((np.asarray(data)>0).sum()))
    return dict(molecules=summary,equal_molecule_force=equal_molecule)


def trajectory_outcomes(rows):
    summaries=[]
    for row in rows:
        for trajectory in row["trajectories"]:
            history=trajectory["history"]
            for name,offset in (("direct",0),("gradient",4)):
                lengths=np.asarray([h["max_length_ratio"][offset:offset+4] for h in history])
                crossing=[next((h["fs"] for step,h in enumerate(history) if lengths[step,start]>1.5),None)
                          for start in range(4)]
                endpoint=np.asarray(history[-1]["delta_energy"][offset:offset+4])
                summaries.append(dict(molecule=row["molecule"],dt_fs=trajectory["dt_fs"],
                    head=name,first_bond_crossings_fs=crossing,
                    mean_absolute_endpoint_energy=float(abs(endpoint).mean())))
    return summaries


def main(root):
    parent=root.parent
    old=json.loads((parent/"rmd17_architecture_250_verification.json").read_text())
    checked=json.loads((root/"neural_verification.json").read_text())
    historical={(r["molecule"],r["seed"],r["variant"]):r["raw_float64_target_scores"] for r in old}
    confirmed={}
    steps=clipped=0
    for row in checked:
        molecule,seed=row["molecule"],row["seed"]
        folder=root/"manuscript250"/molecule/str(seed)/"full_edge_stf2"
        assert row["best_sha256"]==hashlib.sha256((folder/"best.pt").read_bytes()).hexdigest()
        record=json.loads((folder/"metrics.json").read_text())
        np.testing.assert_allclose(row["scores"]["force_mae"],record["test"]["force_mae"],rtol=5e-4,atol=1e-4)
        historical[molecule,seed,"full_edge_stf2"]=row["scores"]
        steps+=record["steps"];clipped+=record["clipped"]
    for molecule in MOLECULES:
        record=json.loads((root/"neural_confirmation"/f"{molecule}.json").read_text())
        ridge=json.loads((root/"capacity_confirmation"/f"{molecule}.json").read_text())
        assert record["ids"]==ridge["ids"] and len(set(record["ids"]))==1000
        for r in record["records"]:
            np.testing.assert_allclose(r["force_mae"],np.mean(r["force_mae_per_frame"]))
            np.testing.assert_allclose(r["energy_mae"],np.mean(r["energy_mae_per_frame"]))
            confirmed[molecule,r["seed"],r["variant"]]=r
    assert len(checked)==8 and len(confirmed)==24
    old_md=[r for r in json.loads((parent/"reviewer_dynamics.json").read_text())
            if r["variant"]=="full" and r["seed"]==1]
    new_md=json.loads((root/"neural_dynamics.json").read_text())
    assert len(new_md)==len(old_md)==2
    out=dict(historical=average_records(historical),confirmation=average_records(confirmed),
        archived_trajectories=trajectory_outcomes(old_md),repaired_trajectories=trajectory_outcomes(new_md),
        training_steps=steps,clipped_steps=clipped)
    path=root/"comparison_summary.json"
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(out,allow_nan=False,indent=2)+"\n");tmp.replace(path)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)

"""Extract matched and confirmation rMD17 rows using the archived checkpoint indices."""
import argparse
from pathlib import Path

import numpy as np
import torch


def write_or_check(path, values):
    if path.exists():
        with np.load(path) as saved:
            assert set(saved.files) == set(values)
            for name,array in values.items():
                np.testing.assert_array_equal(saved[name],array)
        return
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)


def prepare(source, output, molecule, second_confirmation=False):
    splits=[]
    for seed in (1,2,3,4):
        checkpoint=source/"manuscript250"/molecule/str(seed)/"full/best.pt"
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        splits.append(state["split_ids"].numpy().copy())
    ids=np.stack(splits)
    assert ids.shape==(4,2000) and len(np.unique(ids))==2000
    assert all(np.array_equal(r[1000:],ids[0,1000:]) for r in ids)
    with np.load(source/f"{molecule}.npz") as data:
        count=len(data["energies"])
        standardized=np.random.default_rng(345).permutation(count)[:1536]
        pool=np.setdiff1d(np.arange(count),np.union1d(ids[0],standardized))
        fresh=np.random.default_rng(20261202).choice(pool,1000,replace=False)
        assert not np.intersect1d(ids,fresh).size
        subsets=(("matched",ids[0],ids),("confirmation",fresh,fresh))
        if second_confirmation:
            next_pool=np.setdiff1d(pool,fresh)
            fresh2=np.random.default_rng(20261203).choice(next_pool,1000,replace=False)
            assert not np.intersect1d(np.union1d(ids,fresh),fresh2).size
            subsets=(("confirmation2",fresh2,fresh2),)
        for name,index,split_meta in subsets:
            values=dict(z=data["nuclear_charges"],coords=data["coords"][index],
                        e=data["energies"][index].ravel(),f=data["forces"][index],ids=split_meta)
            write_or_check(output/f"{name}_{molecule}.npz",values)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--second-confirmation",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for molecule in ("ethanol","aspirin"):
        prepare(args.source,args.output,molecule,args.second_confirmation)
        print(molecule,"requested subsets checked",flush=True)

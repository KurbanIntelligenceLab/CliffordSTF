"""Prepare the fixed rMD17 transfer screen without training or loading any model."""
import argparse
from pathlib import Path

import numpy as np
import torch

MOLECULES = ("uracil","benzene","paracetamol","salicylic","azobenzene","toluene","malonaldehyde","naphthalene")


def prepare(source,out,mol,third=False):
    with np.load(source/f"{mol}.npz") as d:
        n=len(d["energies"])
        perm=torch.randperm(n,generator=torch.Generator().manual_seed(0)).numpy()
        reserved=np.r_[perm[:1000],perm[-1000:]]
        short=np.random.default_rng(345).permutation(n)[:1536]
        pool=np.setdiff1d(np.arange(n),np.union1d(reserved,short))
        first=np.random.default_rng(20261202).choice(pool,1000,replace=False)
        test=np.random.default_rng(20261203).choice(np.setdiff1d(pool,first),1000,replace=False)
        if third:
            test=np.random.default_rng(20261204).choice(np.setdiff1d(pool,np.union1d(first,test)),1000,replace=False)
        ids=np.stack([np.r_[perm[:1000][torch.randperm(1000,generator=torch.Generator().manual_seed(s+1)).numpy()],test]
                      for s in range(1,5)])
        assert len(np.unique(ids))==2000 and not np.intersect1d(reserved,test).size
        p=out/f"{'screen3' if third else 'screen'}_{mol}.npz"
        if p.is_file():
            with np.load(p) as saved:
                np.testing.assert_equal(saved["ids"],ids)
            return
        subset=ids[0]
        tmp=p.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream,z=d["nuclear_charges"],coords=d["coords"][subset],
                e=d["energies"][subset].ravel(),f=d["forces"][subset],ids=ids)
        tmp.replace(p)
        print(mol,len(ids[0]),np.unique(d["nuclear_charges"]).tolist(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--third-confirmation",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    molecules=("ethanol","aspirin",*MOLECULES) if args.third_confirmation else MOLECULES
    for molecule in molecules:
        prepare(args.source,args.output,molecule,args.third_confirmation)

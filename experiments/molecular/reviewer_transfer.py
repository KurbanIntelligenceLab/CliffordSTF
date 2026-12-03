"""Cross-molecule force evaluation and a reference-selected near-zero-force challenge."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from rmd17_architecture import model,check_upstream
from rmd17_force_diagnostics import batch

@torch.no_grad()
def main():
    torch.use_deterministic_algorithms(True)
    check_upstream()
    sources={}
    for mol in ['ethanol','aspirin']:
        with np.load(mol+'.npz') as data:
            truth=data['forces']
            ids=torch.randperm(len(truth),generator=torch.Generator().manual_seed(0)).numpy()
            eligible=ids[1000:-1000]
            # Exclude the entire 1,000-frame training and validation pool and original test set.
            weak=eligible[(np.linalg.norm(truth[eligible],axis=-1)<1.).any(axis=1)]
            sources[mol]=(data['coords'],truth,torch.tensor(data['nuclear_charges']),ids[-1000:],weak)
    rows=[]
    for mol in sources:
        for seed in range(1,5):
            for variant in ['l1','edge','full']:
                state=torch.load(Path('manuscript250')/mol/str(seed)/variant/'best.pt',weights_only=True,map_location='cpu')
                opts=argparse.Namespace(**state['options'])
                opts.fused=False
                net=model(opts).eval().requires_grad_(False)
                net.load_state_dict(state['model'])
                for target,(xyz,truth,z,test,weak) in sources.items():
                    ids=weak if target==mol else test
                    if target==mol:
                        assert not np.intersect1d(ids,state['split_ids'].numpy()).size
                    if not len(ids):
                        rows.append(dict(source=mol,target=target,seed=seed,variant=variant,atoms=0,frames=0))
                        continue
                    pred=np.concatenate([net(batch(z.long(),xyz[chunk],torch.float32))[1].cpu().double().numpy().reshape(-1,len(z),3) for chunk in np.array_split(ids,(len(ids)+19)//20)])
                    y=truth[ids]
                    m=np.linalg.norm(y,axis=-1)<1 if target==mol else np.ones(y.shape[:2],bool)
                    f,y=pred[m],y[m]
                    norm=np.linalg.norm(y,axis=-1)*np.linalg.norm(f,axis=-1)
                    assert np.all(norm>0) and np.isfinite(f).all()
                    rows.append(dict(source=mol,target=target,seed=seed,variant=variant,frames=len(ids),atoms=len(y),mae=np.abs(f-y).mean(),cos=((f*y).sum(-1)/norm).mean()))
    Path('reviewer_transfer.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    main()

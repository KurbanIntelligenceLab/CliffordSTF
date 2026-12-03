"""Summarize the archived paired seeds and check the manuscript benchmark transcription."""
import itertools
import json
import re
from pathlib import Path
from statistics import mean, stdev

BASE=Path(__file__).resolve().parents[1]
DATA=BASE/'manuscript_work/data'
T975={4:3.182446305284,6:2.570581835636}
def paired(d):
    n=len(d)
    avg=mean(d)
    radius=T975[n]*stdev(d)/n**0.5
    perm=[abs(mean(v*s for v,s in zip(d,signs))) for signs in itertools.product([-1,1],repeat=n)]
    return dict(n=n,mean=avg,low=avg-radius,high=avg+radius,
                signflip_p=sum(p>=abs(avg)-1e-12 for p in perm)/len(perm),values=d)
def main():
    sheets=json.loads((DATA/'source_results.json').read_text())['sheets']
    def rows(sheet,model):
        header,*body=sheets[sheet]
        return [dict(zip(header,r)) for r in body if r[0]==model]
    def compare(sheet,left,right,fields):
        a={(r['target'],r['seed']):r for r in rows(sheet,left)}
        b={(r['target'],r['seed']):r for r in rows(sheet,right)}
        assert a.keys()==b.keys()
        mols=sorted({m for m,s in a})
        out={}
        for field in fields:
            groups={}
            for mol in mols:
                groups[mol]=paired([a[k][field]-b[k][field] for k in sorted(a) if k[0]==mol])
            groups['equal_molecule_mean']=paired([mean(vals) for vals in zip(*(x['values'] for x in groups.values()))])
            out[field]=groups
        return out
    fields=['test_force_mae','test_energy_mae','test_force_cos']
    primary=compare('MD17','clifford_stf_full','clifford',fields)
    rank=compare('MD17_Ablation','stf_stf2_stf3','stf_stf2',fields)
    catalysis={}
    for sheet in ['OC20_IS2RE','OC20_S2EF','OC22_IS2RE']:
        names=['clifford_new','clifford_stf_full' if sheet.startswith('OC22') else 'clifford_stf_full_new']
        settings=[]
        for name in names:
            rs=sorted([r for r in rows(sheet,name) if r['seed'] in (1,2,3)],key=lambda r:r['seed'])
            assert [r['seed'] for r in rs]==[1,2,3]
            for r in rs:
                config=json.loads(r['training_config'])
                settings.append({k:config.get(k) for k in ['optimizer','batch_size','lr','grad_clip','early_stopping','loss','weight_decay','ema','grad_accum_steps']})
                assert r['best_epoch']<=50
            catalysis[sheet+'/'+name]={k:mean(r[k] for r in rs) for k in rs[0] if k.startswith('val_') and ('mae' in k or 'cos' in k)}
        assert all(c==settings[0] for c in settings)
    source=json.loads((DATA/'cliffordip_published_and_allseed.json').read_text())['published_rmd17_table_S7_eV']
    tex=(BASE/'rev_dd_template/sections/experiments.tex').read_text().split('% END GENERATED TABLE: tab_rmd17_permol')[0]
    model=''
    comparisons=0
    for line in tex.splitlines():
        if ' & $f$ &' not in line and ' & $e$ &' not in line:continue
        name,metric,*values=line.split('&')
        if name.strip():model=re.sub(r'\$L\{=\}(\d)\$',r'(L=\1)',name.strip())
        if 'this work' in model:continue
        use=next(k for k in source if re.sub(r'[^a-z0-9]','',k.lower())==re.sub(r'[^a-z0-9]','',model.lower()))
        arr=[float(re.search(r'\d+\.\d+',v)[0]) for v in values]
        assert arr==source[use][metric.strip().strip('$').upper()],(model,metric)
        comparisons+=len(arr)
    result=dict(primary=primary,rank_three=rank,catalysis=catalysis,checked_cells=comparisons)
    (Path(__file__).parent/'reviewer_archives.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    main()

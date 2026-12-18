#!/usr/bin/env python3
"""Public Phase 6 entry point. Only publish complete, checked results."""
import csv, json, os
from pathlib import Path
from finalize_phase6 import PH, ROOT, rollup, read, write, DS
from phase6_p3_rollup import combine
from check_phase6_inputs import earlier, published, inventory
def main():
    earlier()
    published()
    inventory()
    with (PH/'dataset_hashes.csv').open() as src:
        seen={r['dataset'] for r in csv.DictReader(src) if r['matches']=='True'}
    assert seen==set(DS)
    work=PH/'logs'/'verified'
    work.mkdir(parents=True,exist_ok=True)
    data=rollup(work,False)
    checks=combine(work)
    for k,n in {'overall_performance':50,'per_missing_rate':500,'whole_modality':300,'run_manifest':175,
                'core_ablation':14,'preprocessing_control':7,'validation':15}.items():
        assert len(data[k])==n,(k,len(data[k]))
    for file,name in [('branch_predictability','branches'),('cross_modal_intervention','interventions'),
                      ('missing_branch_contribution','contribution')]:
        rows=[]
        for row in checks[name]:
            if row['cohort']!='primary': continue
            out={}
            for k,x in row.items():
                field=k
                if name!='branches' and k.endswith('_mean'): field=k[:-5]
                if field=='n_samples': field='avg_n_samples'
                out[field]=x
            rows.append(out)
        write(work/(file+'.csv'),rows)
    for f in work.iterdir():
        if f.suffix in {'.csv','.json'}:
            os.replace(f,PH/f.name)
    print('All Phase 6 CSVs checked and published.')
if __name__=='__main__': main()


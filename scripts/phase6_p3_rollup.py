"""Summarize the frozen P3 seed diagnostics without overwriting the initial P3 release."""
from collections import defaultdict
import statistics as st
import argparse
from finalize_phase6 import PH, read, write, describe, S3, S5, DS

def combine(out,partial=False):
    paths=PH/'p3_seed'
    groups={'branches':('condition','branch'), 'interventions':('dropped_target','intervention'),
            'contribution':('regime','case')}
    rows=defaultdict(list)
    audits={}
    for ds in DS:
        split=paths/f'{ds}_split.json'
        if partial and not split.exists(): continue
        audits[ds]=read(split)
        for model in (['G02'] if ds=='mosei' else ['G02','G06']):
            for s in (S5 if model=='G02' else S3):
                f=paths/f'{model}_{ds}_s{s}.json'
                if partial and not f.exists(): continue
                data=read(f)
                assert len(data['branches'])==24 and len(data['interventions'])==12
                assert len(data['contribution'])>=13 if model=='G02' else not data['contribution']
                for table,cols in groups.items():
                    seen=set()
                    for r in data[table]:
                        assert (r['dataset'],r['model'],r['seed'])==(ds,model,s)
                        if r.get('regime')=='asymmetric_random_zero_subset': continue
                        key=tuple(r[c] for c in cols)
                        assert key not in seen
                        seen.add(key)
                        if table=='contribution':
                            for target in 'ACD':
                                assert abs(sum(r[f'B_vs_{target}_{k}_pct'] for k in ['imp','deg','tie'])-100)<1e-5
                        rows[table].append(r)
    merged={}
    for table,cols in groups.items():
        if not rows[table]: continue
        label=('dataset','model',*cols)
        group=defaultdict(list)
        def tag(r): return tuple(r[k] for k in label)
        for r in rows[table]: group[tag(r)].append(r)
        nums=[k for k in rows[table][0] if k not in (*label,'seed')]
        if table=='contribution':
            by_regime=defaultdict(list)
            for r in rows[table]:
                by_regime[r['dataset'],r['model'],r['regime'],r['seed']].append(r)
            for (ds,model,regime,s),batch in by_regime.items():
                group[ds,model,regime,'REGIME_MEAN'].append(dict(seed=s,**{k:st.mean(r[k] for r in batch) for k in nums}))
        merged[table]=[]
        for key,batch in group.items():
            for cohort,ss in [('primary',S5 if key[1]=='G02' else S3),('paired3',S3)]:
                sample=[x for x in batch if x['seed'] in ss]
                if not sample: continue
                if not partial and 'zero_subset' not in str(key):
                    assert len(sample)==len(ss),(key,len(sample),ss)
                record=dict(zip(label,key))
                record.update(cohort=cohort,n_seeds=len(sample),seeds='|'.join(str(r['seed']) for r in sample))
                if table=='contribution':
                    for k in ('A','C','D'):
                        record[f'B_vs_{k}_wins']=sum(r['B_vs_'+k+'_mae_diff'] < -1e-7 for r in sample)
                    record['A_C_equivalent_all']=all(r['max_abs_A_minus_C']<1e-6 for r in sample)
                record.update(describe([{k:r[k] for k in nums} for r in sample]))
                merged[table].append(record)
        write(out/f'p3_{table}_by_seed.csv',rows[table])
        write(out/f'p3_{table}_summary.csv',merged[table])
    if not partial:
        # The original aggregates refer to 5/5/3 seeds. Check identical conditions and masks.
        prev=read(PH/'phase6_p3_full.json')
        drift=[]
        for name,dest,keys in [
            ('branch_predictability','branches',[('MAE_mean','MAE_mean'),('Corr_mean','Corr_mean')]),
            ('cross_modal_intervention','interventions',[('branch_MAE','branch_MAE_mean'),('mu_sens','mu_sens_mean'),('joint_MAE','joint_MAE_mean')]),
            ('missing_branch_contribution','contribution',[(k+'_MAE',k+'_MAE_mean') for k in ('A_obs_only','B_uniform_all','C_comp_weighted','D_unc_weighted')])]:
            for row in prev[name]:
                if row.get('regime','').endswith('_zero_subset'): continue # initial report dropped subsets with n<10
                candidates=[r for r in merged[dest] if r['cohort']==('paired3' if row['dataset']=='mosei' else 'primary')
                    and all(r[x]==row[x] for x in ('dataset',*groups[dest])) and r['model']==row.get('model','G02')]
                assert len(candidates)==1
                for k,j in keys:
                    diff=abs(row[k]-candidates[0][j])
                    drift.append(dict(original=name,case='|'.join(row[x] for x in groups[dest]),dataset=row['dataset'],
                                      model=row.get('model','G02'),metric=k,original_value=row[k],replay_value=candidates[0][j],abs_diff=round(diff,8)))
        write(out/'p3_consistency.csv',drift)
        print('P3 maximum aggregate drift',max(r['abs_diff'] for r in drift))
        assert max(r['abs_diff'] for r in drift)<0.00011
    print('P3 records',[(k,len(v)) for k,v in rows.items()])
    return merged

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--preview',action='store_true')
    args=ap.parse_args()
    combine(PH/'logs/preview' if args.preview else PH,args.preview)


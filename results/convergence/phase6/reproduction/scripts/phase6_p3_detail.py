"""Recover seed-level P3 statistics previously discarded after aggregation. No fitting or selection."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from audit_phase6_p3 import (OUT_DIR, RawSplitCache, STRESS_6, ASYM_4, HIGH_3, run_section_5_2_intervention,
    load_minimal_model, forward_collect, combine_strategies, win_loss_stats, extract_std_metrics)
from scripts.eval_harness import LockedEvalDataset

def audit_cache(cache):
    out={}
    ids={}
    for sp,split in cache.splits.items():
        ids[sp]=set(map(str,split['ids']))
        out[sp]={'n':len(split['labels']),'distinct_ids':len(ids[sp])}
    for a,b in [('train','valid'),('train','test'),('valid','test')]:
        out[a+'_'+b+'_overlap']=len(ids[a]&ids[b])
    part=cache.splits['test']
    for name,rates in STRESS_6[:3]:
        data=LockedEvalDataset(part,rates,1111)
        if name=='drop_L':
            content=(data.text_valid_mask>0)&(data.text_obs_mask==0)
            assert np.all(data.text_m[:,0,:][content]==100)
            assert np.all(data.text_obs_mask.sum(-1)==2)
        else:
            assert np.count_nonzero(data.audio_m if name=='drop_A' else data.vision_m)==0
        assert np.all(data.audio_valid_mask.sum(-1)==part['audio_lengths'])
        assert np.all(data.vision_valid_mask.sum(-1)==part['vision_lengths'])
    out['drop_masks_checked']=True
    return out

def extract(ds,m,seed,split,dev):
    model=load_minimal_model(m,ds,seed,dev)
    rows={'branches':[], 'interventions':[], 'contribution':[]}
    tag=dict(dataset=ds,model=m,seed=seed)
    frozen=json.loads((OUT_DIR/'test_runs'/f'{m}_{ds}_s{seed}_test.json').read_text())
    assert frozen['model_class']=='CAREMSA_Minimal'
    def strategies(cond,regime,mu,var,comp,y):
        preds=combine_strategies(mu,var,comp)
        zero=(comp.min(axis=1)<=1.e-6)&(comp.max(axis=1)>1.e-6)
        row=dict(tag,case=cond,regime=regime,n_samples=len(y),zero_and_observed=int(zero.sum()),
                 max_abs_A_minus_C=float(np.max(np.abs(preds['A_obs_only']-preds['C_comp_weighted']))))
        for key,p in preds.items():
            row.update({key+'_'+k:v for k,v in extract_std_metrics(ds,p,y).items() if k!='MAE_unc'})
            if key[0]!='B':
                stats=win_loss_stats(preds['B_uniform_all'],p,y,ds)
                for k,v in zip(('imp_pct','deg_pct','tie_pct','mae_diff'),stats):
                    row[f'B_vs_{key[0]}_{k}']=v
        rows['contribution'].append(row)
        if regime=='high_random' and zero.sum()>=10:
            strategies(cond,regime+'_zero_subset',mu[zero],var[zero],comp[zero],y[zero])
    for cond,rates in STRESS_6+(ASYM_4+HIGH_3 if m=='G02' else []):
        mu,var,comp,pred,y=forward_collect(model,split,rates,seed,dev)
        assert np.allclose(pred,mu.mean(1),atol=1e-6)
        if cond.startswith(('drop','only')):
            for i,branch in enumerate(['L','A','V','Joint']):
                z=mu[:,i] if i<3 else pred
                row=dict(tag,condition=cond,branch=branch,**extract_std_metrics(ds,z,y))
                row.update(pred_std=float(np.std(z.astype(np.float64))),n_unique=int(len(np.unique(z))))
                rows['branches'].append(row)
                if i<3 and rates[i]==1:
                    assert np.all(comp[:,i]==0), (ds,cond,branch,comp[:,i].max())
                if i==3:
                    ref=frozen['test']['proto_B_per_case'][cond]['MAE']
                    assert abs(row['MAE']-ref)<0.00011,(tag,cond,ref,row['MAE'])
        if m=='G02':
            category={'drop':'complete_drop','only':'single_modality','asym':'asymmetric_random','high':'high_random'}
            strategies(cond,category[cond.split('_')[0]],mu,var,comp,y)
    iv=run_section_5_2_intervention(model,split,ds,seed,model.a_std,model.v_std,dev)
    for mod,group in iv.items():
        for case,values in group.items():
            rows['interventions'].append(dict(tag,dropped_target=mod,intervention=case,**values))
    return rows

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--confirm_frozen',action='store_true',required=True)
    a.add_argument('--datasets',nargs='+',default=['mosi','sims','mosei'])
    a.add_argument('--additional',action='store_true',help='Only assess G02 MOSEI 1114 and 1115')
    args=a.parse_args()
    if args.additional: args.datasets=['mosei']
    torch.set_num_threads(4)
    out=OUT_DIR/'p3_seed'
    out.mkdir(exist_ok=True)
    for ds in args.datasets:
        cache=RawSplitCache(ds)
        audit=audit_cache(cache)
        print(ds,audit,flush=True)
        (out/f'{ds}_split.json').write_text(json.dumps(audit,indent=2))
        split=cache.splits['test']
        del cache
        for m in (['G02','G06'] if ds!='mosei' else ['G02']):
            seeds=(1114,1115) if args.additional else range(1111,1116 if ds!='mosei' and m=='G02' else 1114)
            for seed in seeds:
                f=out/f'{m}_{ds}_s{seed}.json'
                if f.exists(): continue
                start=time.time()
                row=extract(ds,m,seed,split,torch.device('cuda'))
                tmp=f.with_suffix('.tmp')
                tmp.write_text(json.dumps(row,allow_nan=False,indent=2))
                tmp.replace(f)
                print(f.name,round(time.time()-start,1),'seconds','peak MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
                torch.cuda.empty_cache()
        del split


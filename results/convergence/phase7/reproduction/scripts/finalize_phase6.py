#!/usr/bin/env python3
"""Strict offline Phase 6 rollup. Does not train, load weights, or select models."""
import argparse, csv, itertools, json, math, statistics as stats, hashlib
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
CV = ROOT/'results/convergence'
PH = CV/'phase6'
HIS = ROOT/'results/final'
BASE = PH/'baselines'
DS = ('mosi','sims','mosei')
S3 = (1111,1112,1113)
S5 = S3+(1114,1115)
RATES = [f'{n/10:.1f}' for n in range(10)]
WHOLE = ('drop_L','drop_A','drop_V','only_L','only_A','only_V')
MODELS = ('G02','G01','G03','G02_fixedvar','G04','G05','G06')
SCHEMA = {'MAE':'MAE','Corr':'Corr','Acc5':'Mult_acc_5'}
EN = dict(SCHEMA,Acc7='Mult_acc_7',Acc2_Has0='Has0_acc_2',F1_Has0='Has0_F1',
          Acc2_Non0='Non0_acc_2',F1_Non0='Non0_F1')
ZH = dict(SCHEMA,Acc3='Mult_acc_3',Acc2='Mult_acc_2',Weighted_F1='F1_true')
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def write(p, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    temp=p.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    temp.replace(p)
def metrics(ds,row):
    out={k:float(row[v]) for k,v in (ZH if ds=='sims' else EN).items()}
    assert all(math.isfinite(v) for v in out.values())
    assert out['MAE']>=0 and abs(out['Corr'])<=1
    assert all(0<=v<=100 for k,v in out.items() if k not in ('MAE','Corr'))
    return out
def check_mean(items,avg):
    for k in avg:
        assert abs(stats.mean(i[k] for i in items)-avg[k])<0.000051,(avg,k)
def describe(rows,prefix=''):
    out={}
    for k in rows[0]:
        data=[x[k] for x in rows]
        out[prefix+k+'_mean']=round(stats.mean(data),7)
        out[prefix+k+'_std']=round(stats.pstdev(data),7)
    return out
def band(ds, per, rates):
    a=[metrics(ds,per[k]) for k in rates]
    return {k:stats.mean(x[k] for x in a) for k in a[0]}
def seed_id(d):
    return int(d.get('seed',d.get('training_seed',-1)))
def specs(ds):
    main=S3 if ds=='mosei' else S5
    for method,k in [('RECAP','recap'),('LNLN','lnln'),('Baseline-MMT','mmt'),('ALMT','almt'),('CARE-v3','care_msa')]:
        for s in main if k in ('mmt','care_msa') else S3:
            new=k=='almt' or (ds=='mosei' and (k=='recap' or (k=='lnln' and s!=1111)))
            yield method,s,(BASE if new else HIS)/f'{k}_{ds}_s{s}.json'
    for method,k in [('C000','C000'),('C111','C111'),('CARE-Lite','P2B_C011_comp_rec'),('C011','C011'),('P2A-plain','P2A_C100_plain')]:
        if ds=='mosei' and k.startswith('P2A'): continue
        for s in main:
            yield method,s,CV/'final_locked_test'/f'{k}_{ds}_s{s}_test.json'
    for m in MODELS:
        if ds=='mosei' and m!='G02': continue
        for s in S5 if m=='G02' else S3:
            yield m,s,PH/'test_runs'/f'{m}_{ds}_s{s}_test.json'
    if ds=='sims':
        for method,stem in [('MMT-RawMatched','mmt_sims_raw_matched'),('MMT+RobustNorm','mmt_sims_norm'),('RECAP+RobustNorm','recap_sims_norm')]:
            for s in S3:
                yield method,s,BASE/f'{stem}_s{s}.json'
def source(p):
    return {HIS:'historical_baseline',BASE:'phase6_baseline',CV/'final_locked_test':'historical_locked',PH/'test_runs':'phase6_locked'}[p.parent]
def valcheck(ds,m,s,d):
    stem=f'{m}_{ds}_s{s}.json'
    path=PH/'val_runs'/stem
    if not path.exists(): path=CV/'phase5/screening'/stem
    v=read(path)
    assert d['config_name']==m and d['model_class']=='CAREMSA_Minimal'
    assert v['dataset']==ds and v['training_seed']==s and v['status']=='completed' and 'test' not in v
    assert v['evaluation_mask_seeds']==[2026,2027] and set(v['per_rate_metrics'])==set(RATES)
    assert abs(v['checkpoint_reload_mae_diff'])<1e-4
    assert d['checkpoint_path']==v['checkpoint_path'] and d['best_val_epoch']==v['best_val_epoch'] and d['checkpoint_type']==v['checkpoint_type']
    assert d['full_config']==v['full_config']
    c=d['full_config']
    assert c['use_cross_modal_attn'] is False if m=='G06' else c.get('use_cross_modal_attn',True)
    assert c['use_local_reconstruction']==(m not in ('G04','G05'))
    assert c['use_complete_branch']==(m!='G05')
    assert c['use_beta_nll']==(m!='G03') and c['use_variance_head']==(m not in ('G03','G02_fixedvar'))
    assert c['use_variance_routing']==c['use_ranking_loss']==(m=='G01')
    assert c.get('fixed_var_value')==(1.0 if m=='G02_fixedvar' else None)
    assert not c['use_syn_fusion'] and c['epochs']==(10 if ds=='mosei' else 45)
    return v,path
def compare(vals,ref,prefix):
    delta=[a-b for a,b in zip(vals,ref)]
    # Exact paired sign-flip test. All subsets incl. observed, no asymptotic normal approximation.
    stat=abs(sum(delta))
    p=sum(abs(sum(x*y for x,y in zip(delta,sgn)))>=stat-1e-10
          for sgn in itertools.product([-1,1],repeat=len(vals))) / 2**len(vals)
    return {prefix+'delta_vs_G02':round(stats.mean(delta),7),
            prefix+'pct_vs_G02':round(100*stats.mean(delta)/stats.mean(ref),4),
            prefix+'delta_std':round(stats.pstdev(delta),7),prefix+'worse_than_G02':sum(a>0 for a in delta),
            prefix+'better_than_G02':sum(a<0 for a in delta),prefix+'p_signflip_2s':p}
def rollup(out,preview):
    raw=defaultdict(dict)
    vals=defaultdict(dict)
    records=[]
    missing=[]
    for ds in DS:
        for m,s,path in specs(ds):
            if not path.exists() and preview and (path.parent==BASE or (ds=='mosei' and m=='G02' and s>=1114)):
                missing.append(path.name)
                continue
            d=read(path)
            assert d['dataset']==ds and seed_id(d)==s and d.get('status','completed')=='completed',path
            assert d.get('test_mask_seed',s)==s and s not in raw[ds,m]
            t=d['test']
            assert set(t['proto_A_per_r'])==set(RATES) and set(t['proto_B_per_case'])==set(WHOLE)
            for key in ['A','B']:
                rows=t['proto_A_per_r' if key=='A' else 'proto_B_per_case']
                check_mean([metrics(ds,z) for z in rows.values()],metrics(ds,t[f'proto_{key}_avg']))
            metrics(ds,t['proto_C_noisy'])
            raw[ds,m][s]=t
            row=dict(dataset=ds,method=m,seed=s,source=source(path),path=str(path.relative_to(ROOT)),
                     sha256=hashlib.sha256(path.read_bytes()).hexdigest(),best_epoch=d['best_val_epoch'],
                     checkpoint_type=d.get('checkpoint_type','raw'),test_MAE=t['proto_A_avg']['MAE'],
                     test_Corr=t['proto_A_avg']['Corr'],test_B=t['proto_B_avg']['MAE'],test_C=t['proto_C_noisy']['MAE'])
            if m in MODELS:
                v,vp=valcheck(ds,m,s,d)
                vals[ds,m][s]=v
                row.update(validation=str(vp.relative_to(ROOT)),val_MAE=v['architecture_selection_metrics']['MAE'],
                           val_checkpoint_MAE=v['checkpoint_selection_metrics']['MAE'],
                           checkpoint_path=d['checkpoint_path'],model_class=d['model_class'],mask_seed=d['test_mask_seed'])
            records.append(row)
    tables=defaultdict(list)
    tables['run_manifest']=records
    def summary(ds,m,seeds):
        ts=[raw[ds,m][s] for s in seeds]
        row=dict(dataset=ds,method=m,n_seeds=len(seeds),seeds='|'.join(map(str,seeds)))
        for name,group in [('',[metrics(ds,t['proto_A_avg']) for t in ts]),
                           ('High_',[band(ds,t['proto_A_per_r'],RATES[7:]) for t in ts]),
                           ('Clean_',[metrics(ds,t['proto_A_per_r']['0.0']) for t in ts]),
                           ('B_',[metrics(ds,t['proto_B_avg']) for t in ts]),
                           ('C_',[metrics(ds,t['proto_C_noisy']) for t in ts])]:
            row.update(describe(group,name))
        return row
    for (ds,m),data in raw.items():
        seeds=sorted(data)
        row=summary(ds,m,seeds)
        row['source']='|'.join(sorted({r['source'] for r in records if (r['dataset'],r['method'])==(ds,m)}))
        tables['overall_performance'].append(row)
        base=dict(dataset=ds,method=m,n_seeds=len(seeds),seeds=row['seeds'])
        groups=[base]
        if m=='G02' and len(seeds)>3:
            paired_row=summary(ds,m,S3)
            paired_row.update(method='G02-paired3',source='phase6_locked_paired_subset')
            tables['overall_performance'].append(paired_row)
            groups.append(dict(base,method='G02-paired3',n_seeds=3,seeds='1111|1112|1113'))
        for group in groups:
            subset=seeds[:group['n_seeds']]
            for r in RATES:
                tables['per_missing_rate'].append(dict(group,missing_rate=r,**describe([metrics(ds,data[s]['proto_A_per_r'][r]) for s in subset])))
            for case in WHOLE:
                tables['whole_modality'].append(dict(group,condition=case,**describe([metrics(ds,data[s]['proto_B_per_case'][case]) for s in subset])))
        if m!='G02':
            paired=sorted(set(seeds)&set(raw[ds,'G02']))
            entry=dict(dataset=ds,method=m,seeds='|'.join(map(str,paired)),n_seeds=len(paired))
            for key,proto in [('A','proto_A_avg'),('B','proto_B_avg'),('C','proto_C_noisy')]:
                ref=[raw[ds,'G02'][s][proto]['MAE'] for s in paired]
                ms=[data[s][proto]['MAE'] for s in paired]
                entry.update({key+'_G02':round(stats.mean(ref),7),key+'_method':round(stats.mean(ms),7)})
                entry.update(compare(ms,ref,key+'_'))
            tables['paired_comparisons'].append(entry)
    for (ds,m),by_seed in vals.items():
        all_v=[metrics(ds,v['architecture_selection_metrics']) for v in by_seed.values()]
        tables['validation'].append(dict(dataset=ds,method=m,n_seeds=len(all_v),**describe(all_v)))
        if ds=='mosei': continue
        row=summary(ds,m,S3)
        v=[metrics(ds,by_seed[s]['architecture_selection_metrics']) for s in S3]
        row.update(describe(v,'val_'))
        row.update(describe([band(ds,by_seed[s]['per_rate_metrics'],RATES[7:]) for s in S3],'val_High_'))
        for key,items,ref in [
          ('val_', [x['MAE'] for x in v],[vals[ds,'G02'][s]['architecture_selection_metrics']['MAE'] for s in S3]),
          ('test_', [raw[ds,m][s]['proto_A_avg']['MAE'] for s in S3],[raw[ds,'G02'][s]['proto_A_avg']['MAE'] for s in S3])]:
            row.update(compare(items,ref,key))
            row.update({key+'MAE_s'+str(s):x for s,x in zip(S3,items)})
        tables['core_ablation'].append(row)
    for m,norm,design in [('Baseline-MMT',False,'historical'),('MMT-RawMatched',False,'paired_mmt'),('MMT+RobustNorm',True,'paired_mmt'),
                          ('RECAP',False,'historical_200+200_bs64'),('RECAP+RobustNorm',True,'exploratory_100+100_bs32'),
                          ('C000',True,'foundation'),('G02',True,'candidate')]:
        if not raw.get(('sims',m)): continue
        ss=sorted(raw['sims',m])[:3]
        row=summary('sims',m,ss)
        row.update(use_robust_norm=norm,design=design)
        row.update({f'MAE_s{s}':raw['sims',m][s]['proto_A_avg']['MAE'] for s in ss})
        tables['preprocessing_control'].append(row)
    audit=read(PH/'phase6_p3_full.json')
    assert audit['split']=='test'
    for name,n in [('branch_predictability',120),('cross_modal_intervention',60),('missing_branch_contribution',63)]:
        with (PH/'p3_initial'/(name+'.csv')).open() as f: rows=list(csv.DictReader(f))
        assert len(rows)==len(audit[name])==n
        assert all({k:str(v) for k,v in a.items()}==b for a,b in zip(audit[name],rows))
    for r in audit['branch_predictability']:
        if r['branch']!='Joint': continue
        ts=raw[r['dataset'],r['model']]
        ma=stats.mean(ts[s]['proto_B_per_case'][r['condition']]['MAE'] for s in sorted(ts)[:r['n_seeds']])
        assert abs(ma-r['MAE_mean'])<0.00006,(r,ma)
    for r in audit['missing_branch_contribution']:
        for k in 'ACD':
            assert abs(sum(r[f'B_vs_{k}_{w}_pct'] for w in ('imp','deg','tie'))-100)<0.05
        if r['regime'] in ('complete_drop','single_modality'):
            assert abs(r['A_obs_only_MAE']-r['C_comp_weighted_MAE'])<=1e-4
    for k,rows in tables.items(): write(out/(k+'.csv'),rows)
    summary=dict(missing=missing,preview=preview,ddof=0,**tables)
    (out/'phase6_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('Inputs',len(records),'missing',missing,'tables',{k:len(v) for k,v in tables.items()})
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--preview',action='store_true',help='Allow missing baselines. Writes only to logs/preview.')
    args=parser.parse_args()
    out=PH/'logs/preview' if args.preview else PH
    out.mkdir(parents=True,exist_ok=True)
    rollup(out,args.preview)


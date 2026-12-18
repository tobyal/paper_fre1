"""Phase 7. No model inference. Build strict paired cohorts and verify historical anchors."""
import json, itertools
import numpy as np
import pandas as pd
from diagnose_phase7 import (R,P,Q,read,write_df,RATES,WHOLE,ASYM,canonical,check_mean,digest,F)

B=list(WHOLE)
GROUPS=dict(clean=RATES[:1],low=RATES[1:4],medium=RATES[4:7],high=RATES[7:],
            all10=RATES,whole6=B,drop3=B[:3],only3=B[3:],asym4=ASYM)
MET=['MAE','Corr','Acc2','F1','Acc5','Acc7_or_3','Acc7','Acc3','Acc2_Non0','F1_Non0']
KEY=['dataset','model','seed']
PAIRS=read(F)['protocol']['key_comparisons']

def load(name):
    return pd.read_csv(Q/f'{name}.csv',dtype={'condition':str},low_memory=False)

def bands(df,extra=(),groups=GROUPS):
    out=[df]
    keys=KEY+list(extra)
    for k,cs in groups.items():
        z=df.loc[df.condition.isin(cs)]
        if z.empty:
            continue
        assert not z.duplicated(keys+['condition']).any()
        grouped=z.groupby(keys,sort=False)
        assert (grouped.size()==len(cs)).all(),k
        vals=grouped.mean(numeric_only=True)
        vals=vals.mask(grouped[vals.columns].count()!=len(cs))
        out.append(vals.reset_index().assign(condition=k))
    return pd.concat(out,ignore_index=True)

def summary(df,extra=(),optional=False):
    # No backfill from other seeds. Flag all partially or wholly undefined metrics.
    keys=['dataset','model','condition']+list(extra)
    parts=[]
    for tag,sel,n in [('paired3',(df.dataset!='mosei') & (df.seed<=1113),3),('G02_all5',df.model=='G02',5)]:
        z=df[sel].copy()
        assert not z.duplicated(keys+['seed']).any()
        if z.empty:
            continue
        gs=z.groupby(keys,sort=False)
        if not optional:
            assert gs.seed.nunique().eq(n).all(),gs.size().loc[lambda a:a!=n]
        means=gs.mean(numeric_only=True).drop(columns='seed')
        counts=gs[means.columns].count()
        std=gs[means.columns].std(ddof=0)
        header=pd.DataFrame(dict(cohort=tag,n_seeds=gs.size(),seeds=gs.seed.agg(lambda v:'|'.join(map(str,sorted(v))))))
        data={}
        for c in means.columns:
            valid=(counts[c]==gs.size())
            data[c+'_mean']=means[c].where(valid)
            data[c+'_std']=std[c].where(valid)
            if c in ['r_mean','r_LA','r_LV','r_AV','r_weighted_direct','Corr']:
                data[c+'_n_valid']=counts[c]
        parts.append(pd.concat([header,pd.DataFrame(data)],axis=1).reset_index())
    return pd.concat(parts,ignore_index=True)

def paired(name,df,fields,extra=(),contrasts=PAIRS):
    df=df[(df.dataset!='mosei') & (df.seed<=1113)]
    keys=['dataset','condition',*extra,'seed']
    tables=[]
    for diff in contrasts:
        m,b=diff.split('-')
        a,c=[df[df.model==s].set_index(keys)[fields].sort_index() for s in (m,b)]
        assert not a.empty and a.index.equals(c.index) and a.index.is_unique,diff
        d=(a-c).reset_index()
        tables.append(d.assign(contrast=diff))
    delta=pd.concat(tables,ignore_index=True)
    write_df(name+'_by_seed',delta[['dataset','contrast','seed','condition',*extra,*fields]])
    out=[]
    for idx,x in delta.groupby(['dataset','contrast','condition',*extra],sort=False):
        x=x.sort_values('seed')
        assert x.seed.tolist()==[1111,1112,1113]
        row=dict(zip(['dataset','contrast','condition',*extra],idx))
        for k in fields:
            a=x[k].values
            if not np.isfinite(a).all():
                continue
            row.update({k+'_delta':a.mean(),k+'_delta_std':a.std(),k+'_negative':int((a<0).sum()),k+'_positive':int((a>0).sum())})
            if k=='MAE':
                row.update({f'MAE_d{s}':v for s,v in zip(x.seed,a)})
                null=np.abs(np.array(list(itertools.product([-1,1],repeat=3)))@a/3)
                row['MAE_exact_signflip_p']=np.mean(null>=abs(a.mean())-1e-12)
        out.append(row)
    write_df(name,out)
    return pd.DataFrame(out)

def official():
    manifest,core,vals=[],[],[]
    for r in read(F)['runs']:
        ds,m,s=r['dataset'],r['model'],r['seed']
        tag=dict(dataset=ds,model=m,seed=s)
        vp,tp=R/r['val'],R/r['test']
        v,t=read(vp),read(tp)
        assert digest(vp)==r['val_sha256']
        assert v['status']==t['status']=='completed' and 'test' not in v
        assert t['test_mask_seed']==s==t['training_seed'] and t['config_name']==m and t['dataset']==ds
        assert all(v[k]==t[k] for k in ['full_config','best_val_epoch','checkpoint_type','checkpoint_path'])
        if m!='G07':
            assert digest(tp)==r['test_sha256']
        d=t['test']
        assert set(d['proto_A_per_r'])==set(RATES) and set(d['proto_B_per_case'])==set(B)
        check_mean(d['proto_A_per_r'].values(),d['proto_A_avg'])
        check_mean(d['proto_B_per_case'].values(),d['proto_B_avg'])
        for k,score in {**d['proto_A_per_r'],**d['proto_B_per_case'],'noise_C':d['proto_C_noisy'],
                        'all10':d['proto_A_avg'],'whole6':d['proto_B_avg']}.items():
            core.append(dict(**tag,condition=k,**canonical(ds,score)))
        for k,score in {**v['per_rate_metrics'],'all10':v['architecture_selection_metrics']}.items():
            vals.append(dict(**tag,condition=k,**canonical(ds,score)))
        pp=Q/f'predictions/{m}_{ds}_s{s}.npz'
        manifest.append(dict(**{**r,'test_sha256':digest(tp)},best_val_epoch=v['best_val_epoch'],
            checkpoint_type=v['checkpoint_type'],reload_diff=v['checkpoint_reload_mae_diff'],
            selection_MAE=v['checkpoint_selection_metrics']['MAE'],validation_MAE=v['architecture_selection_metrics']['MAE'],
            test_MAE=d['proto_A_avg']['MAE'],test_mask_seed=s,source='phase7' if m=='G07' else 'reused',
            predictions=str(pp.relative_to(R)) if pp.exists() else '',predictions_sha256=digest(pp) if pp.exists() else ''))
    write_df('run_manifest',manifest)
    z=bands(pd.DataFrame(core),groups={k:v for k,v in GROUPS.items() if k not in ('all10','whole6','asym4')})
    val=bands(pd.DataFrame(vals),groups={k:GROUPS[k] for k in ('clean','low','medium','high')})
    c=summary(z)
    write_df('core_ablation_by_seed',z)
    write_df('per_missing_rate',c[c.condition.isin(RATES)])
    write_df('core_ablation',c[~c.condition.isin(RATES)])
    write_df('validation',summary(val))
    write_df('validation_by_seed',val)
    paired('paired_validation',val,MET)
    paired('paired_changes',z,MET)
    historical=pd.read_csv(P/'core_ablation.csv')
    for x in historical[historical.method.isin(['G02','G03','G06','G02_fixedvar'])].itertuples():
        t=c[(c.cohort=='paired3')&(c.model==x.method)&(c.dataset==x.dataset)]
        for condition,prefix in [('all10',''),('high','High_'),('clean','Clean_'),('whole6','B_'),('noise_C','C_')]:
            row=t[t.condition==condition].iloc[0]
            for k in ('MAE','Corr','Acc2','F1','Acc5','Acc3' if x.dataset=='sims' else 'Acc7'):
                oldkey={'Acc2':'Acc2_Has0','F1':'F1_Has0'}.get(k,k) if x.dataset!='sims' else ('Weighted_F1' if k=='F1' else k)
                assert abs(row[k+'_mean']-getattr(x,prefix+oldkey+'_mean'))<2e-7,(condition,k,row[k+'_mean'])
    p6=pd.read_csv(P/'overall_performance.csv')
    for x in p6[p6.method=='G02'].itertuples():
        row=c[(c.dataset==x.dataset)&(c.cohort=='G02_all5')&(c.condition=='all10')].iloc[0]
        assert abs(x.MAE_mean-row.MAE_mean)<1e-7 and abs(x.Corr_mean-row.Corr_mean)<1e-7
    write_df('phase6_context',p6)
    print('official validation/test and Phase 6 anchors verified',len(manifest),flush=True)

def historical(branch,fusion,cs):
    # Compare all prior P3 records to independent forward replay, including inverse-variance fusion.
    base=pd.read_csv(P/'p3_branches_by_seed.csv')
    keys=KEY+['condition','branch']
    verify=base.merge(branch,on=keys,suffixes=('_6','_7'),validate='1:1')
    assert len(verify)==len(base)==504
    out=[]
    for k in ('MAE','Corr','Acc2','F1','Acc5','Acc7_or_3','pred_std','n_unique'):
        new=verify['Corr_protocol'] if k=='Corr' else verify[k+'_7']
        diff=(verify[k+'_6']-new).abs()
        assert diff.notna().all()
        out.append(dict(table='branches',field=k,n=len(diff),max_abs_diff=diff.max(),changed_gt_1e_6=(diff>1e-6).sum()))
    p6=pd.read_csv(P/'p3_contribution_by_seed.csv')
    p6['condition']=p6['case'].str.replace('high_r','',regex=False)
    p6['subset']=np.where(p6.regime.str.endswith('_zero_subset'),'zero_subset','all')
    check=p6.merge(fusion,on=KEY+['condition','subset'],validate='1:1',suffixes=('_6','_7'))
    assert len(check)==len(p6)==240
    for strategy in ['A_obs_only','B_uniform_all','C_comp_weighted','D_unc_weighted']:
        for k in ('MAE','Corr','Acc2','F1','Acc5','Acc7_or_3'):
            diff=(check[strategy+'_'+k]-check[strategy[0]+'_'+k]).abs()
            assert diff.notna().all()
            out.append(dict(table='fusion',field=strategy+'_'+k,n=len(diff),max_abs_diff=diff.max(),changed_gt_1e_6=(diff>1e-6).sum()))
    write_df('p3_replay_check',out)
    assert max(x['max_abs_diff'] for x in out if x['field'].endswith(('MAE','Corr')))<.00011
    raw=base[base.model=='G02'].pivot(index=KEY+['condition'],columns='branch',values='pred_std').reset_index()
    raw['historical_inverse']=(9*raw.Joint**2-raw.L**2-raw.A**2-raw.V**2)/(2*(raw.L*raw.A+raw.L*raw.V+raw.A*raw.V))
    z=raw.merge(cs,on=KEY+['condition'],validate='1:1')
    assert len(z)==90
    write_df('historical_correlation_by_seed',z[KEY+['condition','r_mean','r_weighted_direct','r_weighted_from_variance','historical_inverse','weight_denominator']])
    out=[]
    for ds,g in z.groupby('dataset'):
        out.append(dict(dataset=ds,cells=len(g),plain_direct=g.r_mean.mean(),weighted_direct=g.r_weighted_direct.mean(),
            weighted_inferred=g.r_weighted_from_variance.mean(),phase6_inferred=g.historical_inverse.mean(),
            quoted_approx={'mosi':.9895,'mosei':.9729,'sims':.9916}[ds],
            cross_cell_weighted=np.average(g.r_weighted_direct,weights=g.weight_denominator),
            max_identity_error=g.identity_abs_diff.max()))
    write_df('historical_correlation',out)

def diagnostics():
    cs=load('branch_consistency_by_seed')
    branch=load('branch_performance_by_seed')
    fusion=load('fusion_sensitivity_by_seed')
    historical(branch,fusion,cs)
    assert len(cs)==528 and len(branch)==2112
    b=bands(branch,['branch'])
    sb=summary(b,['branch'])
    write_df('branch_performance',sb)
    bdrop=branch[branch.condition==('drop_'+branch.branch)]
    write_df('missing_branch_predictability_by_seed',bdrop)
    write_df('missing_branch_predictability',summary(bdrop,['branch']))
    write_df('invalid_correlations',branch[branch.status!='ok'])
    common=PAIRS[:3]
    paired('paired_branches',b,MET+['pred_std'],['branch'],common)
    # Equal weighting of the three targets; restrict inference on undefined correlations.
    target=bands(bdrop.drop(columns='branch'),groups={'drop_targets':B[:3]})
    write_df('target_average',summary(target[target.condition=='drop_targets']))
    paired('paired_targets',target,MET+['pred_std'],contrasts=common)
    c=bands(cs)
    write_df('branch_consistency',summary(c))
    paired('paired_consistency',c,['r_LA','r_LV','r_AV','r_mean','pair_MAD','sample_std_mean',
        'binary_agree_pct','all_wrong_pct','joint_MAE','joint_Corr','joint_Acc5','joint_Acc7_or_3'],contrasts=common)
    z=bands(fusion[fusion.subset=='all'],['subset'])
    write_df('fusion_sensitivity',summary(z,['subset']))
    write_df('fusion_zero_subset',summary(fusion[fusion.subset=='zero_subset'],['subset'],optional=True))
    paired('paired_fusion',z,['A_MAE','B_MAE','C_MAE','ABC_MAE_range','ABC_prediction_range',
        'B_vs_A_mae_diff','B_vs_C_mae_diff','pred_MAD_B_A','pred_MAD_B_C'],contrasts=common[1:])
    v=pd.read_csv(P/'p3_interventions_by_seed.csv')
    sh=v[v.intervention.isin(['Normal','Other-Shuffle'])].copy()
    sh['condition']='drop_'+sh.dropped_target
    sh=sh.drop(columns=['dropped_target'])
    write_df('phase6_other_shuffle',summary(bands(sh,['intervention'],groups={'drop3':B[:3]}),['intervention']))
    # Within-seed change in agreement and error. Preserve the direction in every seed.
    d=load('paired_consistency_by_seed')
    counts=[]
    for idx,g in d[d.condition.isin(['all10','high','whole6'])].groupby(['dataset','contrast','condition']):
        valid=g[g.r_mean.notna()]
        counts.append(dict(zip(['dataset','contrast','condition'],idx),paired=len(g),valid=len(valid),
            increased_r=(valid.r_mean>0).sum(),decreased_MAE=(valid.joint_MAE<0).sum(),
            both=( (valid.r_mean>0)&(valid.joint_MAE<0) ).sum(),
            increased_r_worse_MAE=((valid.r_mean>0)&(valid.joint_MAE>0)).sum()))
    write_df('consistency_accuracy',counts)
    print('P3 branch and fusion replays verified, all summaries complete')

if __name__=='__main__':
    official()
    diagnostics()

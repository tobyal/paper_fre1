"""Offline Phase 7 diagnostics, always from per-sample outputs in NPZ files."""
import hashlib, itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from check_phase7_inputs import R, P, Q, digest
from finalize_phase6 import read, RATES, WHOLE, metrics, check_mean
sys.path[:0]=[str(R),str(R/'exp_code')]
from scripts.eval_harness import compute_metrics
from audit_phase6_p3 import combine_strategies, win_loss_stats, ASYM_4

PAIRS=[(0,1),(0,2),(1,2)]
NAMES=['L','A','V','Joint']
ASYM=[k for k,_ in ASYM_4]
F=Q/'freeze.json'

def write_df(name,df):
    df=pd.DataFrame(df)
    assert not df.empty
    dst=Q/f'{name}.csv'
    df.to_csv(dst.with_suffix('.tmp'),index=False,float_format='%.12g')
    dst.with_suffix('.tmp').replace(dst)

def canonical(ds,d):
    z=metrics(ds,d)
    if ds=='sims':
        z['F1']=z.pop('Weighted_F1')
    else:
        for k in ['Acc2','F1']:
            z[k]=z.pop(k+'_Has0')
    z['Acc7_or_3']=z['Acc3' if ds=='sims' else 'Acc7']
    return z

def perf(ds,z,y):
    return canonical(ds,compute_metrics(ds,z,y))

def status(std,protocol):
    if std<=protocol['constant_sd']:
        return 'constant'
    return 'near_constant' if std<protocol['near_constant_raw_sd'] else 'ok'

def consistency(tag,mu,pred,y,protocol):
    mu=mu.astype('float64')
    y=y.astype('float64')
    std=mu.std(axis=0)
    flags=[status(v,protocol) for v in std]
    row=dict(**tag,n_samples=len(y))
    for j,k in enumerate('LAV'):
        row['sd_'+k]=std[j]
        row['status_'+k]=flags[j]
        row['n_unique_'+k]=np.unique(mu[:,j]).size
    row['sd_Joint']=pred.astype('float64').std()
    row['any_invalid']=int(any(s!='ok' for s in flags))
    rs,ws,mads,errs=[],[],[],[]
    for i,j in PAIRS:
        k='LAV'[i]+'LAV'[j]
        w=std[i]*std[j]
        r=np.corrcoef(mu[:,i],mu[:,j])[0,1] if flags[i]==flags[j]=='ok' else np.nan
        mad=np.abs(mu[:,i]-mu[:,j]).mean()
        row['r_'+k]=r
        row['MAD_'+k]=mad
        row['valid_'+k]=int(np.isfinite(r))
        rs.append(r)
        ws.append(w)
        mads.append(mad)
        errs.append(np.corrcoef(mu[:,i]-y,mu[:,j]-y)[0,1])
    row.update(r_mean=np.mean(rs),pair_MAD=np.mean(mads),residual_r_mean=np.mean(errs) if not row['any_invalid'] else np.nan)
    # Weight by the product of the two population SDs, per seed x condition.
    direct=inverse=np.nan
    if not row['any_invalid']:
        direct=np.average(rs,weights=ws)
        inverse=(9*row['sd_Joint']**2-std@std)/(2*sum(ws))
        assert abs(direct-inverse)<2e-6,(tag,direct,inverse)
    row.update(r_weighted_direct=direct,r_weighted_from_variance=inverse,weight_denominator=sum(ws),
               identity_abs_diff=abs(direct-inverse))
    sd=mu.std(axis=1)
    row.update(sample_std_mean=sd.mean(),sample_std_sd=sd.std(),sample_std_median=np.median(sd),sample_std_p90=np.quantile(sd,.9))
    classify=(lambda x:x>0) if tag['dataset']=='sims' else (lambda x:x>=0)
    classes=classify(mu)
    same=(classes==classes[:,0:1]).all(axis=1)
    wrong=(classes!=classify(y)[:,None]).all(axis=1)
    assert (wrong<=same).all()
    row.update(binary_agree_pct=100*same.mean(),all_wrong_pct=100*wrong.mean(),
               wrong_among_agree_pct=100*wrong.sum()/same.sum() if same.any() else np.nan,
               all_wrong_n=int(wrong.sum()))
    return row

def fusion(tag,mu,var,comp,y):
    ds=tag['dataset']
    preds=combine_strategies(mu,var if var is not None else np.ones_like(mu),comp)
    if tag['model']!='G02':
        del preds['D_unc_weighted']
    z=(comp.min(1)<=1e-6)&(comp.max(1)>1e-6)
    subsets=[('all',np.ones(len(y),dtype=bool))]
    if tag['condition'] in RATES[7:] and z.sum()>=10:
        subsets.append(('zero_subset',z))
    result=[]
    for subset,mask in subsets:
        row=dict(**tag,subset=subset,n_samples=int(mask.sum()),zero_and_observed=int(z[mask].sum()))
        b=preds['B_uniform_all'][mask]
        row['max_abs_A_minus_C']=np.abs(preds['A_obs_only'][mask]-preds['C_comp_weighted'][mask]).max()
        mae=[]
        for name,raw in preds.items():
            k=name[0]
            a=raw[mask]
            row.update({k+'_'+metric:value for metric,value in perf(ds,a,y[mask]).items()})
            if k!='B':
                stats=win_loss_stats(b,a,y[mask],ds)
                for stat,val in zip(['imp_pct','deg_pct','tie_pct','mae_diff'],stats):
                    row[f'B_vs_{k}_{stat}']=val
                row['pred_MAD_B_'+k]=np.abs(b-a).mean()
            if k in 'ABC':
                error=np.abs((np.clip(a,-1.,1.) if ds=='sims' else a).astype('float64')-y[mask])
                mae.append(error.mean())
        row.update(ABC_MAE_range=np.ptp(mae),ABC_prediction_range=np.ptp(np.stack([p[mask] for p in list(preds.values())[:3]]),axis=0).mean())
        result.append(row)
    return result

def main():
    f=read(F)
    frozen=digest(F)
    seen={}
    checks,branches,rows,fusions=[],[],[],[]
    for r in f['runs']:
        ds,m,s=r['dataset'],r['model'],r['seed']
        if m=='G02_fixedvar':
            continue
        key=f'{m}_{ds}_s{s}'
        path=Q/f'predictions/{key}.npz'
        with np.load(path,allow_pickle=False) as ar:
            data={k:ar[k] for k in ar}
        assert str(data['freeze_sha256'])==frozen and str(data['checkpoint_sha256'])==r['checkpoint_sha256']
        assert (str(data['dataset']),str(data['model']),int(data['seed']))==(ds,m,s)
        test=read(R/r['test'])
        if m=='G07':
            assert test['freeze_sha256']==frozen and test['started']>=f['frozen_at']
        else:
            assert digest(R/r['test'])==r['test_sha256']
        official=test['test']
        ref={**official['proto_A_per_r'],**official['proto_B_per_case'],'noise_C':official['proto_C_noisy']}
        cond=data['condition'].tolist()
        assert len(set(cond))==len(cond) and set(cond)==set(RATES+list(WHOLE)+
            (ASYM if m!='G06' else [])+(['noise_C'] if m=='G07' else []))
        y=data['y']
        assert len(y)=={'mosi':686,'mosei':4659,'sims':457}[ds] and len(set(data['id_sha256']))==len(y)
        assert np.array_equal(np.arange(len(y)),data['row'])
        h=hashlib.sha256(data['id_sha256'].tobytes()+y.tobytes()).hexdigest()
        assert h==seen.setdefault(ds,h)
        assert np.max(np.abs(data['uni_mu'].mean(2)-data['sentiment_preds'])) <= 5e-7
        assert np.allclose(data['uni_mu'].astype('float64').std(2),data['sample_std'],rtol=0,atol=1e-14)
        for i,c in enumerate(cond):
            tag=dict(dataset=ds,model=m,seed=s,condition=c)
            mu,comp,b=data['uni_mu'][i],data['comp'][i],data['sentiment_preds'][i]
            var=data['uni_var'][i] if 'uni_var' in data else None
            assert (var is None)==(m in ['G07','G03'])
            if c in ref:
                got=compute_metrics(ds,b,y)
                d={k:abs(v-ref[c][k]) for k,v in got.items()}
                checks.append(dict(**tag,MAE_diff=d['MAE'],Corr_diff=d['Corr'],max_metric_diff=max(d.values())))
                if m=='G07':
                    assert max(d.values())==0
                assert d['MAE']<=.00011 and d['Corr']<=.00011,(tag,d)
            if m!='G06' and c!='noise_C':
                fusions.extend(fusion(tag,mu,var,comp,y))
            if c not in RATES+list(WHOLE):
                continue
            row=consistency(tag,mu,b,y,f['protocol'])
            for k,z in zip(NAMES,[*mu.T,b]):
                p=perf(ds,z,y)
                sd=z.astype('float64').std()
                flag=status(sd,f['protocol'])
                p['Corr_protocol']=p['Corr']
                if flag!='ok':
                    p['Corr']=np.nan
                branches.append(dict(**tag,branch=k,**p,pred_std=sd,n_unique=len(np.unique(z)),status=flag,
                    MAE_raw=np.abs(z.astype('float64')-y).mean()))
                if k=='Joint':
                    row.update({'joint_'+metric:v for metric,v in p.items()})
            rows.append(row)
        print(key,len(cond),flush=True)
    assert len(rows)==33*16 and len(branches)==4*len(rows) and len(checks)==33*16+6
    write_df('branch_consistency_by_seed',rows)
    write_df('branch_performance_by_seed',branches)
    write_df('fusion_sensitivity_by_seed',fusions)
    write_df('prediction_replay',checks)
    print('diagnostics complete',len(branches),len(fusions),len(rows))

if __name__=='__main__':
    main()

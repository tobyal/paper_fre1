"""Independent checks on the saved Phase 7 predictions and analysis. No training or GPU."""
import csv, hashlib, json, itertools, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from check_phase7_inputs import R, P, Q, digest
from finalize_phase6 import read, RATES, WHOLE, write

def table(file):
    with (Q/f'{file}.csv').open() as f:
        return list(csv.DictReader(f))

def main():
    f=read(Q/'freeze.json')
    for path,d in f['files'].items():
        if path=='scripts/eval_phase7_locked.py' and digest(R/path)!=d:
            fix=read(Q/'export_fix.json')
            assert digest(Q/'initial/eval_phase7_locked.py')==d==fix['original']
            assert digest(Q/'freeze.json')==fix['freeze_sha256'] and digest(R/path)==fix['revised']
        else:
            assert digest(R/path)==d
    assert digest(Q/'preflight.json')==f['preflight_sha256']
    assert len(table('ledger'))==len(list((Q/'val_runs').glob('*.json')))==len(list((Q/'test_runs').glob('*.json')))==6
    assert len(list((Q/'predictions').glob('*.npz')))==33
    assert Counter(r['model'] for r in f['runs'])==dict(G02=15,G03=6,G06=6,G07=6,G02_fixedvar=6)
    actual={(r['dataset'],r['model'],int(r['seed']),r['condition']):r for r in table('branch_consistency_by_seed')}
    assert len(actual)==528
    raw=0
    main_rows=0
    comp_ids={}
    gaps=[]
    checks=[]
    undefined=Counter()
    for rec in table('run_manifest'):
        ds,m,s=rec['dataset'],rec['model'],int(rec['seed'])
        for k in ['val','test']:
            assert digest(R/rec[k])==rec[k+'_sha256']
        if m=='G02_fixedvar':
            assert not rec['predictions']
            continue
        path=R/rec['predictions']
        assert digest(path)==rec['predictions_sha256']
        with np.load(path,allow_pickle=False) as ar:
            a={k:ar[k] for k in ar}
        raw+=a['sample_std'].size
        gaps.append(float(np.max(np.abs(a['uni_mu'].mean(2)-a['sentiment_preds']))))
        for i,c in enumerate(a['condition']):
            if c not in RATES+list(WHOLE):
                continue
            x=a['uni_mu'][i].astype('float64')
            assert np.isfinite(x).all()
            y=a['y'].astype('float64')
            main_rows+=len(y)
            row=actual[ds,m,s,c]
            key=(ds,s,c)
            comp_hash=hashlib.sha256(a['comp'][i].tobytes()+a['id_sha256'].tobytes()+y.tobytes()).hexdigest()
            assert comp_hash==comp_ids.setdefault(key,comp_hash),key
            pred=x.mean(1)
            assert np.max(np.abs(pred-a['sentiment_preds'][i]))<5e-7
            direct=(np.abs(x[:,0]-x[:,1])+np.abs(x[:,0]-x[:,2])+np.abs(x[:,1]-x[:,2]))/3
            assert abs(direct.mean()-float(row['pair_MAD']))<1.e-9
            sd=np.sqrt(((x-pred[:,None])**2).sum(1)/3)
            assert abs(sd.mean()-float(row['sample_std_mean']))<1.e-9
            assert np.max(np.abs(sd-a['sample_std'][i]))<1e-12
            z=x-x.mean(0)
            ss=np.sqrt((z*z).sum(0))
            rs=[]
            for j,k in [(0,1),(0,2),(1,2)]:
                field='r_'+'LAV'[j]+'LAV'[k]
                if min(ss[j],ss[k])/np.sqrt(len(y))<.001:
                    assert not row[field]
                    undefined[m]+=1
                else:
                    coef=z[:,j]@z[:,k]/(ss[j]*ss[k])
                    assert abs(float(row[field])-coef)<1.e-9
                    rs.append(coef)
            if len(rs)==3:
                assert abs(np.mean(rs)-float(row['r_mean']))<1.e-9
            else:
                assert not row['r_mean']
            out=a['sentiment_preds'][i].astype('float64')
            if ds=='sims':
                out=out.clip(-1,1)
            mae=np.abs(out-y).mean()
            checks.append(abs(mae-float(row['joint_MAE'])))
            assert checks[-1]<.000051
            classes=(x>0) if ds=='sims' else (x>=0)
            truth=(y>0) if ds=='sims' else (y>=0)
            assert ((classes!=truth[:,None]).sum(1)==3).sum()==int(row['all_wrong_n'])
    for d in ['mosi','sims']:
        for m in ['G02','G03','G06','G07']:
            assert sum(1 for k in actual if k[0]==d and k[1]==m)==(80 if m=='G02' else 48)
    b={(r['dataset'],r['model'],r['seed'],r['condition']):r for r in table('core_ablation_by_seed')}
    for row in table('paired_changes'):
        m0,m1=row['contrast'].split('-')
        for k in ['MAE','Corr','Acc2','F1','Acc5','Acc7_or_3']:
            diff=[float(b[row['dataset'],m0,str(s),row['condition']][k])-float(b[row['dataset'],m1,str(s),row['condition']][k]) for s in range(1111,1114)]
            assert abs(np.mean(diff)-float(row[k+'_delta']))<1e-8
            assert abs(np.std(diff)-float(row[k+'_delta_std']))<1e-8
    assert len(table('missing_branch_predictability_by_seed'))==99
    assert len(table('branch_performance_by_seed'))==2112
    assert len(table('prediction_replay'))==534
    assert len([r for r in table('fusion_sensitivity_by_seed') if r['subset']=='all'])==540
    report=dict(passed=True,max_cpu_gpu_mean_difference=max(gaps),raw_sample_condition_rows=raw,protocol_A_B_rows=main_rows,core_cells=len(actual),
        branch_performance_rows=2112,paired_sample_alignment_groups=len(comp_ids),invalid_pearson_pairs=dict(undefined),
        max_mae_rounding_delta=max(checks),max_replay_delta=max(float(r['max_metric_diff']) for r in table('prediction_replay')),
        p3_max_delta=max(float(r['max_abs_diff']) for r in table('p3_replay_check')),
        raw_predictions=33,official_new=6,official_reused=33,
        paired_rows_checked=len(table('paired_changes')))
    print(json.dumps(report,indent=2))
    (Q/'verification.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main()

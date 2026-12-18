"""Freeze validation selections, then capture raw outputs via a read-only forward hook."""
import argparse, csv, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from preflight_phase7 import R,Q,CFG,hashes
from check_phase7_inputs import digest
from finalize_phase6 import read, RATES, S3, check_mean
from eval_phase6_locked import compute_bands, make_predict_fn, CAREMSA_Minimal, RawSplitCache, evaluate_all_protocols
from scripts.eval_harness import WHOLE_MODALITY_CASES, LockedEvalDataset
from phase6_p3_detail import audit_cache
from audit_phase6_p3 import ASYM_4

F = Q/'freeze.json'
SCRIPT = Path(__file__).resolve()
DECISIONS = dict(near_constant_raw_sd=0.001,constant_sd=1e-12,seed_std_ddof=0,mask_seed='training_seed',
    key_comparisons=['G02-G06','G03-G07','G02-G03','G02_fixedvar-G03','G02-G02_fixedvar'],
    main_metric='Protocol A MAE',fusion_spread='per condition max minus min MAE across ABC, then average conditions',
    shared_error='all three make the same wrong binary decision, Has0 on English, positive >0 on SIMS',
    pearson='per seed and condition on raw predicted values, strict three defined pairs for mean')

def freeze():
    pre,prior = read(Q/'preflight.json'),read(Q/'inputs.json')
    assert pre['passed'] and pre['inputs']==hashes()
    assert not F.exists() and not list((Q/'test_runs').glob('*.json'))
    assert len(list((Q/'val_runs').glob('*.json')))==len(list((Q/'checkpoints').glob('*.pt')))==6
    ledger=list(csv.DictReader((Q/'ledger.csv').open()))
    assert len(ledger)==6 and len(set(row['experiment_id'] for row in ledger))==6
    runs=prior['prior'].copy()
    for ds in ('mosi','sims'):
        for s in S3:
            key=f'G07_{ds}_s{s}'
            vp=Q/f'val_runs/{key}.json'
            v=read(vp)
            assert v['status']=='completed' and v['experiment_id']==key and 'test' not in v
            assert v['training_seed']==s and v['dataset']==ds and v['evaluation_mask_seeds']==[2026,2027]
            assert set(v['per_rate_metrics'])==set(RATES) and v['checkpoint_reload_mae_diff']<=1e-4
            assert 1<=v['best_val_epoch']<=45 and v['checkpoint_type'] in ('raw','ema')
            assert v['dataset_version']['sha1']==prior['dataset_sha1'][ds]
            assert (Q/f'logs/{key}.log').stat().st_mtime>=pre['finished']
            assert 'ep=45/45' in (Q/f'logs/{key}.log').read_text()
            for d in v['loss_diagnostics'].values():
                assert all(d[k]=='inactive' for k in ('branch_sl1_loss','branch_beta_nll_loss','complete_branch_aux_loss','ranking_loss'))
                assert abs(d['total_loss']-d['task_loss']-.5*d['complete_task_loss']-.3*d['reconstruction_loss'])<2e-5
            par=read(R/next(r['val'] for r in runs if (r['dataset'],r['model'],r['seed'])==(ds,'G03',s)))
            c=v['full_config']
            assert all(c[k]==val for k,val in read(CFG).items())
            assert {k for k in c.keys()|par['full_config'].keys() if c.get(k)!=par['full_config'].get(k)}=={
                'config_name','phase','parent_config','description','use_branch_supervision','w_uni'}
            path=Path(v['checkpoint_path'])
            assert path==Q/f'checkpoints/{key}.pt'
            ck=torch.load(path,map_location='cpu')
            assert all(ck[k]==v[k] for k in ('experiment_id','full_config','training_seed','dataset','best_val_epoch','checkpoint_type'))
            del ck
            runs.append(dict(dataset=ds,model='G07',seed=s,checkpoint=str(path.relative_to(R)),
                checkpoint_sha256=digest(path),val=str(vp.relative_to(R)),val_sha256=digest(vp),
                test=str((Q/f'test_runs/{key}_test.json').relative_to(R))))
            print(key,v['best_val_epoch'],v['checkpoint_type'],v['architecture_selection_metrics']['MAE'])
    assert len(runs)==39
    data=dict(frozen_at=time.time(),preflight_sha256=digest(Q/'preflight.json'),protocol=DECISIONS,
        files={**hashes(),**{str(f.relative_to(R)):digest(f) for f in [SCRIPT,R/'scripts/eval_phase6_locked.py',
            R/'scripts/audit_phase6_p3.py',R/'scripts/phase6_p3_detail.py',R/'scripts/run_phase7_train.py']}},
        runs=runs)
    with F.open('x') as f:
        json.dump(data,f,indent=2)
    print('FROZEN',digest(F))

@torch.no_grad()
def predict(r,cache):
    ds,m,s=r['dataset'],r['model'],r['seed']
    key=f'{m}_{ds}_s{s}'
    dest=Q/f'predictions/{key}.npz'
    testfile=R/r['test']
    if dest.exists():
        assert testfile.is_file()
        print('reuse',key)
        return
    if m=='G07':
        assert not testfile.exists()
    else:
        assert digest(testfile)==r['test_sha256']
    t0=time.time()
    path=R/r['checkpoint']
    assert digest(path)==r['checkpoint_sha256'] and digest(R/r['val'])==r['val_sha256']
    ck=torch.load(path,map_location='cpu')
    val=read(R/r['val'])
    cfg=ck['full_config']
    assert (ck['dataset'],cfg['config_name'],ck['training_seed'])==(ds,m,s)
    assert all(ck[k]==val[k] for k in ('full_config','best_val_epoch','checkpoint_type'))
    assert cfg['bf16'] and cfg['batch_size']==64
    model=CAREMSA_Minimal(cfg).cuda()
    model.load_state_dict(ck['model_state_dict'],strict=True)
    model.eval()
    del ck
    data={k:[] for k in ('uni_mu','comp','sentiment_preds')}
    if cfg['use_variance_head']:
        data['uni_var']=[]
    def capture(_,args,out):
        for name in data:
            data[name].append(out[name].detach().float().cpu().numpy())
    hook=model.register_forward_hook(capture)
    predict_fn=make_predict_fn(model,torch.device('cuda'),use_bf16=True)
    labels=[]
    def recorder(batch):
        labels.append(batch['labels']['M'].numpy().reshape(-1))
        return predict_fn(batch)
    split=cache.splits['test']
    rates=[(x,(float(x),)*3) for x in RATES]+WHOLE_MODALITY_CASES
    if m=='G07':
        # One official evaluation only. The hook records the very same forward passes.
        result=evaluate_all_protocols(recorder,cache,ds,mask_seed=s,batch_size=64)
        rec=dict(config_name=m,model_class='CAREMSA_Minimal',dataset=ds,training_seed=s,test_mask_seed=s,
            best_val_epoch=val['best_val_epoch'],checkpoint_type=val['checkpoint_type'],checkpoint_path=str(path),
            full_config=cfg,parameter_counts=model.count_parameters_phase5(),test=result,
            proto_A_bands=compute_bands(result['proto_A_per_r']),status='completed',freeze_sha256=digest(F),
            eval_seconds=round(time.time()-t0,2),started=t0)
        done=[k for k,_ in rates]+['noise_C']
        extra=ASYM_4
    else:
        # Original scores remain authoritative. Only replay deterministic diagnostic masks.
        done=[]
        extra=rates+([] if m=='G06' else ASYM_4)
    for name,rr in extra:
        dl=DataLoader(LockedEvalDataset(split,rr,mask_seed=s),batch_size=64,shuffle=False,num_workers=0)
        for batch in dl:
            recorder(batch)
        done.append(name)
    hook.remove()
    n=len(split['labels'])
    y=np.concatenate(labels).reshape(len(done),n)
    assert np.all(y==split['labels'].reshape(1,n))
    arrays={k:np.concatenate(v).reshape(len(done),n,-1) for k,v in data.items()}
    arrays['sentiment_preds']=arrays['sentiment_preds'][:,:,0]
    assert all(np.isfinite(arr).all() for arr in arrays.values())
    gap=float(np.max(np.abs(arrays['sentiment_preds']-arrays['uni_mu'].mean(2))))
    print('FP32 mean rounding check',key,gap,flush=True)
    assert gap<=5e-7,(key,gap)
    for name,rr in WHOLE_MODALITY_CASES:
        for j,rate in enumerate(rr):
            if rate==1:
                assert np.all(arrays['comp'][done.index(name),:,j]==0)
    arrays.update(sample_std=arrays['uni_mu'].astype(np.float64).std(axis=2),condition=np.array(done),
        y=y[0],row=np.arange(n),id_sha256=np.array([hashlib.sha256(str(v).encode()).hexdigest() for v in split['ids']]),
        seed=s,model=m,dataset=ds,freeze_sha256=digest(F),checkpoint_sha256=r['checkpoint_sha256'])
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**arrays)
    if m=='G07':
        with testfile.open('x') as f:
            json.dump(rec,f,indent=2)
    tmp.rename(dest)
    print('saved',key,n,len(done),round(time.time()-t0,2),flush=True)

def evaluate(ds,seeds):
    f=read(F)
    assert f['protocol']==DECISIONS
    for file,sha in f['files'].items():
        if R/file==SCRIPT and digest(SCRIPT)!=sha:
            fix=read(Q/'export_fix.json')
            assert digest(Q/'initial/eval_phase7_locked.py')==sha==fix['original']
            assert fix['freeze_sha256']==digest(F) and digest(SCRIPT)==fix['revised']
        else:
            assert digest(R/file)==sha
    group=[r for r in f['runs'] if r['dataset']==ds and r['model']!='G02_fixedvar' and r['seed'] in seeds]
    assert group
    cache=RawSplitCache(ds)
    audit=audit_cache(cache)
    assert audit==read(Q.parent/f'phase6/p3_seed/{ds}_split.json')
    cache.splits={'test':cache.splits['test']}
    for r in sorted(group,key=lambda r:r['model'],reverse=True):
        predict(r,cache)
    print('DONE',ds,len(group))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze',action='store_true')
    group.add_argument('--confirm_frozen',action='store_true')
    ap.add_argument('--dataset',choices=['mosi','sims','mosei'])
    ap.add_argument('--seeds',type=int,nargs='+',default=list(range(1111,1116)))
    args=ap.parse_args()
    if args.freeze:
        freeze()
    else:
        evaluate(args.dataset,args.seeds)

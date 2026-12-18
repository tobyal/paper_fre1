"""Audit code, experimental provenance and published references for the final report."""
import ast, csv, hashlib, json, sys
from pathlib import Path
from finalize_phase6 import ROOT, PH, CV, DS, read, write, S3, S5, MODELS, valcheck

def digest(p,algo='sha256'):
    h=hashlib.new(algo)
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''): h.update(block)
    return h.hexdigest()

def inventory():
    files=set(ROOT.glob('*.md'))|set(CV.glob('*.md'))
    for folder in ['phase0_audit','phase4','phase5']:
        files.update((CV/folder).rglob('*.md'))
    for folder in ['exp_code','scripts','configs','baseline/RECAP-MSA','baseline/LNLN','baseline/ALMT']:
        files.update(p for p in (ROOT/folder).rglob('*') if p.suffix in ('.py','.json','.yaml','.sh') and p.is_file())
    files.update(p for p in (CV/'phase5').rglob('*') if p.suffix in ('.csv','.json','.log') and p.is_file())
    rows=[]
    for f in sorted(files):
        txt=f.read_text(errors='replace')
        n=None
        if f.suffix=='.py':
            tree=ast.parse(txt,filename=str(f))
            n=sum(isinstance(node,ast.FunctionDef) for node in ast.walk(tree))
        if f.suffix=='.json': n=len(json.loads(txt))
        if f.suffix=='.csv': n=len(list(csv.DictReader(txt.splitlines())))
        if f.suffix=='.md': n=len([s for s in txt.splitlines() if s.startswith('#')])
        rows.append(dict(path=str(f.relative_to(ROOT)),lines=len(txt.splitlines()),items=n,sha256=digest(f)))
    write(PH/'input_inventory.csv',rows)
    print('Files inventoried',len(rows))

def earlier():
    p5=CV/'phase5'
    summary=read(p5/'phase5_summary.json')
    assert summary['val_only_verified'] and summary['zero_test_key_violations']==0
    with (p5/'phase5_paired_comparisons.csv').open() as f: pairs=list(csv.DictReader(f))
    with (p5/'phase5_per_rate.csv').open() as f: rates=list(csv.DictReader(f))
    assert len(list((p5/'screening').glob('*.json')))==20
    checks=0
    for m in ['G01','G02','G03','G04','G05']:
        for ds in ['mosi','sims']:
            pair=next(r for r in pairs if r['dataset']==ds and r['model']==m)
            for s in S3[:2]:
                result=read(p5/'screening'/f'{m}_{ds}_s{s}.json')
                assert result['architecture_selection_metrics']['MAE']==float(pair[f'mae_s{s}'])
                assert result['status']=='completed' and 'test' not in result
                checks+=1
            for r in rates:
                if r['dataset']!=ds or r['model']!=m:continue
                a=[read(p5/'screening'/f'{m}_{ds}_s{s}.json')['per_rate_metrics'][r['rate']] for s in S3[:2]]
                for k in ['MAE','Corr']:
                    assert abs((a[0][k]+a[1][k])/2-float(r[k.lower()]))<0.00011,(ds,m,r,k)
    p=read(PH/'phase6_preflight.json')
    assert p['1_g02_reload_ok'] and p['2_g06_init_and_param_parity']['max_wdiff']==0
    assert max(v for m in p['3_g06_zero_cross_modal_leakage'].values() for v in m.values())==0
    assert p['4_g02_fixedvar_ok']['var_row_max_grad']==0 and p['5_mosei_smoke_ok']['n_valid']==1871
    print('Verified',checks,'Phase 5 validation records and all five preflight checks.')
def data_hashes():
    rows=[]
    for ds in DS:
        v=read(PH/'val_runs'/f'G02_{ds}_s1113.json')['dataset_version']
        f=Path(v['path'])
        actual=digest(f,'sha1')
        rows.append(dict(dataset=ds,path=str(f.relative_to(ROOT)),bytes=f.stat().st_size,sha1=actual,registered=v['sha1'],matches=actual==v['sha1']))
        print(rows[-1],flush=True)
    write(PH/'dataset_hashes.csv',rows)
    assert all(r['matches'] for r in rows)
def published():
    rows=[]
    for method,source,nums in [
        ('RECAP','https://ojs.aaai.org/index.php/AAAI/article/view/39349',[(1.030,.544),(.499,.417),(.659,.599)]),
        ('TF-Mamba','https://aclanthology.org/2025.findings-emnlp.602.pdf',[(1.035,.548),(.512,.386),(.673,.578)]),
        ('SemMSA','https://github.com/peacelwh/SemMSA#main-results',[(1.011,.550),(.474,.501),(.648,.601)])]:
        for ds,(mae,corr) in zip(DS,nums):
            rows.append(dict(dataset=ds,method=method,source='published_only',MAE=mae,Corr=corr,url=source))
    write(PH/'published_reference.csv',rows)

if __name__=='__main__':
    published()
    earlier()
    inventory()
    if '--verify-data' in sys.argv: data_hashes()


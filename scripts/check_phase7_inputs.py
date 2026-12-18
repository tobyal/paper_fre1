"""Read the full tracked input revision and check the Phase 5/6 source records."""
import ast, csv, hashlib, io, json, subprocess, sys
from pathlib import Path
from collections import Counter
from finalize_phase6 import write, valcheck, read
R = Path(__file__).resolve().parents[1]
P = R/'results/convergence/phase6'
Q = P.parent/'phase7'
def digest(path,algo='sha256'):
    h=hashlib.new(algo)
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    base = '73ed4ba90bbb8a8e29783c764f40c194e11b6ce1'
    inventory=[]
    items = subprocess.check_output(['git','ls-tree','-r','--name-only',base],cwd=R,text=True).splitlines()
    for file in items:
        p=R/file
        b=p.read_bytes() if file!='.gitignore' else subprocess.check_output(['git','show',base+':'+file],cwd=R)
        ext=p.suffix
        rec=dict(path=file,bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
        if ext=='.py':
            mod=ast.parse(b)
            rec['definitions']='|'.join(n.name for n in mod.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)))
        if ext=='.md':
            rec['sections']='|'.join(s.strip() for s in b.decode('utf-8-sig').splitlines() if s.startswith('## '))
        if ext=='.json':
            obj=json.loads(b)
            rec['records_or_keys']=len(obj) if isinstance(obj,(dict,list)) else 1
        if ext=='.csv':
            rec['records_or_keys']=len(list(csv.DictReader(io.StringIO(b.decode('utf-8-sig')))))
        inventory.append(rec)
    write(Q/'input_inventory.csv',inventory)
    subprocess.run(['sha256sum','--quiet','-c',str(P/'SHA256SUMS')],cwd=R,check=True)
    ds_hashes={}
    for r in csv.DictReader((P/'dataset_hashes.csv').open()):
        actual=digest(R/r['path'],'sha1')
        assert actual==r['sha1']==r['registered']
        ds_hashes[r['dataset']]=actual
    cfgs={}
    for p in (R/'configs/convergence').glob('phase[56]/*.json'):
        c=read(p)
        cfgs[p.stem]={k:v for k,v in c.items() if k.startswith(('use_','w_')) or k in ('epochs','parent_config','description','train_mode','whole_drop_prob')}
    for p in (P.parent/'phase5/screening').glob('*.json'):
        r=read(p)
        assert r['status']=='completed' and 'test' not in r and r['checkpoint_reload_mae_diff']<=1e-4
    bases=[]
    for p in sorted((P/'test_runs').glob('*_test.json')):
        data=read(p)
        ds,m,s=data['dataset'],data['config_name'],data['training_seed']
        v,path=valcheck(ds,m,s,data)
        assert data['test_mask_seed']==s and data['status']=='completed'
        if m not in ('G02','G03','G06','G02_fixedvar'):
            continue
        ck=Path(v['checkpoint_path'])
        assert ck.is_file()
        bases.append(dict(dataset=ds,model=m,seed=s,checkpoint=str(ck.relative_to(R)),
            checkpoint_sha256=digest(ck),val=str(path.relative_to(R)),val_sha256=digest(path),
            test=str(p.relative_to(R)),test_sha256=digest(p)))
    assert Counter(b['model'] for b in bases)=={'G02':15,'G03':6,'G06':6,'G02_fixedvar':6}
    result=dict(base=base,n_files=len(inventory),phase6_sha256_verified=len((P/'SHA256SUMS').read_text().splitlines()),
        dataset_sha1=ds_hashes,configs=cfgs,prior=bases)
    (Q/'inputs.json').write_text(json.dumps(result,indent=2)+'\n')
    print('OK',len(inventory),len(bases),ds_hashes)

if __name__=='__main__':
    main()

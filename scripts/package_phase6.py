#!/usr/bin/env python3
"""Create a small local review bundle with the complete provenance of all metrics."""
import csv
import hashlib
import shutil
from zipfile import ZipFile, ZIP_DEFLATED
from finalize_phase6 import PH, ROOT, CV, read

def make():
    rel=lambda p:str(p.relative_to(ROOT))
    with (PH/'run_manifest.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==175 and len(set(r['path'] for r in rows))==len(rows)
    paths=set()
    for r in rows:
        f=ROOT/r['path']
        assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256']
        paths.add(f)
        if r['validation']:paths.add(ROOT/r['validation'])
        if r['checkpoint_path']:assert (ROOT/r['checkpoint_path']).is_file()
    for folder in (ROOT/'scripts',ROOT/'exp_code',ROOT/'configs/convergence/phase5',ROOT/'configs/convergence/phase6',
                   ROOT/'baseline/ALMT/configs',ROOT/'baseline/LNLN/configs',ROOT/'baseline/RECAP-MSA/configs'):
        for p in folder.glob('*'):
            if p.suffix not in ('.sh','.py','.json','.yaml'):continue
            if p.parent.name=='scripts' and 'phase6' not in p.name and p.name not in ('eval_harness.py','run_baselines.py','run_phase5.py','eval_final_locked.py'):continue
            cp=PH/'reproduction'/p.relative_to(ROOT)
            cp.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,cp)
            paths.add(p)
    for p in (CV/'phase5').rglob('*'):
        if p.is_file() and p.suffix in ('.json','.md','.csv'):paths.add(p)
    paths.update([CV/'FINAL_EVALUATION_REPORT.md',CV/'phase0_audit/protocol_audit.md'])
    for p in PH.rglob('*'):
        if not p.is_file() or p.suffix not in ('.md','.json','.csv','.sha256','.py','.sh','.yaml','.log'):continue
        if 'preview' in p.parts or 'checkpoints' in p.parts or p.name in ('SHA256SUMS','publish.log'):continue
        paths.add(p)
    sums=PH/'SHA256SUMS'
    sums.write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel(p)}\n' for p in sorted(paths)))
    paths.add(sums)
    tmp=PH/'logs/phase6_review.tmp'
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(paths):z.write(p,rel(p))
    with ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(PH/'phase6_review.zip')
    print('Bundle:',len(paths),'files')
if __name__=='__main__':make()


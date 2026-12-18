"""Create a portable review bundle excluding checkpoints, raw features and cached models."""
import sys, json, platform, shutil, zipfile, subprocess, re, collections
from pathlib import Path
from importlib.metadata import version
from check_phase7_inputs import R, P, Q, digest
from finalize_phase6 import read

def main():
    assert read(Q/'verification.json')['passed']
    runtime=dict(python=sys.version,platform=platform.platform(),packages={k:version(k) for k in
        ['torch','numpy','pandas','transformers','scikit-learn','scipy']},
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).splitlines())
    (Q/'runtime.json').write_text(json.dumps(runtime,indent=2)+'\n')
    paths=set()
    for pattern in ('exp_code/*.py','scripts/*phase7*.py','scripts/evaluate_phase7.sh','configs/convergence/phase[567]/*.json'):
        paths.update(R.glob(pattern))
    for src in ('eval_harness','eval_phase6_locked','phase6_p3_detail','audit_phase6_p3','finalize_phase6'):
        paths.add(R/f'scripts/{src}.py')
    for src in sorted(paths):
        dst=Q/'reproduction'/src.relative_to(R)
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dst)
    for r in read(Q/'freeze.json')['runs']:
        paths.update([R/r['val'],R/r['test']])
    paths.update(P.glob('*.csv'))
    paths.update(P.glob('*.md'))
    paths.update(P.parent.glob('phase5/*.md'))
    paths.update(P.glob('p3_seed/*_split.json'))
    paths.update([Q/'reproduction'/p.relative_to(R) for p in list(paths) if (Q/'reproduction'/p.relative_to(R)).is_file()])
    paths.update(p for p in Q.rglob('*') if p.is_file() and p.suffix not in ['.pt','.lock','.zip','.tmp','.pyc'] and p.name!='SHA256SUMS')
    assert len([p for p in paths if p.suffix=='.npz'])==33
    assert not any(p.suffix in ('.pt','.pkl','.bin','.zip') or p.stat().st_size>40*1024**2 for p in paths)
    report=(Q/'PHASE7_FINAL_REPORT.md').read_text()
    for link in re.findall(r'\]\(([^)]+)\)',report):
        dest=(Q/link).resolve()
        assert dest.is_dir() or dest in paths, link
    sums=Q/'SHA256SUMS'
    sums.write_text(''.join(f'{digest(p)}  {p.relative_to(R)}\n' for p in sorted(paths)))
    paths.add(sums)
    bundle=Q/'phase7_review.zip'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for src in sorted(paths):
            z.write(src,str(src.relative_to(R)))
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None and len(z.namelist())==len(paths)
    print('files',len(paths),'bytes',bundle.stat().st_size,'sha256',digest(bundle))

if __name__=='__main__':
    main()

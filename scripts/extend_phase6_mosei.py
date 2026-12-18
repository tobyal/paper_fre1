#!/usr/bin/env python3
"""When shared GPUs have capacity, finish the two pre-planned additional G02 MOSEI seeds."""
import fcntl,json,os,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
os.chdir(root)
phase=root/'results/convergence/phase6'
out=phase/'logs/resume'
out.mkdir(exist_ok=True,parents=True)
lock=(out/'mosei_extra.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
config='configs/convergence/phase6/G02_mosei.json'
os.environ.update(HF_HOME=str(root/'data/hf_cache'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                  OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',NUMPY_MADVISE_HUGEPAGE='0',
                  PYTORCH_CUDA_ALLOC_CONF='max_split_size_mb:128')
def load(p):
    return json.loads(p.read_text())
def choose():
    while True:
        usage={}
        for folder in Path('/proc').glob('[0-9]*'):
            try:
                if folder.stat().st_uid!=os.getuid():continue
                data=(folder/'cmdline').read_bytes().split(b'\0')
                if b'scripts/resume_phase6.sh' in data:
                    idx=data[data.index(b'scripts/resume_phase6.sh')+1].decode()
                    usage[idx]=usage.get(idx,0)+1
            except (OSError,IndexError):pass
        gpu_info=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
        free={g:int(mb) for g,mb in (s.split(', ') for s in gpu_info.splitlines())}
        candidates=[g for g in free if free[g]>=12500 and usage.get(g,0)<2]
        # Leave the first free slots to the higher-priority paired MMT runs.
        if candidates and (min(usage.get(g,0) for g in candidates)==0 or len(list((phase/'baselines').glob('mmt_sims_raw_matched_s*.json')))==3):
            return min(candidates,key=lambda g:(usage.get(g,0),-free[g]))
        time.sleep(60)
def run(cmd,name):
    for attempt in range(3):
        gpu=choose()
        print(time.ctime(),name,'GPU',gpu,flush=True)
        with (out/(name+'.log')).open('a') as f:
            ret=subprocess.run([sys.executable,'-u',*cmd],stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':gpu})
        if ret.returncode==0:return
        if 'out of memory' not in (out/(name+'.log')).read_text()[-1200:].lower():break
        time.sleep(100)
    raise RuntimeError(name)
def verify():
    subprocess.run(['sha256sum','--check',str(phase/'mosei_freeze.sha256')],check=True)
verify()
ref=load(phase/'val_runs/G02_mosei_s1111.json')['full_config']
for s in (1114,1115):
    key=f'G02_mosei_s{s}'
    vp=phase/'val_runs'/(key+'.json')
    cp=phase/'checkpoints'/(key+'.pt')
    if not vp.exists():
        run(['exp_code/train_minimal.py','--config',config,'--dataset','mosei','--seed',str(s),'--epochs','10',
             '--val_only','--save_checkpoint','--checkpoint_path',str(cp),'--out',str(vp),'--ledger_path',str(phase/'ledger.csv')],key)
    v=load(vp)
    assert cp.exists() and v['training_seed']==s and v['status']=='completed' and v['full_config']==ref
    assert v['checkpoint_reload_mae_diff']<=1e-4 and 'test' not in v
verify()
run(['scripts/eval_phase6_locked.py','--confirm_frozen','--dataset','mosei','--configs','G02','--seeds','1114,1115'],'mosei_extra_locked')
print('Additional seeds evaluated. Original three-seed P3 cohort remains unchanged.',flush=True)


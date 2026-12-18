"""Exactly six validation-only G07 jobs. Require matching preflight, never overwrite a run."""
import os, sys, subprocess, json, fcntl, time
from preflight_phase7 import R,Q,CFG,hashes

def main():
    lock = (Q/'logs/scheduler.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pre = json.loads((Q/'preflight.json').read_text())
    assert pre['passed'] and pre['inputs']==hashes() and set(pre['datasets'])=={'mosi','sims'}
    jobs = []
    for seed in range(1111,1114):
        for ds in ('sims','mosi'):
            key = f'G07_{ds}_s{seed}'
            val,ck = Q/f'val_runs/{key}.json', Q/f'checkpoints/{key}.pt'
            if val.is_file() and ck.is_file() and json.loads(val.read_text())['status']=='completed':
                print('reuse',key)
                continue
            assert not val.exists() and not ck.exists() and not (Q/f'logs/{key}.log').exists(), key
            cmd = [sys.executable,'-u','exp_code/train_minimal.py','--config',str(CFG),'--dataset',ds,
                   '--seed',str(seed),'--epochs','45','--val_only','--save_checkpoint','--checkpoint_path',
                   str(ck),'--out',str(val),'--ledger_path',str(Q/'ledger.csv'),'--eval_mask_seeds','2026,2027']
            jobs.append((key,cmd))
    live = {}
    failed = []
    while jobs or live:
        for key,(gpu,p) in list(live.items()):
            if p.poll() is None:
                continue
            del live[key]
            print(time.ctime(),'exit',key,p.returncode,flush=True)
            if p.returncode:
                failed.append(key)
        if jobs and not failed:
            free = list(map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free',
                '--format=csv,noheader,nounits'],text=True).split()))
            active = [g for g,_ in live.values()]
            candidates = [(active.count(g),-mb,g) for g,mb in enumerate(free)
                          if active.count(g)<2 and mb>=16000+8000*active.count(g)]
            if candidates:
                g = min(candidates)[2]
                key,cmd = jobs.pop(0)
                env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),PYTORCH_CUDA_ALLOC_CONF='max_split_size_mb:128')
                print(time.ctime(),'GPU',g,' '.join(cmd),flush=True)
                with (Q/f'logs/{key}.log').open('x') as f:
                    live[key] = (g,subprocess.Popen(cmd,cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT))
        if not live and failed:
            break
        time.sleep(2)
    assert not failed, failed
    print('6/6 completed')

if __name__=='__main__':
    main()

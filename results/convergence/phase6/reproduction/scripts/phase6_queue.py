"""Service only the interrupted Phase 6 jobs and the pre-specified matched MMT control."""
import fcntl, json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
phase = Path('results/convergence/phase6')
logs = phase/'logs/resume'
logs.mkdir(exist_ok=True,parents=True)
guard = (logs/'queue.lock').open('w')
fcntl.flock(guard, fcntl.LOCK_EX|fcntl.LOCK_NB)
# Minimum free VRAM at launch in MiB. Keep headroom for neighbours' transient peaks.
jobs = [('recap_mosei', 'recap_mosei', s, 16000) for s in [1111,1112,1113]]
jobs += [('lnln_mosei','lnln_mosei',1113,20000),('almt','almt_mosei',1113,14000),
         ('recap_sims_norm','recap_sims_norm',1113,14000)]
jobs += [('mmt_sims_raw_matched','mmt_sims_raw_matched',s,8500) for s in [1111,1112,1113]]
def is_running(name):
    with (logs/(name+'.lock')).open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False

def current_jobs():
    result={}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid != os.getuid(): continue
            data = (proc/'cmdline').read_bytes().split(b'\0')
            if b'scripts/resume_phase6.sh' not in data: continue
            idx=data.index(b'scripts/resume_phase6.sh')
            gpu=data[idx+1].decode()
            result[gpu]=result.get(gpu,0)+1
        except (OSError,IndexError): pass
    return result

def available():
    q = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
    return {idx:int(free) for idx,free in (line.split(', ') for line in q.splitlines())}

attempts={}
while True:
    pending=[]
    all_done=True
    for task,key,seed,threshold in jobs:
        name=f'{key}_s{seed}'
        f=phase/'baselines'/(name+'.json')
        if f.exists():
            rec=json.loads(f.read_text())
            assert rec['seed']==seed and len(rec['test']['proto_A_per_r'])==10 and rec['status']=='completed',f
            continue
        all_done=False
        if is_running(name): continue
        if attempts.get(name,0)>=3:
            print('Failed after three attempts:',name)
            continue
        pending.append((task,name,seed,threshold))
    if all_done:
        print('All recovery outputs present.',flush=True)
        break
    running=current_jobs()
    if not running and not pending: sys.exit(1)
    mem=available()
    delay=30
    for task,name,seed,threshold in pending:
        choices=[g for g,mb in mem.items() if mb>=threshold and running.get(g,0)<2]
        if not choices: continue
        gpu=min(choices,key=lambda g:(running.get(g,0),-mem[g]))
        log=logs/(name+'.log')
        print(time.ctime(), 'GPU',gpu,mem[gpu],'MiB free',name,flush=True)
        with log.open('a') as f:
            subprocess.Popen(['bash','scripts/resume_phase6.sh',gpu,task,str(seed)],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        attempts[name]=attempts.get(name,0)+1
        delay=50
        break
    time.sleep(delay)

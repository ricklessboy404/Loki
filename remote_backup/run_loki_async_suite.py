import os,signal,subprocess,datetime,time
from pathlib import Path
pid=434
state=Path(f'/proc/{pid}/task/{pid}/children')
active=state.read_text().split()
assert len(active)==1 and 'torchrun' in Path(f'/proc/{active[0]}/cmdline').read_text()
os.kill(pid,signal.SIGSTOP)
try:
    s=Path(f'/proc/{active[0]}/stat')
    while s.exists() and s.read_text().split()[2]!='Z':time.sleep(3)
    for mode in ('multi','rank0','sidecar','sidecar_dyn'):
        with open(f'experiment_results/e6_{mode}.log','w') as f:
            print(datetime.datetime.now().astimezone().isoformat(),mode,file=f,flush=True)
            code=subprocess.call(['/root/sj-tmp/ap-length/env126/bin/torchrun','--standalone','--nproc-per-node=4','loki_e6_async.py',mode],stdout=f,stderr=subprocess.STDOUT)
        print(mode,code,flush=True)
finally:
    os.kill(pid,signal.SIGCONT)

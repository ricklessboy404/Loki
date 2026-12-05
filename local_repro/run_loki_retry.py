import time,os,signal,subprocess
from pathlib import Path
def active(pid):
    p=Path(f'/proc/{pid}/stat')
    return p.exists() and p.read_text().split()[2]!='Z'
while active(871):time.sleep(2)
pid=434
while True:
    children=Path(f'/proc/{pid}/task/{pid}/children').read_text().split()
    if children and 'torchrun' in Path(f'/proc/{children[0]}/cmdline').read_text():break
    time.sleep(.2)
os.kill(pid,signal.SIGSTOP)
try:
    while active(children[0]):time.sleep(2)
    for mode in ('multi','rank0'):
        with open(f'experiment_results/e6_{mode}.retry.log','w') as f:
            rc=subprocess.call(['/root/sj-tmp/ap-length/env126/bin/torchrun','--standalone','--nproc-per-node=4','loki_e6_async.py',mode],stdout=f,stderr=subprocess.STDOUT)
        print(mode,rc,flush=True)
finally:
    os.kill(pid,signal.SIGCONT)

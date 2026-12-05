import datetime as dt, json,subprocess,os,time,sys
from pathlib import Path
R=Path('experiment_results')
cases=[('e5_1_weights',4,4,100,1,0),('e5_1_all',4,4,100,1,1)]
for pct in (25,100):
    for delta in (0,1): cases.append((f'e5_2_{pct}_{delta}',4,4,pct,delta,1))
for n in range(1,5):
    for m in range(1,5):
        if n!=m: cases.append((f'e5_3_{n}_{m}',n,m,0,1,1))
def stamp():return dt.datetime.now().astimezone().isoformat(timespec='milliseconds')
while Path('/proc/211').exists(): time.sleep(2)
summary=[]
for name,*args in cases:
    logfile=R/(name+'.log')
    cmd=['/root/sj-tmp/ap-length/env126/bin/torchrun','--standalone','--nproc-per-node=4','loki_e5.py',name,*map(str,args)]
    with logfile.open('w') as f:
        print(stamp(),cmd,file=f,flush=True)
        rc=subprocess.call(cmd,stdout=f,stderr=subprocess.STDOUT)
    if rc:
        data=logfile.read_text(errors='replace')
        row=dict(case=name,status='OOM' if 'OutOfMemoryError' in data or 'CUDA out of memory' in data else 'FAIL',exit_code=rc,log=str(logfile))
    else: row=json.loads((R/(name+'.json')).read_text())
    summary.append(row);(R/'e5_online_migration.json').write_text(json.dumps(summary,indent=2))
    print(stamp(),name,row['status'],flush=True)

from pathlib import Path
import datetime as dt,time
R=Path('experiment_results')
offset={}
with (R/'e5_e6_run.log').open('w',buffering=1) as out:
    print('Python 3.13.5 | torch 2.14.1+cu126 | CUDA 12.6 | NCCL 2.29.3 | 4 x RTX 3090',file=out)
    print('Loki git commit unavailable (deployed tree has no .git); original Python source manifest 268ab1586f5f5ec03671bfcd0a76a24a14ae657b8fed6e447e49da1ebe6bb75b; upstream manifest 37a69355204607a9dfe1af1802aabf7a5577d8922ddad29a50857bcdb275d0d2',file=out)
    print('weight seed 20261126; input seed 53000 + step; timestamps are collection times; original native timestamps preserved.',file=out)
    while True:
        for p in sorted(R.glob('*.log')):
            if p.name=='e5_e6_run.log':continue
            with p.open('rb') as src:
                pos=offset.get(p,0)
                src.seek(pos)
                for line in src:
                    print(dt.datetime.now().astimezone().isoformat(timespec='milliseconds'),p.name,line.decode(errors='replace').rstrip('\n'),file=out)
                offset[p]=src.tell()
        if (R/'.capture_complete').exists():break
        time.sleep(1)

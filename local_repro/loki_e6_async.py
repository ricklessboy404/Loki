"""Foreground training with local compiler threads or a persistent CPU sidecar."""
import argparse, concurrent.futures, multiprocessing, os, time, traceback, resource
from datetime import timedelta
import torch
import torch.distributed as dist
from loki_common import (cold, prepare, calibrated_model, AutoConfig, TrainingLoss, initialize, local_tokens, migrate, init_device_mesh)
from loki_common import publish
from loki_handoff import bind
from pathlib import Path
import json, statistics

def optimizer(module):
    return torch.optim.AdamW(module.parameters(),lr=1e-4,foreach=True)

def sidecar(pipe,cores):
    try:
        os.sched_setaffinity(0,cores)
        os.nice(10)
        torch.set_num_threads(min(4,len(cores)))
        from torch.testing._internal.distributed.fake_pg import FakeStore
        dist.init_process_group('fake',store=FakeStore(),rank=0,world_size=4)
        grid=init_device_mesh('cuda',(2,2),mesh_dim_names=('outer','inner'))
        calibrated_model(4)
        cache,_,_=cold(grid)
        pipe.send(('ready',os.getpid()))
        while True:
            request=pipe.recv()
            if request is None:break
            length,old=request
            start=time.monotonic()
            mod,indices,parts,pkg,reason=publish(cache,grid,length,old)
            del mod
            pipe.send(('ok',(indices,parts,start,time.monotonic(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,pkg,reason)))
    except BaseException:
        pipe.send(('error',traceback.format_exc()))
    finally:
        pipe.close()

def gpu_step(model,adam,config,grid,length,index,epoch):
    start=time.monotonic()
    x=local_tokens(config,4,length,index,grid,'cuda')
    adam.zero_grad(set_to_none=True)
    loss=model(x)
    loss.backward()
    adam.step()
    torch.cuda.synchronize()
    dist.barrier()
    end=time.monotonic()
    return dict(start=start-epoch,end=end-epoch,seconds=end-start,loss=loss.item(),length=length,index=index)

def run(mode):
    if mode in ('rank0','multi'):
        from loki_fx_tls import enable
        enable()
    rank=int(os.environ['LOCAL_RANK'])
    is_sidecar=mode.startswith('sidecar')
    cores=sorted(os.sched_getaffinity(0))
    reserved=cores[-4:]
    pipe=proc=None
    if is_sidecar:
        if rank==0:
            ctx=multiprocessing.get_context('spawn')
            pipe,child=ctx.Pipe()
            proc=ctx.Process(target=sidecar,args=(child,reserved))
            proc.daemon=True
            proc.start()
            child.close()
        os.sched_setaffinity(0,set(cores)-set(reserved))
    torch.set_num_threads(4)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl',timeout=timedelta(minutes=8),device_id=torch.device('cuda',rank))
    grid=init_device_mesh('cuda',(2,2),mesh_dim_names=('outer','inner'))
    config=AutoConfig.from_pretrained('qwen',local_files_only=True)
    calibrated_model(4)
    cache,model,old=cold(grid)
    model.to_empty(device='cuda')
    def reset():
        torch.manual_seed(20261126)
        ref=TrainingLoss(config)
        initialize(model,ref,grid,'cuda')
        return optimizer(model)
    if pipe:
        tag,data=pipe.recv()
        if tag!='ready': raise RuntimeError(data)
    dist.barrier()
    epoch=time.monotonic()
    adam=reset()
    clean=[gpu_step(model,adam,config,grid,1024,i,epoch) for i in range(25)][5:]
    adam=reset()
    seq=[gpu_step(model,adam,config,grid,1024,i,epoch) for i in range(5)]
    phases=[]
    controls=[]
    raw_base=torch.load(f'experiment_results/base_rank{rank}.pt',map_location='cpu',weights_only=True)
    def relative(model,reference):
        norm=torch.zeros(2,dtype=torch.float64,device='cuda')
        for n,p in model.named_parameters():
            a=p.detach().to_local().float()
            b=reference[n].to('cuda').float()
            norm[0]+=(a-b).square().sum(dtype=torch.float64)
            norm[1]+=b.square().sum(dtype=torch.float64)
        dist.all_reduce(norm)
        return (norm[0]/norm[1]).sqrt().item()
    length=1024
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        for target in ([2048,1024] if mode=='sidecar_dyn' else [2048]):
            def compile_local():
                torch.cuda.set_device(rank)
                t=time.monotonic()
                if mode=="rank0":
                    mod,choices,parts,pkg,reason=publish(cache,grid,target,old)
                else:
                    mod,choices,parts=prepare(cache,grid,target,old)
                    pkg=reason=None
                return mod,choices,parts,t,time.monotonic(),pkg,reason
            future=None
            if is_sidecar and rank==0:pipe.send((target,old))
            elif mode=='multi' or (mode=='rank0' and rank==0):future=pool.submit(compile_local)
            during=[]
            stable_clean=statistics.mean(v['seconds'] for v in (clean if length==1024 else seq[-10:]))
            while True:
                idx=seq[-1]['index']+1
                row=gpu_step(model,adam,config,grid,length,idx,epoch)
                during.append(row);seq.append(row)
                ready=(future.done() if future else (pipe.poll() if pipe else True))
                flag=torch.tensor(int(ready),device='cuda')
                dist.all_reduce(flag,op=dist.ReduceOp.MIN)
                if flag.item():break
            if rank==0:print("background ready",mode,length,target,len(during),flush=True)
            pause_start=time.monotonic()
            dist.barrier()
            meta=[None]; new=None
            if future:
                new,indices,parts,beg,end,pkg,reason=future.result()
                meta[0]=(indices,parts,beg,end,None,pkg,reason)
            elif pipe:
                tag,msg=pipe.recv()
                if tag!='ok':raise RuntimeError(msg)
                meta[0]=msg
            cast_start=time.monotonic()
            if mode!='multi':dist.broadcast_object_list(meta,src=0)
            cast_end=time.monotonic()
            indices,parts,beg,end,rss,pkg,reason=meta[0]
            residual_start=time.monotonic()
            if new is None and pkg is not None:
                try:
                    new=bind(pkg,config,grid)
                except Exception:
                    reason=traceback.format_exc()
                    print("Rank-local graph binding required",rank,reason,flush=True)
            if new is None:
                new,_,_=prepare(cache,grid,target,old,received=indices)
            residual=time.monotonic()-residual_start
            mig_start=time.monotonic()
            new.to_empty(device='cuda')
            next_adam=optimizer(new)
            migrate(model,adam,new,next_adam)
            torch.cuda.synchronize()
            mig=time.monotonic()-mig_start
            dist.barrier()
            finish=time.monotonic()
            count=15 if mode=='sidecar_dyn' else 20
            post=[gpu_step(new,next_adam,config,grid,target,i,epoch) for i in range(count)]
            seq.extend(post)
            actual={n:p.detach().to_local().cpu().clone() for n,p in new.named_parameters()}
            raw=relative(new,raw_base) if target==2048 and count==20 else None
            # Replay the synchronous target from the identical source update at commit.
            controls.append((model,adam,target,old,actual,post))
            inside=[v['seconds'] for v in during if v['start']+epoch<end and v['end']+epoch>beg]
            avg=statistics.mean(inside) if inside else None
            phase=dict(graph_export_error=reason,serialized_bytes=len(pkg["data"]) if pkg else 0,source=length,target=target,pause_s=finish-pause_start,commit_start=pause_start-epoch,commit_end=finish-epoch,bg_s=end-beg,bg_start=beg-epoch,bg_end=end-epoch,bg_parts=parts,bcast_s=cast_end-cast_start,residual_s=residual,migrate_s=mig,clean_s=stable_clean,during_s=avg,slowdown_pct=100*(avg/stable_clean-1) if avg else None,steps_during=during,post=post,unmatched_baseline_l2=raw,sidecar_peak_rss_kib=rss,peak_gpu_bytes=torch.cuda.max_memory_allocated(),rank_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            phases.append(phase)
            Path(f'experiment_results/e6_{mode}_rank{rank}.json').write_text(json.dumps(dict(phases=phases,steps=seq,clean=clean)))
            old,model,adam,length=indices,new,next_adam,target
    for phase,(model,adam,target,old,actual,post) in zip(phases,controls):
            count=len(post)
            ctrl,_,_=prepare(cache,grid,target,old)
            ctrl.to_empty(device='cuda')
            ctrl_adam=optimizer(ctrl)
            migrate(model,adam,ctrl,ctrl_adam)
            control=[gpu_step(ctrl,ctrl_adam,config,grid,target,i,epoch) for i in range(count)]
            matched=relative(ctrl,actual)
            err=max(abs(a['loss']-b['loss']) for a,b in zip(post,control))
            del ctrl,ctrl_adam
            phase.update(paired_losses=[v['loss'] for v in control],max_loss_error=err,relative_l2=matched)
    Path(f'experiment_results/e6_{mode}_rank{rank}.json').write_text(json.dumps(dict(phases=phases,steps=seq,clean=clean)))
    if pipe:pipe.send(None);proc.join()
    dist.destroy_process_group()
if __name__=='__main__':
    import sys
    run(sys.argv[1])

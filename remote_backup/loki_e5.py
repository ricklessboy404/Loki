"""Online migration with an instrumented gather/scatter relay on GPU 0."""
import sys, os, time, json, re, math
from pathlib import Path
from datetime import timedelta
from functools import lru_cache
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard, Replicate, distribute_tensor
from torch.distributed.tensor.placement_types import _StridedShard
from exp_e4_e2e_and_elastic import (AutoConfig, MixedPrecisionPolicy, TrainingLoss, calibrated_model, AutoParallel, SepiaSolver, finalize, build_parallel_module_sepia, initialize, local_tokens)
from runtime_helpers import maximum

def shape(k):
    return (2,2) if k == 4 else (k,)

def mesh(k):
    names=('outer','inner') if k == 4 else ('outer',)
    return DeviceMesh('cuda',torch.arange(k).reshape(shape(k)),mesh_dim_names=names)

def compile_model(config,k,grid,length):
    calibrated_model(k)
    with torch.device('meta'):
        model=TrainingLoss(config)
    ap=AutoParallel(model,lambda:torch.randint(config.vocab_size,(4,length),device='cuda'),grid,MixedPrecisionPolicy(param_dtype=torch.bfloat16,reduce_dtype=torch.float32),cost_model='measured',solver='approx',repeated_subgraphs=True)
    with ap:
        ap.add_input_constraints([(Shard(0),Replicate()) if grid.ndim==2 else (Shard(0),)])
        ap.add_parameter_memory_constraint(high=1/k)
        solver=SepiaSolver(ap.sharding_optimizer,old_assign=None,enable_coarsening=True,enable_fast_cost=True,bp_patience=35)
        solver.get_solution(verbose=False)
        placement,_=finalize(solver)
        model,_=build_parallel_module_sepia(ap,placement)
    return model

def train(model,opt,cfg,grid,L,start,count):
    losses=[]
    for step in range(start,start+count):
        x=local_tokens(cfg,4,L,step,grid,'cuda')
        opt.zero_grad(set_to_none=True)
        loss=model(x)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    opt.zero_grad(set_to_none=True)
    return losses

def spec(t,ndim=2):
    return tuple(t.placements) if isinstance(t,DTensor) else (Replicate(),)*ndim

def local(t):
    return t.to_local() if isinstance(t,DTensor) else t

@lru_cache(None)
def axes(dims,k,layouts,r):
    coords=divmod(r,shape(k)[1]) if len(shape(k))==2 else (r,)
    seq=[torch.arange(s,device='cuda') for s in dims]
    for width,idx,placement in zip(shape(k),coords,layouts):
        if not placement.is_replicate():
            pieces=(_StridedShard(0,split_factor=placement.split_factor) if isinstance(placement,_StridedShard) else Shard(0))
            seq[placement.dim]=pieces._split_tensor(seq[placement.dim],width,with_padding=False)[0][idx]
    return tuple(torch.meshgrid(*seq,indexing='ij'))

def relay(value,dims,dtype,n,m,src,dst,rank,skip):
    if skip and n==m and src==dst:
        return value,0
    payload=0
    full=torch.empty(dims,device='cuda',dtype=dtype) if rank==0 else None
    for r in range(n):
        coord=divmod(r,shape(n)[1]) if len(shape(n))==2 else (r,)
        if any(p.is_replicate() and c for p,c in zip(src,coord)):
            continue
        ix=axes(dims,n,src,r)
        if rank==0:
            piece=value if r==0 else torch.empty(ix[0].shape,device='cuda',dtype=dtype)
            if r:
                dist.recv(piece,r)
            full[ix]=piece
        elif rank==r:
            dist.send(value.contiguous(),0)
            payload+=value.numel()*value.element_size()
    out=None
    for r in range(m):
        ix=axes(dims,m,dst,r)
        if rank==0:
            piece=full[ix].contiguous()
            if r:
                dist.send(piece,r)
                payload+=piece.numel()*piece.element_size()
            else:
                out=piece
        elif rank==r:
            out=torch.empty(ix[0].shape,device='cuda',dtype=dtype)
            dist.recv(out,0)
    return out,payload

def main():
    n,m,percent,delta,with_opt=map(int,sys.argv[2:])
    case=sys.argv[1]
    rank=int(os.environ['RANK'])
    torch.cuda.set_device(rank)
    torch.set_num_threads(4)
    start=time.perf_counter()
    dist.init_process_group('nccl',timeout=timedelta(minutes=12),device_id=torch.device('cuda',rank))
    old_grid=mesh(n)
    new_grid=old_grid if n==m else mesh(m)
    if n!=m:
        # All four members of the parent NCCL group participate in subgroup creation.
        old_grid._flatten()
        new_grid._flatten()
    dist.barrier()
    comm=maximum(time.perf_counter()-start,'cuda')
    cfg=AutoConfig.from_pretrained('qwen',local_files_only=True)
    L=2048 if n==m else 1024
    checkpoint={}
    if rank<n:
        old=compile_model(cfg,n,old_grid,1024)
        old.to_empty(device='cuda')
        torch.manual_seed(20261126)
        ref=TrainingLoss(cfg)
        initialize(old,ref,old_grid,'cuda')
        del ref
        adam=torch.optim.AdamW(old.parameters(),lr=1e-4,foreach=True)
        train(old,adam,cfg,old_grid,1024,0,5)
        # An independent canonical state in host RAM supplies the numerical control.
        for name,t in list(old.named_parameters())+list(old.named_buffers()):
            vals={'param':t} if name in dict(old.named_parameters()) else {'buffer':t}
            if with_opt and t in adam.state:
                vals.update(adam.state[t])
            for field,v in vals.items():
                a=v.detach()
                full=a.full_tensor() if isinstance(a,DTensor) else a
                if rank==0:
                    checkpoint[name,field]=full.cpu().clone()
        if n!=m:
            source={(name,'param'):p for name,p in old.named_parameters()}
            source.update({(name,'buffer'):v for name,v in old.named_buffers()})
            for name,p in old.named_parameters():
                source.update({(name,key):v for key,v in adam.state[p].items()})
        del adam,old
    dist.barrier()
    if rank<m:
        target=compile_model(cfg,m,new_grid,L)
        target.to_empty(device='cuda')
        optim=torch.optim.AdamW(target.parameters(),lr=1e-4,foreach=True)
        tensors=dict(list(target.named_parameters())+list(target.named_buffers()))
    descriptor=[None]
    if rank==0:
        descriptor[0]=[(name,key,tuple(v.shape),v.dtype,spec(tensors[name],new_grid.ndim),spec(source[name,key],old_grid.ndim) if n!=m else None) for (name,key),v in checkpoint.items()]
    dist.broadcast_object_list(descriptor)
    rows=descriptor[0]
    control={}
    staged={}
    for name,key,dims,dtype,dst,old_spec in rows:
        # Construct the target-layout reference independently using native DTensor slicing.
        full=checkpoint[name,key].to('cuda') if rank==0 else torch.empty(dims,device='cuda',dtype=dtype)
        dist.broadcast(full,0)
        if key=='step':
            if rank<m: control[name,key]=full.cpu().clone()
        elif rank<m:
            control[name,key]=local(distribute_tensor(full,new_grid,dst,src_data_rank=None)).cpu().clone()
        if n==m:
            num=re.search(r'layers\.(\d+)\.',name)
            changed=num and int(num[1])<28*percent/100 and len(dims)>0 and key!='step'
            src=(Shard(0),Replicate()) if changed else dst
            if changed and src==dst: src=(Replicate(),Shard(0))
            old_spec=src
            staged[name,key]=(full.cpu().clone() if key=='step' else local(distribute_tensor(full,old_grid,src,src_data_rank=None)).clone())
        elif rank<n:
            staged[name,key]=local(source[name,key]).detach()
        if key!='step': axes(dims,n,old_spec,0)
    if rank==0: checkpoint.clear()
    total={}
    for category,fields in [('param',('param','buffer')),('opt',('step','exp_avg','exp_avg_sq'))]:
        dist.barrier(); torch.cuda.synchronize()
        t0=time.perf_counter(); traffic=0
        for name,key,dims,dtype,dst,src in rows:
            if key not in fields: continue
            value=staged.get((name,key))
            if key=='step':
                v=value.cuda() if rank==0 else torch.empty(dims,device='cuda',dtype=dtype)
                for peer in range(1,m):
                    if rank==0:
                        dist.send(v,peer); traffic+=v.element_size()
                    elif rank==peer:
                        dist.recv(v,0)
                if rank<m: optim.state[tensors[name]][key]=v.cpu()
                continue
            if n==m:
                num=re.search(r'layers\.(\d+)\.',name)
                changed=num and int(num[1])<28*percent/100 and len(dims)>0
                src=(Shard(0),Replicate()) if changed else dst
                if changed and src==dst: src=(Replicate(),Shard(0))
            out,b=relay(value,dims,dtype,n,m,src,dst,rank,delta)
            traffic+=b
            if rank<m:
                q=tensors[name]
                if key in ('param','buffer'): local(q).detach().copy_(out)
                else: optim.state[q][key]=DTensor.from_local(out,new_grid,dst,shape=q.shape,stride=q.stride(),run_check=False)
        torch.cuda.synchronize()
        total[category+'_s']=maximum(time.perf_counter()-t0,'cuda')
        volume=torch.tensor(traffic,device='cuda');dist.all_reduce(volume)
        total[category+'_bytes']=volume.item()
    staged.clear()
    if n!=m and rank<n: source.clear()
    if rank<m:
        migrated=train(target,optim,cfg,new_grid,L,5,10)
        optim=torch.optim.AdamW(target.parameters(),lr=1e-4,foreach=True)
        for (name,key),v in control.items():
            q=tensors[name]
            if key in ('param','buffer'): local(q).detach().copy_(v)
            elif key=='step': optim.state[q][key]=v.clone()
            else: optim.state[q][key]=DTensor.from_local(v.cuda(),new_grid,spec(q,new_grid.ndim),shape=q.shape,stride=q.stride(),run_check=False)
        direct=train(target,optim,cfg,new_grid,L,5,10)
        error=max(abs(x-y) for x,y in zip(migrated,direct))
    error=maximum(error if rank<m else 0,'cuda')
    if rank==0:
        total.update(case=case,n=n,m=m,comm_init_s=comm,loss=migrated,control_loss=direct,max_absolute_error=error,status='PASS' if error<=0.001 and total['param_bytes']>0 else 'FAIL')
        Path(f'experiment_results/{case}.json').write_text(json.dumps(total,indent=2))
    dist.destroy_process_group()

if __name__=='__main__':
    main()

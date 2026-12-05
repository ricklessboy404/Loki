"""Training-state and exact owner-label migration diagnostics reused from the prior experiment."""
import hashlib
import math
import time
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor,Shard,Replicate,distribute_tensor
from torch.distributed.tensor.placement_types import _StridedShard

def maximum(value,device):
    x=torch.tensor(value,device=device,dtype=torch.float64);dist.all_reduce(x,op=dist.ReduceOp.MAX);return x.item()

def sync():
    torch.cuda.synchronize();dist.barrier()

@torch.no_grad()
def initialize(module,reference,mesh,device):
    for name,p in module.named_parameters():
        ref=reference.get_parameter(name).detach().to(device=device,dtype=p.dtype)
        val=distribute_tensor(ref,mesh,p.placements,src_data_rank=None) if isinstance(p,DTensor) else ref
        p.copy_(val)
        del ref,val
    for name,b in module.named_buffers():
        ref=reference.get_buffer(name).detach().to(device=device,dtype=b.dtype)
        val=distribute_tensor(ref,mesh,b.placements,src_data_rank=None) if isinstance(b,DTensor) else ref
        b.copy_(val)
        del ref,val

def fingerprints(module,optimizer):
    rank=dist.get_rank(); hashes={k:hashlib.sha256() for k in ['parameters','adam','buffers']}
    def add(kind,name,value):
        full=value.detach().full_tensor() if isinstance(value,DTensor) else value.detach()
        if rank==0:
            h=hashes[kind];h.update(name.encode());h.update(str((tuple(full.shape),full.dtype)).encode());h.update(full.cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        del full
    for name,p in module.named_parameters():
        add('parameters',name,p)
        for k,v in sorted(optimizer.state[p].items()):
            if isinstance(v,torch.Tensor):add('adam',name+':'+k,v)
    for name,b in module.named_buffers():add('buffers',name,b)
    return {k:v.hexdigest() for k,v in hashes.items()} if rank==0 else None

def interval(tensor,rank,shape=(2,2)):
    coords=(rank//shape[1],rank%shape[1]); starts=[0]*tensor.ndim; sizes=list(tensor.shape)
    for axis,placement in enumerate(tensor.placements):
        if isinstance(placement,Shard):
            d=placement.dim;chunk=(sizes[d]+shape[axis]-1)//shape[axis]
            offset=min(coords[axis]*chunk,sizes[d]);starts[d]+=offset;sizes[d]=min(chunk,sizes[d]-offset)
    return [(s,s+n) for s,n in zip(starts,sizes)]

def crossing_bytes(old,new):
    if not isinstance(old,DTensor) or old.placements==new.placements:return 0
    # Fully-sharded parameter placements partition the global tensor.
    if not all(type(p) is Shard for p in old.placements+new.placements):return None
    total=0
    for r in range(4):
        a=interval(old,r)
        for q in range(4):
            if r==q:continue
            b=interval(new,q)
            total+=math.prod(max(0,min(x[1],y[1])-max(x[0],y[0])) for x,y in zip(a,b))*old.element_size()
    return total

@torch.no_grad()
def measure_logical_payload(old, old_optimizer, new, device):
    local_bytes=0
    changes=[]
    rank=dist.get_rank()
    for name,q in new.named_parameters():
        p=old.get_parameter(name)
        if not isinstance(p,DTensor) or p.placements==q.placements:
            continue
        if not all(isinstance(layout,(Shard,_StridedShard,Replicate)) for layout in p.placements):
            raise RuntimeError('Unsupported persistent source placement')
        # A bit mask records every rank already storing this global element.
        # Replicated source chunks must carry the same mask on every replica.
        # SUM equals bitwise OR here: each axis introduces disjoint rank sets.
        owner_local=torch.full(p.to_local().shape,1<<rank,device=p.device,dtype=torch.int32)
        for axis,layout in enumerate(p.placements):
            if isinstance(layout,Replicate):
                dist.all_reduce(owner_local,op=dist.ReduceOp.SUM,group=p.device_mesh.get_group(axis))
        owners=DTensor.from_local(owner_local,device_mesh=p.device_mesh,placements=p.placements,run_check=False,shape=p.shape,stride=p.stride())
        received=owners.redistribute(placements=q.placements).to_local()
        incoming=int(((received & (1<<rank))==0).sum().item())
        bytes_per_index=p.element_size()
        state_names=[]
        for key,value in old_optimizer.state[p].items():
            if isinstance(value,DTensor):
                assert value.placements==p.placements and value.shape==p.shape
                bytes_per_index+=value.element_size();state_names.append(key)
        local_bytes+=incoming*bytes_per_index
        changes.append(dict(name=name,shape=list(p.shape),old_placements=[repr(x) for x in p.placements],new_placements=[repr(x) for x in q.placements],state_names=state_names,bytes_per_index=bytes_per_index))
        del owner_local,owners,received
    count=torch.tensor(local_bytes,device=device,dtype=torch.int64)
    dist.all_reduce(count,op=dist.ReduceOp.SUM)
    return int(count.item()),changes

@torch.no_grad()
def migrate(old,old_optimizer,new,new_optimizer):
    moved=0;changed=0;unknown=0
    for name,q in new.named_parameters():
        p=old.get_parameter(name)
        if isinstance(p,DTensor) and p.placements!=q.placements:changed+=1
        nbytes=crossing_bytes(p,q)
        if nbytes is None:unknown+=1
        else:moved+=nbytes
        value=p.detach().redistribute(placements=q.placements) if isinstance(p,DTensor) else p.detach()
        q.copy_(value)
        state={}
        for key,v in old_optimizer.state[p].items():
            if isinstance(v,DTensor):
                state[key]=v.detach().redistribute(placements=q.placements).clone()
                if nbytes is not None:moved+=nbytes*v.element_size()//p.element_size()
            elif isinstance(v,torch.Tensor):state[key]=v.detach().clone()
            else:state[key]=v
        new_optimizer.state[q]=state
    for name,b in new.named_buffers():
        p=old.get_buffer(name)
        b.copy_(p.redistribute(placements=b.placements) if isinstance(p,DTensor) else p)
    return dict(changed_parameter_tensors=changed,logical_cross_rank_payload_bytes=moved,unknown_payload_tensors=unknown)

def local_tokens(config,batch,length,step,mesh,device):
    g=torch.Generator().manual_seed(53000+step)
    tokens=torch.randint(config.vocab_size,(batch,length),generator=g)
    coord=mesh.get_coordinate()[0];return tokens.chunk(mesh.shape[0],dim=0)[coord].to(device)

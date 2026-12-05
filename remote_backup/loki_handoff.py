"""Bundle the rank-independent AOT callable for the four foreground ranks."""
import functools
import inspect
import torch
from torch.distributed.tensor import empty as dt_empty
from torch._functorch.aot_autograd import aot_compile_joint_with_descriptors
from torch._dynamo.aot_compile_types import BundledAOTAutogradSerializableCallable as Bundle
from torch._inductor.output_code import RegionalOutputCode, _node_metadata_key_filter_safe
from autoparallel.api import make_parallel_module
from plan_3090 import TrainingLoss

def pack(jd,model):
    def backend(gm,example_inputs):
        return RegionalOutputCode(gm,ops_filter=None)
    fn=aot_compile_joint_with_descriptors(jd,fw_compiler=backend,bw_compiler=backend,serializable=True)
    inner=inspect.unwrap(fn)
    seen=set()
    def locate(v):
        if isinstance(v,Bundle):return v
        if id(v) in seen or not inspect.isfunction(v):return None
        seen.add(id(v))
        for c in (v.__closure__ or ()):
            try:found=locate(c.cell_contents)
            except ValueError:continue
            if found is not None:return found
    inner=inner if isinstance(inner,Bundle) else locate(fn)
    if inner is None:raise RuntimeError('AOT callable exposes no serializable bundle')
    data=Bundle.serialize_compile_artifacts(inner)
    def specs(pairs):
        return [(n,tuple(p.shape),p.dtype,tuple(p.placements),p.requires_grad) for n,p in pairs]
    return dict(data=data,params=specs(model.named_parameters()),buffers=specs(model.named_buffers()),param_order=jd.params_spec,buffer_order=jd.buffers_spec,out_spec=jd.out_spec)


def _loki_meta_key_filter(k: str) -> bool:
    return k != "val" and _node_metadata_key_filter_safe(k)


def pack_stripped(jd, model):
    def backend(gm, example_inputs):
        return RegionalOutputCode(
            gm,
            ops_filter=None,
            node_metadata_key_filter=_loki_meta_key_filter,
        )
    fn = aot_compile_joint_with_descriptors(
        jd, fw_compiler=backend, bw_compiler=backend, serializable=True
    )
    inner = inspect.unwrap(fn)
    seen = set()
    def locate(v):
        if isinstance(v, Bundle):
            return v
        if id(v) in seen or not inspect.isfunction(v):
            return None
        seen.add(id(v))
        for c in (v.__closure__ or ()):
            try:
                found = locate(c.cell_contents)
            except ValueError:
                continue
            if found is not None:
                return found
    inner = inner if isinstance(inner, Bundle) else locate(fn)
    if inner is None:
        raise RuntimeError("AOT callable exposes no serializable bundle")
    data = Bundle.serialize_compile_artifacts(inner)
    def specs(pairs):
        return [(n, tuple(p.shape), p.dtype, tuple(p.placements), p.requires_grad) for n, p in pairs]
    return dict(
        data=data,
        params=specs(model.named_parameters()),
        buffers=specs(model.named_buffers()),
        param_order=jd.params_spec,
        buffer_order=jd.buffers_spec,
        out_spec=jd.out_spec,
    )

def bind(package,config,mesh):
    compiled=Bundle.deserialize_compile_artifacts(package['data'])
    def allocate(entries):
        return {n:dt_empty(shape,device_mesh=mesh,placements=placements,dtype=dtype,requires_grad=grad) for n,shape,dtype,placements,grad in entries}
    params={n:torch.nn.Parameter(p,requires_grad=p.requires_grad) for n,p in allocate(package['params']).items()}
    buffers=allocate(package['buffers'])
    def forward(self,x):
        args=[self.get_parameter(n).to_local() for n in package['param_order']]
        args.extend(self.get_buffer(n).to_local() for n in package['buffer_order'])
        args.append(x)
        result=compiled(*args)
        return torch.utils._pytree.tree_unflatten(result,package['out_spec'])
    with torch.device('meta'):
        ref=TrainingLoss(config)
    return make_parallel_module(ref,params,buffers,forward_fn=forward)

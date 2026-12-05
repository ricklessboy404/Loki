from pathlib import Path
import textwrap
s=Path('exp_e4_e2e_and_elastic.py').read_text()
a=s.index('    config =',s.index('def mode_e2e_4gpu'))
b=s.index('    pm_cur.to_empty',a)
body=s[a:b]
body=body.replace('    if rank == 0:', '    if False:')
p=s[:s.index('def mode_e2e_4gpu')]+'def cold(mesh):\n'+body+'''    old_map = {n.name: idx for n, idx in extract_old_assign_from_opt(opt_1k, eng_1k).items()}
    return cache,pm_cur,old_map
'''
a=s.index('        with torch.device("meta"):',s.index('# E1: Trace + Skeleton Reuse'))
b=s.index('        # Real GPU weight',a)
body=textwrap.indent(textwrap.dedent(s[a:b]),'    ')
a=body.index('        eng_new =')
b=body.index('        t_plan =',a)
body=body[:a]+'        if received is None:\n'+textwrap.indent(body[a:b],'    ')+'''            choices={n.name:opt_new.strats[n].strategies.index(v) for n,v in opt_new._extract_and_validate_solution().items()}
        else:
            indices={n:opt_new.strats[n].strategies[received[n.name]] for n in opt_new.strats if n.name in received}
            sp_new=opt_new._to_orig_solution(indices)
            choices=received
'''+body[b:]
p+='''def prepare(cache,mesh,target_L,old_assign_by_name,received=None):
    t_start=time.perf_counter()
    config=AutoConfig.from_pretrained('qwen',local_files_only=True)
    mp=MixedPrecisionPolicy(param_dtype=torch.bfloat16,reduce_dtype=torch.float32)
    def make_in(L):
        return lambda: torch.randint(config.vocab_size,(4,L),device='cuda')
'''+body+'''    return pm_new,choices,(t_trace,t_plan,t_apply)
'''
Path('loki_common.py').write_text(p)

from pathlib import Path
p=Path('exp_e4_e2e_and_elastic.py').read_text()
p=p[:p.index('        if rank == 0:\n',p.index('        rec = {',p.index('# Real GPU weight')))] if False else p[:p.index('        steady = run_steps(pm_cur',p.index('# Real GPU weight'))]
p=p.replace('[(2048, 20), (4096, 10)]','[(2048, 20)]')
p=p.replace('    stats_1k = run_steps(pm_cur, opt_cur, config, 4, 1024, mesh, device, warmup=2, steps=5)', '''    stats_1k = run_steps(pm_cur, opt_cur, config, 4, 1024, mesh, device, warmup=0, steps=5)''')
p=p.replace('        torch.cuda.synchronize()\n        dt =','        sync_all()\n        dt =').replace('"mean_step_s": mean_s,','"step_times_s": step_times, "losses": losses, "mean_step_s": mean_s,')
p=p.replace('        sync_all()\n        t_start = time.perf_counter()', '        pause_start = time.perf_counter()\n        sync_all()\n        t_start = time.perf_counter()')
p += '''        sync_all()
        pause = time.perf_counter() - pause_start
        steady = run_steps(pm_cur, opt_cur, config, 4, target_L, mesh, device, warmup=0, steps=20)
        rows = [None]*4
        dist.all_gather_object(rows,dict(pause=pause,trace=t_trace,plan=t_plan,apply=t_apply,migration=t_migrate,source=stats_1k,target=steady))
        if rank == 0:
            Path("experiment_results/e6_base_ranks.json").write_text(json.dumps(rows,indent=2))
        torch.save({n:p.detach().to_local().cpu() for n,p in pm_cur.named_parameters()}, f"experiment_results/base_rank{rank}.pt")
if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl",timeout=timedelta(seconds=600))
    try:
        mode_e2e_4gpu(None)
    finally:
        dist.destroy_process_group()
'''
Path('loki_e6_base.py').write_text(p)

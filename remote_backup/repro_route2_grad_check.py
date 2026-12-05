import os
import pickle
import time
from datetime import timedelta
import torch
import torch.distributed as dist

from loki_common import (
    AutoConfig,
    AutoParallel,
    MixedPrecisionPolicy,
    Replicate,
    Shard,
    TrainingLoss,
    calibrated_model,
    cold,
    estimate_adaptive_param_budget_high,
    init_device_mesh,
    initialize,
    local_tokens,
    mark_fsdp_all_gather_recomputation,
    prepare,
    templated_apply_placement_common,
)
from loki_handoff_code import bind_code, pack_code, rank_generic_sharding


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=5), device_id=torch.device("cuda", rank))
    grid = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    calibrated_model(4)
    cache, _, old = cold(grid)

    # 1. Build pm_ref on all ranks and get choices
    pm_ref, choices, _ = prepare(cache, grid, 2048, old)

    # 2. ONLY Rank 0 packs under rank_generic_sharding and broadcasts pkg to all 4 ranks!
    meta = [None]
    if rank == 0:
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        with torch.device("meta"):
            m_new = TrainingLoss(config)
        ap_new = AutoParallel(
            m_new,
            lambda: torch.randint(config.vocab_size, (4, 2048), device="cuda"),
            grid, mp, cost_model="measured", solver="approx", repeated_subgraphs=True,
        )
        cache.materialize_concrete_graph_from_symbolic(ap_new)
        with ap_new.fake_mode, grid:
            opt_new, _ = cache.fast_build_sharding_optimizer(ap_new.gm, grid, True)
            ap_new.sharding_optimizer = opt_new
            ap_new.input_constraints = None
            ap_new.output_constraints = None
            ap_new.active = True
            ap_new.add_input_constraints([(Shard(0), Replicate())])
            budget_info = estimate_adaptive_param_budget_high(opt_new)
            ap_new.add_parameter_memory_constraint(high=min(0.25, budget_info["recommended_high"]))
            indices = {n: opt_new.strats[n].strategies[choices[n.name]] for n in opt_new.strats if n.name in choices}
            sp_new = opt_new._to_orig_solution(indices)
            with rank_generic_sharding(grid):
                sharded_params, sharded_buffers = templated_apply_placement_common(ap_new, sp_new)
                mark_fsdp_all_gather_recomputation(ap_new.parallel_gm.graph, ap_new.reshard_after_forward)
                meta[0] = pack_code(ap_new.joint_with_descriptors, sharded_params, sharded_buffers, grid)
    dist.broadcast_object_list(meta, src=0)
    pkg = meta[0]
    pm_code = bind_code(pkg, config, grid)

    # 3. Compare parameter specs
    ref_p = dict(pm_ref.named_parameters())
    code_p = dict(pm_code.named_parameters())
    spec_diffs = []
    for n in ref_p:
        a, b = code_p[n], ref_p[n]
        sa = (tuple(a.placements), a.dtype, tuple(a.to_local().shape), tuple(a.to_local().stride()))
        sb = (tuple(b.placements), b.dtype, tuple(b.to_local().shape), tuple(b.to_local().stride()))
        if sa != sb:
            spec_diffs.append((n, sa, sb))
    if rank == 0:
        print(f"SPEC_DIFFS_COUNT={len(spec_diffs)} sample={spec_diffs[:5]}", flush=True)

    # 4. Initialize identically & run 1 forward+backward step
    pm_ref.to_empty(device="cuda")
    pm_code.to_empty(device="cuda")
    torch.manual_seed(20261126)
    initialize(pm_ref, TrainingLoss(config), grid, "cuda")
    torch.manual_seed(20261126)
    initialize(pm_code, TrainingLoss(config), grid, "cuda")

    x = local_tokens(config, 4, 2048, 0, grid, "cuda")
    loss_r = pm_ref(x)
    loss_r.backward()
    loss_c = pm_code(x)
    loss_c.backward()

    if rank == 0:
        print(f"RANK0_LOSS code={loss_c.item()} ref={loss_r.item()} diff={abs(loss_c.item() - loss_r.item())}", flush=True)
    diffs = []
    for n in ref_p:
        gc = code_p[n].grad.to_local()
        gr = ref_p[n].grad.to_local()
        md = (gc.float() - gr.float()).abs().max().item()
        diffs.append((md, n))
    diffs.sort(reverse=True)
    mx = torch.tensor(diffs[0][0], device="cuda")
    dist.all_reduce(mx, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(f"GLOBAL_MAX_GRAD_DIFF={mx.item()} worst={diffs[0][1]}", flush=True)

    # 5. Re-init identically & run 20 AdamW steps
    torch.manual_seed(20261126)
    initialize(pm_ref, TrainingLoss(config), grid, "cuda")
    torch.manual_seed(20261126)
    initialize(pm_code, TrainingLoss(config), grid, "cuda")
    opt_r = torch.optim.AdamW(pm_ref.parameters(), lr=1e-4, foreach=True)
    opt_c = torch.optim.AdamW(pm_code.parameters(), lr=1e-4, foreach=True)
    losses_r, losses_c = [], []
    for step in range(20):
        xi = local_tokens(config, 4, 2048, step, grid, "cuda")
        opt_r.zero_grad(set_to_none=True)
        lr = pm_ref(xi); lr.backward(); opt_r.step()
        opt_c.zero_grad(set_to_none=True)
        lc = pm_code(xi); lc.backward(); opt_c.step()
        losses_r.append(lr.item()); losses_c.append(lc.item())
    norm = torch.zeros(2, dtype=torch.float64, device="cuda")
    for n in ref_p:
        a = code_p[n].detach().to_local().float()
        b = ref_p[n].detach().to_local().float()
        norm[0] += (a - b).square().sum(dtype=torch.float64)
        norm[1] += b.square().sum(dtype=torch.float64)
    dist.all_reduce(norm)
    rel_l2 = (norm[0] / norm[1]).sqrt().item()
    max_le = max(abs(a - b) for a, b in zip(losses_c, losses_r))
    if rank == 0:
        print(f"20STEP_SAME_CHOICES max_loss_error={max_le} relative_l2={rel_l2}", flush=True)
        print("20STEP_DIFFS:", [round(a-b, 4) for a, b in zip(losses_c, losses_r)], flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
set -uo pipefail
WORK=/root/sj-tmp/sepia-20261129
TORCHRUN=/root/sj-tmp/ap-length/env126/bin/torchrun
cd "$WORK"

echo "=== [GPU SUITE 2/4] E2 Isolated Cold-Process 4-GPU 50-Step Throughput ==="
"$TORCHRUN" --nproc_per_node=4 --master_port=29601 "$WORK/exp_e2_gpu_verify.py" --plan "$WORK/results/full.exact.json" --seq-len 2048 --steps 50 --warmup 5 --out "$WORK/results/gpu_2k_b1_full_native.json"
"$TORCHRUN" --nproc_per_node=4 --master_port=29602 "$WORK/exp_e2_gpu_verify.py" --plan "$WORK/results/full.exact.json" --seq-len 2048 --steps 50 --warmup 5 --use-sepia-apply --out "$WORK/results/gpu_2k_b1_full_sepia_apply.json"
"$TORCHRUN" --nproc_per_node=4 --master_port=29603 "$WORK/exp_e2_gpu_verify.py" --plan "$WORK/results/e2a_coarsen.exact.json" --seq-len 2048 --steps 50 --warmup 5 --use-sepia-apply --out "$WORK/results/gpu_2k_e2a_coarsen.json"
"$TORCHRUN" --nproc_per_node=4 --master_port=29604 "$WORK/exp_e2_gpu_verify.py" --plan "$WORK/results/e2b_general_pold.exact.json" --seq-len 2048 --steps 50 --warmup 5 --use-sepia-apply --out "$WORK/results/gpu_2k_e2b_general_pold.json"

echo "=== [GPU SUITE 2b/4] Real 4-GPU OOM Boundary Test (S=4096 & S=8192) ==="
"$TORCHRUN" --nproc_per_node=4 --master_port=29605 "$WORK/exp_e2_gpu_verify.py" --plan "$WORK/results/old_high1_1k.exact.json" --seq-len 4096 --steps 5 --warmup 2 --use-sepia-apply --out "$WORK/results/gpu_oom_4k_replay_high1.json" || true
"$TORCHRUN" --nproc_per_node=4 --master_port=29606 "$WORK/exp_e2_gpu_verify.py" --plan "$WORK/results/e2_adaptive_4096.exact.json" --seq-len 4096 --steps 5 --warmup 2 --use-sepia-apply --out "$WORK/results/gpu_oom_4k_sepia_adaptive.json" || true
"$TORCHRUN" --nproc_per_node=4 --master_port=29607 "$WORK/exp_e2_gpu_verify.py" --plan "$WORK/results/old_high1_1k.exact.json" --seq-len 8192 --steps 5 --warmup 2 --use-sepia-apply --out "$WORK/results/gpu_oom_8k_replay_high1.json" || true
"$TORCHRUN" --nproc_per_node=4 --master_port=29608 "$WORK/exp_e2_gpu_verify.py" --plan "$WORK/results/e2_adaptive_8192.exact.json" --seq-len 8192 --steps 5 --warmup 2 --use-sepia-apply --out "$WORK/results/gpu_oom_8k_sepia_adaptive.json" || true

echo "=== [GPU SUITE 3/4] E4 End-to-End 4-GPU Trajectory (1024 -> 2048 -> 4096 -> 1024 hot) ==="
"$TORCHRUN" --nproc_per_node=4 --master_port=29609 "$WORK/exp_e4_e2e_and_elastic.py" --mode e2e_4gpu 2>&1 | tee "$WORK/logs/e4_e2e_4gpu.log"

echo "=== [GPU SUITE 4/4] E4 Elastic 4->2 GPU Shrink (vs 30s Spot Grace Period) ==="
CUDA_VISIBLE_DEVICES=0,1 "$TORCHRUN" --nproc_per_node=2 --master_port=29610 "$WORK/exp_e4_e2e_and_elastic.py" --mode elastic_2gpu 2>&1 | tee "$WORK/logs/e4_elastic_2gpu.log"

echo "GPU_SUITE_ALL_DONE"

# Loki 阶段一真机实验结果

环境：4×RTX 3090，Qwen3-0.6B（28 层），PyTorch 2.14.1+cu126。稳态采用 5 步预热与 20 步测量；动态切换按规范单独采用 5/10/10 步。

E7：`BORDERLINE_REVIEW`；E8：`DEFER_COMPILE`。

| 场景 | 后端 | 口径 / 数量 | Spearman ρ | Kendall τ | Top-1 regret % | PIR % | PIR >5% % | MAPE % | Bias ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B=4, L=1024 | eager | raw / 8 | 0.620 | 0.500 | 0.000 | 25.000 | 26.087 | 62.439 | 0.369 |
| B=4, L=1024 | eager | dedup / 5 | 0.700 | 0.600 | 0.000 | 20.000 | 22.222 | 60.514 | 0.375 |
| B=4, L=2048 | eager | raw / 7 | 0.608 | 0.529 | 0.000 | 23.529 | 7.143 | 48.679 | 0.539 |
| B=4, L=2048 | eager | dedup / 4 | 0.400 | 0.333 | 0.000 | 33.333 | 20.000 | 48.395 | 0.495 |
| B=4, L=2048 | compile | raw / 6 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 15.461 | 0.815 |
| B=4, L=2048 | compile | dedup / 3 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 12.386 | 0.815 |
| B=2, L=2048 | eager | raw / 1 | — | — | 0.000 | — | — | 52.544 | 0.475 |
| B=2, L=2048 | eager | dedup / 1 | — | — | 0.000 | — | — | 52.544 | 0.475 |

| 官方链路 / 阶段 | 状态 | 构图与规划 s | 首步 s | 稳态 ms | tokens/s | 峰值 GiB |
|---|---|---:|---:|---:|---:|---:|
| L=1024, eager | PASS | 127.212 | 7.330 | 1999.042 | 2048.981 | 9.497 |
| L=1024, off | FAIL | 128.270 | — | — | — | — |
| L=1024, on | FAIL | 128.414 | — | — | — | — |
| L=2048, eager | PASS | 123.537 | 11.899 | 1903.458 | 4303.746 | 11.950 |
| L=2048, off | PASS | 121.207 | 205.062 | 1229.289 | 6664.017 | 12.596 |
| L=2048, on | PASS | 122.341 | 210.573 | 1229.744 | 6661.549 | 12.599 |
| L=4096, on | OOM | 115.557 | — | — | — | — |
| 动态阶段 1, L=1024 | FAIL | 141.587 | — | — | — | — |
| 动态阶段 2, L=2048 | NOT_EXECUTED | — | — | — | — | — |
| 动态阶段 3, L=1024 | NOT_EXECUTED | — | — | — | — | — |

| 路线 2 / 预热 | 状态 | 后台准备 s | 提交停顿 s | 编译首步停顿 s | 稳态 ms | Loss 最大差 | relative L2 |
|---|---|---:|---:|---:|---:|---:|---:|
| E8-3 | PASS | 39.093 | 0.742 | 168.648 | 1213.119 | 0.000 | 0.000407 |
| E8-4 | PASS | — | — | 36.616 | 1206.529 | — | — |

判定依据：

- Core framework compiler failure: True.
- Steady throughput gain at sequence 2048: 54.84226296108812%.
- Dynamic cache hit: None; return stall: None s; unseen stall: None s.
- Route 2 status: PASS; max_loss_error: 0.0; relative_l2: 0.0004071183018184121.
- Cross-process prewarm status: PASS; stall after reuse: 36.6158339753747 s.

所有异常与未完成点：

- S2/C4: FAIL；['=====================================================']
- S2/C8 compile: FAIL；['']
- S3/C1: FAIL；["RuntimeError: Couldn't find appropriate constraint primals_312 input_constraint (Shard(dim=0),)"]
- S3/C2: FAIL；["RuntimeError: Couldn't find appropriate constraint primals_312 input_constraint (Shard(dim=0),)"]
- S3/C3: FAIL；['Non-finite loss observed in recorded training steps; timings retained as diagnostics and excluded from feasible ranking.']
- S3/C4: FAIL；['External guard stopped the already-started case after non-finite loss; no retry.']
- S3/C6: FAIL；['Non-finite loss observed in recorded training steps; timings retained as diagnostics and excluded from feasible ranking.']
- S3/C7: FAIL；['Non-finite loss observed in recorded training steps; timings retained as diagnostics and excluded from feasible ranking.']
- S3/C8: FAIL；["ValueError: Assignment violates joint decision group 170: ['neg_2', 'neg_5', 'neg_8', 'neg_11', 'neg_14', 'neg_17', 'neg_20', 'neg_23', 'neg_26', 'neg_29', 'neg_32', 'neg_35', 'neg_38', 'neg_41', 'neg_44', 'neg_47', 'neg_50', 'neg_53', 'neg_56', 'neg_59', 'neg_62', 'neg_65', 'neg_68', 'neg_71', 'neg_74', 'neg_77', 'neg_80']"]
- cold L=1024 off: FAIL；['']
- cold L=1024 on: FAIL；['']
- cold L=4096 on: OOM；['torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.64 GiB. GPU 0 has a total capacity of 23.69 GiB of which 2.53 GiB is free. Process 1471164 has 21.16 GiB memory in use. Of the allocated memory 20.32 GiB is allocated by PyTorch, and 331.78 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)']
- dynamic L=2048 off: FAIL；['']

## 结果解读

E7 主场景预测的最快策略均为实测最快。四种可行策略在 Eager 下的去重 ρ 为 0.400。限定两种后端均跑通的三个策略，Eager / Compiled 的 ρ 分别为 0.500 / 1.000，MAPE 分别为 44.41% / 12.39%。
主场景中，无约束 2D 与 30% 预算 2D 的计算预测分别为 380.33 / 308.21 ms，通信预测为 620.94 / 950.46 ms。预测总时间相差 257.14 ms，实测 Eager 仅相差 3.13 ms 且顺序相反。端到端计时含优化器和同步，无法将剩余误差定量分摊到计算、通信、重叠或融合。
E8 在 L=2048 时，标准编译的稳态吞吐提升 54.84%，冷启动首步相对稳态多耗时 203.83 s。L=1024 的两种官方编译配置均因通信重叠调度出现三处循环依赖而失败。动态切换第一阶段亦遇到两处循环依赖，回切缓存无实测值。
L=4096 的重分布需额外分配 4.64 GiB FP32 张量，当时 GPU 仅余 2.53 GiB。路线 2 跑通，20 步最大 Loss 差为 0，最终参数相对 L2 为 0.00040712。GPU 跨进程缓存探针记录 4 次命中、0 次未命中，首步额外停顿仍为 36.62 s，高于 5 s 门槛。
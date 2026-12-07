# Antigravity + GPT 跨 AI 协作指南（稳妥模式：先审代码再上卡）

这个文件夹是专门给**我（架构师，负责定计划、审代码、解疑难 Bug）**和 **GPT（执行官，负责连服务器写脚本跑实验）** 接力干活用的工作台。

采用**稳妥模式**后，你不需要看代码也不用自己转述报错，只需要做一件最简单的事：**像传令兵一样在两边复制发送下面这几句固定口令**。

---

## 四个文件各自干嘛的？

| 文件 | 谁来写 | 干什么用 |
| :--- | :--- | :--- |
| [00_CONTEXT.md](file:///e:/Auto%20Parallel%20Gemini/handoff/00_CONTEXT.md) | 我（架构师） | **项目速查卡**：记录项目进度、目录位置、踩过的坑、不准改的红线、先写后审规矩和红灯熔断规则。 |
| [01_CURRENT_TASK.md](file:///e:/Auto%20Parallel%20Gemini/handoff/01_CURRENT_TASK.md) | 我（架构师） | **本轮派活单**：指明要跑哪个任务书、岔路口判断条件、做到哪一步停手。 |
| [02_EXEC_REPORT.md](file:///e:/Auto%20Parallel%20Gemini/handoff/02_EXEC_REPORT.md) | GPT（执行官） | **交差 / 送审 / 求救单**：GPT 写好脚本送审（`READY_FOR_REVIEW`）、半路卡住（`BLOCKED`）或全部跑完（`DONE`），都会把结果写在这里。 |
| [03_ARCHITECT_REPLY.md](file:///e:/Auto%20Parallel%20Gemini/handoff/03_ARCHITECT_REPLY.md) | 我（架构师） | **放行 / 修改 / 救火单**：我审完代码后在这里写“放行开跑（`APPROVED_TO_RUN`）”或“哪里要改（`CHANGES_REQUESTED` / `PATCH_READY`）”。 |

---

## 你人的操作步骤（4 步走，全程傻瓜式传话）

1. **第 1 步｜让 GPT 探路 + 写脚本（先别上卡跑）**
   - 把下面的 **【口令 1：开工写脚本】** 发给 GPT。
   - GPT 会先检查服务器环境，把实验脚本写好并同步回本地 `remote_backup/`，然后在 `02_EXEC_REPORT.md` 里标记 `READY_FOR_REVIEW` 停下来。
2. **第 2 步｜叫我审代码**
   - 直接对我说：
     > `GPT 把脚本写好了，请审一下 handoff/02_EXEC_REPORT.md 和 remote_backup/ 里的脚本，决定是否放行`
   - 我会逐行核对同步点、缓存清理、随机种子、策略构造等关键口径，把结果写进 `03_ARCHITECT_REPLY.md`。
3. **第 3 步｜放行开跑（或按意见改完再跑）**
   - 把下面的 **【口令 2：按架构师意见执行】** 发给 GPT。
   - 如果我写了“放行”，GPT 就会上 4 卡跑实验；如果我写了“先改几行”，GPT 会改完再送审或直接跑（按我写的指示走）。
   - *（补充插曲：如果 GPT 跑实验半路触发红灯卡住，写出了 `BLOCKED`，你只需要对我说：`GPT 卡住了，请看 handoff/02_EXEC_REPORT.md 并更新 03_ARCHITECT_REPLY.md`。等我改好 `03`，你再把【口令 2】发给 GPT 即可。）*
4. **第 4 步｜连代码带数据一起验收**
   - GPT 跑完所有实验、把最终实际跑过的脚本和 JSON/日志/图都同步回本地，并在 `02_EXEC_REPORT.md` 标成 `DONE` 后，对我说：
     > `GPT 跑完了，请连代码带数据一起验收 handoff/02_EXEC_REPORT.md，确认没问题后更新日志并安排下一轮`

---

## 复制即用的固定口令（你一共只需要这两句发给 GPT）

### 口令 1：开工探路 + 写脚本（每次新任务开始时发给 GPT）

```text
请严格按顺序先阅读工作区里的以下 4 个文件，再开始任何操作：
1. handoff/00_CONTEXT.md（项目全局上下文、稳妥模式两阶段规矩、避坑红线、以及分级熔断规则）
2. handoff/01_CURRENT_TASK.md（本次任务范围与 Gate 0 / Gate 1 停止条件）
3. 01_CURRENT_TASK.md 中指定的完整任务规范书（当前为 task_loki_stage1_audit_and_compile_for_gpt.md）
4. handoff/03_ARCHITECT_REPLY.md（检查架构师是否有最新裁决）

本轮是【Phase A（探路与脚本送审）】：
- 请先完成远端环境与单位前置核对，编写实验脚本并同步回本地 remote_backup/，做完语法检查。
- 严禁未经放行直接上 4 卡跑全量实验！
- 完成后将前置核对结果、自查项和待审脚本路径写入 handoff/02_EXEC_REPORT.md，状态标为 STATUS: READY_FOR_REVIEW 并立即停止，等待架构师审查放行。
- 途中若触发 00_CONTEXT.md 或 01_CURRENT_TASK.md 的红灯熔断条件，严禁擅自魔改，立刻停手并标为 STATUS: BLOCKED。
```

### 口令 2：按架构师意见执行（放行开跑 / 修改脚本 / 排障续跑，通用这一句）

```text
架构师已完成审查或诊断，请先读取 handoff/03_ARCHITECT_REPLY.md（以及如有更新的 handoff/01_CURRENT_TASK.md）。
请严格按照 03_ARCHITECT_REPLY.md 中的 STATUS 与指示执行（若为 APPROVED_TO_RUN 则开始 Phase B 全量实验；若为 CHANGES_REQUESTED 或 PATCH_READY 则严格按补丁修改后按指示继续）。
铁律：
- 严禁偏离指示或自行加戏；
- 实验结束后必须把最终实际执行过的 .py 脚本同步回本地 remote_backup/，把 JSON、日志与图表同步回 experiment_results/；
- 若途中触发红灯熔断，立刻停手把完整报错写入 handoff/02_EXEC_REPORT.md（STATUS: BLOCKED）；顺利完成则写入完整数据与 3 张汇总表（STATUS: DONE）。
```

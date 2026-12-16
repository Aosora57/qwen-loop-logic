# 循环注意力实验

**当前阶段 · V4 隐空间信息的解码和利用**　[预设方案](latent_utilization_plan.md) · [实验报告](latent_utilization_results.md) · [运行记录](../attention_progress.md#v4-progress) · [复现](runbook.md#v4-reproduce)

先看[冻结特征](latent_features.py)和[线性探针](latent_probe.py)比较同模型内部的信息。再看[交换回放](latent_swap.py)及[共同等长子集](latent_swap_subset.py)检验因果影响。端到端实验分为[结构](latent_util_model.py)、[训练与评测](latent_util_train.py)、[配对统计](latent_util_report.py)和[辅助监督机制诊断](latent_util_mechanism.py)。

本轮限卡调度在[运行入口](latent_util_dispatch.py)。[文本位置探针](latent_text_probe.py)与[同供体交换](latent_aux_swap.py)复核辅助监督。另见[严格瓶颈](latent_bottleneck_replay.py)、[保留原文的早晚对照](latent_route_control.py)、[末行读取干预](latent_last_route.py)、[前七行交换](latent_last_swap.py)、[跨模型错误集合](latent_error_overlap.py)和[同卡复测](latent_util_timing.py)。

V4-2B 单独设有[条件复验入口](latent_util_repeat.py)和[跨种子配对报告](latent_repeat_report.py)。在[冻结复验](latent_repeat_swap.py)中固定第 19 层后的交换。通过[供体特异性检查](latent_swap_specificity.py)判断答案是否更倾向于供体标签。

**前期 · V3 隐式推理位置**　[文献及方案](latent_token_plan.md) · [实验报告](latent_token_results.md) · [运行记录](../attention_progress.md#v3-progress) · [复现](runbook.md#v3-reproduce)

先读[输入与共享循环实现](latent_token_model.py)，再看[真实模型验收](latent_preflight.py)、[训练与严格重载](latent_token_train.py)、[同题配对比较](latent_token_report.py)和[状态与注意力干预](latent_token_diagnostics.py)。[同卡计时](latent_token_timing.py)比较新增位置的开销。[独立学习率探针](latent_lr_probe.py)和[配对复核](latent_lr_report.py)检验输入向量的实际更新。原有外挂 latent.py 不参与本阶段。

**前期 · 前段短循环验证**　[U 方案](short_loop_validation_plan.md) · [留出协议](short_loop_holdout.md) · [实验报告](short_loop_validation_results.md) · [运行记录](../attention_progress.md#u-progress) · [复现](runbook.md#u-reproduction)

U0 锁定 T1C 和 B0 的配置，在[五种子开发集](validation_report.py)和[未用逻辑题](unseen_logic.py)做配对比较。U1 对齐[训练算量](compute_train.py)，另列[单种子核算](compute_report.py)与[等算量单遍三种子复核](compute_replication.py)。U2 观察[模型内部状态](loop_observe.py)、[梯度方向](gradient_probe.py)与逐题转移。[轮次与预算回放](loop_replay.py)核对原 K1/K2/K3 分数，U4 [专门训练实现](branch_train.py)保留待用。U5 的[按题干交叉拟合](budget_routing.py)与[低分差计时](gap_timing.py)都计入了完整 K1 和选中题的独立 K3。

**前期 · 单遍能力保持与循环增量**　[T0–T4 方案](baseline_preservation_plan.md) · [逐题分析与实验报告](baseline_preservation_results.md) · [复现](runbook.md#t-reproduction) · [进度](../attention_progress.md#preservation-progress) · [结论](findings.md)

T 阶段的主参照是独立单遍 B0。先看[逐题分解](baseline_audit.py)和[错误重叠与特征](baseline_features.py)，再看[短窗口二维消融](short_joint_report.py)、[保留首步回放](first_pass_replay.py)、[从单遍继续训练](preserve_train.py)、[冻结主干残差](residual_preserve.py)与[同卡计时](preservation_timing.py)。三种子 T1C 在同一开发集多答对 57 题次，后续复验见 U0。

**前期 · 轮次分工与条件式纠错**　[S1–S6 方案](specialization_plan.md) · [实验报告](specialization_results.md) · [进度](../attention_progress.md#linux-progress) · [结论](findings.md)

**前期 · 选项判别与循环计算**　[新方案与 13 篇原文对照](decision_plan.md) · [研究结论](findings.md) · [实时记录](../attention_progress.md#linux-progress)。R0 诊断现有权重。R1 对比选项评分头。R2 隔离候选分支。R3 改变监督目标。R4 对照循环更新方法。以下 A–D 矩阵是历史架构实验。

让模型先按原顺序读题，再让题干位置看到后面的问句和选项，能否提高答题准确率？主比较 **E3 − E0** 比较两种分别训练的循环模型。主评测都运行三轮，E3 后两轮使用双向注意力，E0 始终使用因果注意力。

## 从哪里读起

| 需要了解的内容 | 对应文档 |
| --- | --- |
| 哪些判断有证据支持、哪些还需复验 | [研究结论与逐题配对结果](findings.md) |
| 当前阶段、运行记录、故障与下一步 | [实验进度](../attention_progress.md)是唯一实时记录，交接时在此更新 |
| 假设、实验顺序、验收与统计标准 | [实验方案](../attention_experiment_plan.md) |
| 如何修复并检验门控精度 | [门控复验计划](gate_precision_plan.md) · [冻结权重诊断](probe_precision.py) · [同权重干预](intervene.py) |
| Linux 环境、启动与复核 | [服务器操作指南](runbook.md) · [阶段 A 脚本](run_stage_a.sh) · [试运行核查](verify_pilot.py) |
| 新会话如何接手 | [交接提示词](../attention_continuation_prompt.md) |
| 阻尼循环的设计与历史结果 | [架构说明](../architecture.md) · [LoopLab 报告](../README.md) |

服务器使用仓库根目录的 `.venv`。通过 [run_on_card.py](../../RecurStudy/run_on_card.py) 的第一个参数指定本机实际存在的物理 GPU 编号。当前 S 阶段只分配**物理 GPU 1、2、3**，各卡同一时间一个实验。

同一批次每个实验组和种子只交给一个训练进程，所有 dev 评测统一在卡 2 上执行。[阶段 A 脚本](run_stage_a.sh)通过 `--gpu` 选择一张卡串行运行全批次，默认卡 2。双卡分工见[操作指南](runbook.md)，先核对队列，避免重复启动。

## 实验矩阵

路径从左到右表示第 10–19 层各轮的注意力方向。C 只能读取当前位置及之前的内容，B 可以读取全部有效输入。前后两段始终使用因果注意力。表中列出主评测预算，单遍 K=1，循环 K=3。

| 阶段 | 编号 | 路径 | 额外机制 | 直接对照与问题 |
| --- | --- | --- | --- | --- |
| A | B0 | C | 无 | 独立训练的单遍基线 |
| A | E0 | C C C | 无 | 与 B0 比较全因果循环方案 |
| A | E1 | B | 无 | 与 B0 比较单遍改用双向的效果 |
| A | E2 | B B B | 无 | 与 E1 比较双向循环和双向单遍两套方案，与 E0 比较全程双向的效果 |
| A | E3 | C B B | 无 | 与 E0 比较后两轮改用双向的效果，与 E2 比较保留首轮因果的效果 |
| B | E4 | C C C | 轮次与预算编码 | 与 E0 比较显式编码的效果 |
| B | E5 | C B B | 轮次与预算编码 | 与 E3 比较显式编码的效果，与 E4 比较注意力方向 |
| C | E6 | C C C | 轮次头门控 | 与 E0 比较门控的效果 |
| C | E7 | C B B | 编码与头门控 | 与 E5 比较加入门控后的变化 |

阶段 D 用种子 42、43、44 复验 B0、E0、E3，按方案补充入选的探索路线及其对照。矩阵描述实验设计，完成情况见[实验进度](../attention_progress.md)。

## 代码与文件位置

R 阶段从[选项读出](decision.py)、[树形掩码](tree.py)、[训练和重载](decision_train.py)及[独立统计](decision_report.py)开始。训练和重载都传 `--deterministic`。正式成绩只来自原序 dev，排列实验在独立运行目录执行。详见[运行示例](decision_plan.md#复现入口)。

| 要复核的现象 | 分析入口 | 本地目录（相对 `.local/attention/`） |
|---|---|---|
| B0 跨批差异、正确项排名与两种分差 | [旧结果审计](rank_audit.py) | `rank01/` |
| 同一条轨迹的表示变化与中点积分 | [冻结轨迹回放](trajectory.py) | `trace01/<arm>/s42/` |
| 新模型的独立重载、配对区间和置信度 | [报告复核](verify_decision.py) · [错误分解](decision_errors.py) | `decision01/reports/<tag>/` |
| 调换选项顺序时答案能否保持一致 | [四序回放](permutation.py) · [四序报告](permutation_report.py) | `perm01/` 为历史对照，`permdecision01/` 为新模型 |
| 树形分支仍发生换答的原因 | [冻结权重精度回放](tree_precision.py) | `treeprec01/<arm>/s42/` |
| 冻结单遍权重的动量和位置搜索 | [窗口回放](frozen_sweep.py) · [多种子复核](frozen_report.py) | `frozen01/B0/s<seed>/` |
| 概率改善是否可由温度调整解释 | [题干分组五折交叉拟合](frozen_calibration.py) | `frozen01/reports/` 与 `decision01/reports/<tag>/temperature.md` |

单次实验的指标以各自的独立报告为准。跨批次只比较协议和机制现象。源码和报告复核记录分别保存在 `decision01/repro/`、`decision01/logs/`。

实现保留在 `QwenLogic/LoopLab/`。从[掩码](../attention_masks.py)和[模型](../attention_model.py)核对各轮路径，从[验收测试](../test_attention.py)查看预期行为。[训练](../attention_train.py)、[评测](../attention_eval.py)和[统计报告](../attention_report.py)分别负责选权重、按预算计分和配对分析。

新实验默认写入仓库根目录下的 `.local/attention/<run_id>/`，该目录由 Git 忽略。以下路径相对于这次实验的目录。

| 路径 | 用途 |
| --- | --- |
| `<arm>/s<seed>/config.json` | 核对实验编号、种子与预算顺序，例如 `E3/s42/config.json` |
| `<arm>/s<seed>/train.json`、`best.pt` | 查看训练记录与开发集选出的权重 |
| `<arm>/s<seed>/<split>.npz`、`eval_<split>.json` | 按划分查看题号、标签、四选项分数和评测开销 |
| `report.md`、`summary.json`、`predictions.csv` | 阅读汇总报告、提取统计量、逐题复核 |

门控复验还保存 `<arm>/s<seed>/interventions.json`。P2 表示共享十层的逐头乘法和输出投影在局部使用 FP32，对照 E0、E5 固定为 1，E6、E7 学习门值。原批次 `pilot01` 使用 P0，避免跨精度直接相减。

汇总文件名不含划分名，再次汇总用 `attention_report.py --output-dir` 指定尚不存在的新目录。LoopLab 下的[历史分数](../runs/)、[历史汇总](../summary.json)和[历史预测](../predictions.csv)保留原位。

## 如何解读报告

1. **核对比较条件。** 确认划分、种子和预算，按[评测索引](../data/eval_index.csv)核对题号顺序与标签。阻尼系数 1/K 随总预算变化。每个 K 独立计算，四轮运行的第三轮不能代替 K=3。
2. **区分比较对象。**
   - **E3 − E0** 比较相同训练预算分布下的两种注意力策略。两组各自训练并选择权重，差值包含训练和推理两个阶段的影响。
   - **E2 − E1、E0 − B0、E3 − B0** 比较循环与独立单遍的整体表现。循环组训练时每批均匀采样 K=1 至 4，以开发集 K=3 选权重。单遍组训练和选权重都只执行 K=1。差值同时反映训练预算分布、选权重条件和推理路径的差异。
   - **E3 自身的 K3 − K1** 固定权重，比较 C B B 与 C。增加两轮计算的同时，题干位置能读到后文，阻尼系数也从 1 变为 1/3。不能把差值单独归因于增加计算量。
3. **查看逐题变化。** 同一种子下，改对数减去改错数就是净增答对题数。答案改变率还包含从一个错误选项换到另一个错误选项的情况。准确率越高越好，NLL 和 Brier 分数越低越好。
4. **判断证据强度。** 单种子开发集用于筛选。复验时同时看每个种子的差值和按题干分组的配对 95% 区间。该区间反映题干抽样波动，训练随机性仍需结合各个种子判断。按[实验方案](../attention_experiment_plan.md)第 8 节判断是否达到替换单遍模型的标准，并列出推理延迟和峰值显存。

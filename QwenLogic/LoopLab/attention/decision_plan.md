# R 阶段 · 选项判别与循环计算

本阶段使用 Qwen3-0.6B 中文四选一任务。先判断改进发生在候选排序、概率质量、顺序鲁棒性还是计算成本，再决定是否复验。目标是在 dev 上稳定超过 65%，进一步探索 66%–68%。已有 E6/E7 实现、权重和结论保留，暂停追加。最新任务见[进度](../attention_progress.md#linux-progress)，结果见[研究结论](findings.md)。

## 证据与实验顺序

| 编号 | 主问题 | 实验与直接对照 |
|---|---|---|
| P0 | 相同 B0 为何出现近 1 pp 差异 | 复核历史数据、权重、配方、选轮、独立评测，再固定种子做同卡和跨卡 32 步重复 |
| R0.1 | 变化集中在哪个排名 | [排名分析](rank_audit.py)按批次、模型、预算、种子报告前 1–3、MRR、正解排名、两种分差、校准和正反向转移 |
| R0.2 | 同一条轨迹的第三轮是否还在改答案 | [轨迹回放](trajectory.py)固定 K3，同一后置层读出入口和三轮终点。全 dev 测隐状态、逐层残差，前 16 题重算注意力熵和片段交互 |
| R0.3 | 换选项位置后能否坚持同一内容 | [排列诊断](permutation.py)将 ABCD、BCDA、CDAB、DABC 映回原选项，报告六对翻转、任一翻转、四序平均、最差单序、四序全对和位置偏好。不投票 |
| R4-A | 额外计算能否用于更准的积分 | 同一 E0 比较四次共享块调用的 Euler 和两步等步长 Midpoint。无训练，固定 K4 |
| R1A / R1B | 用语义匹配替代字母分数是否提高准确率 | [评分头](decision.py)从最终决策位置和四个选项末位取向量。共享无偏 Q、K 投影到 256 维。A 用点积除以 16，B 用余弦乘以正温度系数，初值 10、上限 100。观测与 B0 同提示下的效果 |
| R3A | 能否减少前两名反向换错 | B0 原损失加 0.1 × softplus(最大错误分数 − 正解分数) |
| R2A / R2B | 同一字母头下隔离与位置重置分别做了什么 | [全层树形掩码](tree.py)贯穿 28 层，同一前缀、候选内因果、选项互不可见，决策后缀读取所有候选。A 只换掩码，B 再重置各选项的 RoPE 起点，均保留 A–D，不能保证排列等变 |
| R3B | 同一步同时监督两种预算是否更好 | E0 每批抽一个预算。R3B 每次独立执行 K1、K3，损失各半、梯度相加，裁剪和更新各一次。额外算量用含填充的层 token 计，不宣称等算力 |
| R1C | 字母先验与语义匹配能否互补 | 字母分数加可学习系数乘 R1A 分数，初值 0.1。端到端联合训练，区别于冻结底座的外挂模型 |
| 循环对照 | 区分评分头收益与循环收益 | 后缀 L 表示同头全因果循环。比较新单遍对 B0、新循环对 E0、新循环对同头单遍。K3 与独立 K1 另报 |
| R2C / R2D | 选项判别能否摆脱字母顺序并从循环受益 | 中性提示、相同候选分隔符、逐段独立分词、分支隔离、起点重置、共享候选评分。C 单遍、D 循环，点积用 R2C/R2D，余弦用 R2CC/R2DC。该组合改变了提示与读出，不能单独归因于掩码 |

## 协议与资源分配

- 新批次 `decision01` 从同一基座全量微调，使用确定性算法和 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。单遍基线 B0 与循环基线 E0 均在此协议下重训。原 P0 字母路径不做门控投影，三个分段为 9 / 10 / 9 层，阻尼 1/K。
- train 12,126 题、dev 1,562 题。固定原题单、种子、批次顺序、每轮 267 次更新、3 epoch。BF16 主干、FP32 主参数和读出，AdamW 峰值 1e-5，预热 6% 后余弦衰减，基础损失 CE + 0.5 Brier。R2C 中性提示仍按原提示长度分组，各组实际层 token 单列。
- 所有实验都以原始 dev 顺序计正式成绩。按正确数多、NLL 低、epoch 早依次选权重。单遍用 K1，循环用 K3，独立计算各 K。每个预算都从入口重新运行，固定 K 下的中间读出仅用于诊断。未用 test 选择模型。
- 机制检查和探索使用单种子 42。相对匹配基线提升至少 1 pp 优先复验，0.5–1 pp 排入候选。不足 0.5 pp 时需看 NLL、Brier、顺序鲁棒性和成本。负收益且无机制优势时停止当前配方。候选将直接对照一并扩至 42、43、44，必要时最终确认用 3–5 个种子。阈值用于分配计算资源。报告按题干分组的配对区间，单种子只作筛选。
- 仅物理卡 1、2、3 可用，独立 dev 计时统一卡 2，每张卡一次一项任务。32 GiB 采用微批系数 1.0。所有新输出在仓库根目录 `.local/attention/<run_id>/<arm>/s<seed>/`，汇总分别写入未使用过的报告目录。

## 论文依据与本项目的变化

以下编号对应用户补充的原文清单。论文结论只用来提出假设。只有本仓库的配对实验用于判断本任务是否获益。

| 原文与定位 | 借鉴内容 | 本项目的处理 |
|---|---|---|
| [1 RELOAD](https://arxiv.org/pdf/2611.07736) §3、§4.5、附录 E 表 17 | 中间块阻尼、候选末端与决策向量、训练同时监督四个独立终点、等调用数积分 | 单独消融读出、掩码与监督。先测 K1+K3。中点按本项目指定的两个 1/2 步，论文选出的两步为 1/3、2/3，二者不同 |
| [2 Small Heads, Strong Decisions](https://arxiv.org/pdf/2611.15592) §3.3、§6.1–6.2、附录 A/E | 末位池化、256 维投影和有上界的缩放 | 改用决策末位与标准单位余弦，沿用本项目全参数微调，不复刻多字段 JSON 与 LoRA 配方 |
| [3 Reducing Order Sensitivity](https://arxiv.org/pdf/2611.31174) §2、§4、附录 D | 候选树形路径、按内容比较排列、逐题最坏情形 | 四个循环排列上的全对率与四个总体正确率中的最小值分别报告，前者仍可能高估全 24 序的全对率 |
| [4 Removing Position Bias](https://arxiv.org/pdf/2612.17970) §3–5、表 16 | 需要隔离所有能从兄弟选项传递信息的路径 | Qwen3-0.6B 是自注意力主干，不移植混合架构的卷积或递归状态内核，逐层检验注意力和 RoPE |
| [5 Candidate-Independent Block-Causal Attention](https://arxiv.org/pdf/2610.01601) 掩码定义及图 4 | 分开消融候选隔离和位置重置 | 起点设在公共前缀后，原字母组与中性提示组分开报告 |
| [6 How to Loop Your Transformer](https://arxiv.org/pdf/2610.40325#page=5) §3.3、附录 F | 专属低秩偏移与循环块位置 | R4C 每轮秩 4，对照共享同总参数的适配器，同时单列有效计算量 |
| [7 ARLoop](https://arxiv.org/pdf/2611.05234) 图 2、深度窗口消融 | 分块残差源和短历史注意力 | 保留 R4-D，短窗口复用同位置历史，区别于全层跨深度预训练 |
| [8 LoopFormer](https://arxiv.org/pdf/2602.11451) §3、算法 1 | 时间与步长条件、长轨迹停止梯度的捷径一致性 | 保留跨预算一致性。先分离联合监督本身，再讨论是否对齐决策状态或输出，避免混淆中间轮监督 |
| [9 Closing the Loop](https://arxiv.org/pdf/2610.00673) 附录 F.2 | 原始嵌入与上轮状态混合、平滑退出监督 | 若验证输入锚定，改为共享块入口与上轮的混合，不直接沿用全解码器的混合系数 |
| [10 Learning from Recurrence](https://arxiv.org/pdf/2611.33468) §2.3、图 2 | 深循环行为写回共享计算 | 保留 R3-D。四选项软标签蒸馏是本项目的改写，区别于原文用完整生成序列监督 |
| [11 Training-Free Looped Transformers](https://arxiv.org/pdf/2605.23872) 积分方法表、附录 E | Heavy-ball、阻尼、循环区间与块长 | 保留免训练动量和位置搜索。优先固定调用数与块长比较位置，再列不同块长计算成本 |
| [12 What Makes Recurrence Effective?](https://arxiv.org/pdf/2609.36636) 图 2、图 5、附录 D | 独立层分配、历史注入、角距离和相对更新 | 固定 K 逐轮观测相对更新与状态余弦，高余弦本身不能证明过平滑 |
| [13 RecurTrace](https://arxiv.org/pdf/2609.03379) 图 2 与记忆、停止消融 | 同 token 跨轮记忆、按输入停止 | 若研究停止，先测多算一步的改对与改错，再决定是否训练独立停止器 |

R1C 端到端残差、R3A 排序项、R3B 两预算缩减、R2 的字母与中性提示拆解是本项目的具体实验设计，不主张这些通用机制为首次提出。R3C 同轨迹中间监督、R4-B 自适应步长也留在候选列表。未运行的组合不视为失败。

### 后续候选的可归因对照（尚未实测）

- **跨预算一致性与蒸馏分开。** [LoopFormer 第 3 节与算法 1](https://arxiv.org/pdf/2602.11451#page=6)的文字写到对齐 logits，算法中使用停止梯度的长轨迹终点隐藏状态。本项目拟以独立 K1、K3 共同监督的 R3B 为对照，另加归一化后决策位置隐藏向量的均方差，只让短路径接收这一项的梯度。若改用四项分布的 KL 散度，另列为 R3D。两组都评测浅预算错误与深预算损失。R3C 只从单条 K3 中间状态经同一后置段读出，需要计入额外九层的开销。上面三种目标不能共用一个实验编号。
- **重用过去的状态与引入新信息分开。** [ARLoop](https://arxiv.org/pdf/2611.05234)在残差源上做深度注意力，[Closing the Loop 附录 F.2](https://arxiv.org/pdf/2610.00673#page=25)把原始嵌入混回前态。若做 R4D，先以共享块入口和最近两轮为源，比较固定混合与学习权重，再与只使用当前态的 E0 比较。先看第三轮净改对是否增加，避免把减少换答误判为增加推理能力。

## 复现入口

从仓库根目录开始。下例展示单项任务，复跑须改用新的编号。各组调度、真实参数与日志见[进度](../attention_progress.md#linux-progress)。

```bash
export PATH="$PWD/.venv/bin:$PATH"
cd QwenLogic/LoopLab
export PYTHONPATH="../RecurStudy:..:../DepthStudy"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
card() { python -Bu ../RecurStudy/run_on_card.py "$@"; }
python -B attention/rank_audit.py --run-id rank02
card 2 attention/trajectory.py --source-run pilot01 --arm E0 --seed 42 --run-id trace02
card 3 attention/permutation.py --source-run pilot01 --arm B0 --seed 42 --run-id perm02
card 2 attention_train.py --preflight --run-id decisioncheck02
args=(--seed 42 --micro-scale 1 --deterministic)
card 3 attention/decision_train.py --run-id decisionsmoke02 --arm R1A "${args[@]}" --smoke
card 3 attention/decision_train.py --run-id decision02 --arm R1A "${args[@]}"
card 2 attention/decision_train.py --run-id decision02 --arm R1A "${args[@]}" --eval
# 另按相同协议完成 B0 后比较
python -B attention/decision_report.py --run-id decision02 --arms B0 R1A --seeds 42 --output-dir ../../.local/attention/decision02/reports/pointer
python -B attention/verify_decision.py --run-id decision02 --tag pointer
python -B attention/decision_errors.py --run-id decision02 --tag pointer
card 2 attention/permutation.py --source-run decision02 --run-id permdecision02 --arm B0 --seed 42
card 3 attention/permutation.py --source-run decision02 --run-id permdecision02 --arm R1A --seed 42
python -B attention/permutation_report.py --source-run decision02 --run-id permdecision02 --arms B0 R1A --seed 42
card 2 attention/frozen_sweep.py --source-run decision02 --run-id frozen02 --seed 42
python -B attention/frozen_report.py --source-run decision02 --run-id frozen02 --seeds 42
python -B attention/frozen_calibration.py --source-run decision02 --run-id frozen02 --seeds 42
python -B attention/frozen_calibration.py --source-run decision02 --decision-tag pointer
# 另行完成 R2C 或 R2D 的训练、重载和四序回放后，如有翻转再做精度诊断
card 3 attention/tree_precision.py --source-run decision02 --perm-run permdecision02 --run-id treeprec02 --arm R2C --seed 42
```

[独立复核](verify_decision.py)和[冻结结果汇总](frozen_report.py)会核对本服务器计时卡的 UUID。迁移时先查验物理设备，再为新批次配置对应的 UUID，勿用新的设备标识重写历史结果。训练、评测和原始报告都需要新路径。复核、错误分解、四序和冻结汇总只写标准输出。

事后诊断用[五折温度校准](frozen_calibration.py)。同题干只进一折，每种子、每个方法均在其余四折用 NLL 拟合单个正温度。只为分析概率质量，不改预测、不参与权重选择。现有 dev 已选过权重，不把这些指标当作独立泛化成绩。

## 固定复验规则

1. R3A 不改 λ 或选轮规则。种子 42 显示选中权重的概率质量明显改善，第 2 轮可能较早达到较高准确率。追加 43、44 与 B0 配对。按选择权重后的结果作主比较，逐轮差值为辅助分析。只把 43、44 当作对第 2 轮假设的新观察。不得拿 B0 第 2 轮代替独立按规则选出的基线。
2. 复用同批三个 B0 检查点。六个窗口采用零起始闭区间，短块为 [6,9]、[12,15]、[18,21]，长块为 [3,12]、[9,18]、[15,24]。冻结权重后整块调用两次。每次先以 0.5 为步长更新，再加 β 倍的前一步位移，初始位移为零。β 为 0 或 0.5。报告全部窗口各自相对单遍和同窗动量相对 Euler 的差。种子 42 已用于观察模式，后续检验动量收益方向和后段十层的 NLL、Brier。没有为 12 个探索项校正多重比较。
3. R3B 对 E0 的主比较用 K3，保留其余预算的逐题数据。即使其他 K 的观察值更高也不替换主预算。R2C 与 R2D 采用不依赖字母的点积头，分别与 R1A、R1AL 做同头对照。R1C 是三种新单遍读出中得分最高者，另补 R1CL。两套循环都要对 E0 和同头单遍分别比较。

## 双卡续验的预设比较

本节为中途方案。仅第 1 条 R3B 复验保留。第 2、3 条未进行 GPU 训练，已由 [S 阶段计划](specialization_plan.md)替代。

本轮只使用物理卡 2 和 3，每卡至多一个实验，独立原序开发集计时统一在卡 2。当前批次沿用相同 1.0 微批系数与确定性设置。

1. **R3B 复验。** 复用 `decision01` 的种子 42 和 B0 三种子结果，追加 E0、R3B 的种子 43 和 44。比较 K3 时同时衡量 R3B − E0、R3B − B0。另看 K1、各自 K3 − K1 和同轮次概率指标。如果 K1 已改善，K3 相对 K1 的增量却变小，就不能把总体改善完全归因于额外的循环。
2. **R2CC 稳健性。** 在 R2C 同一中性树形输入上把点积改为 256 维归一化余弦头，比较原序准确率和四序翻转。选择此项是为了检验 R2C 较高的 NLL 是否与投影向量模长有关。与 R1B 的差同时包含提示、分词和掩码变化。机制改写自 [Small Heads, Strong Decisions](https://arxiv.org/pdf/2611.15592#page=7)，继续使用决策和选项末位。先只做种子 42，不以换序投票提分。
3. **R4C 专属参数与容量分开。** [原文 §3.3](https://arxiv.org/pdf/2610.40325#page=5)中的 Loop LoRA 为每轮分配各自的低秩增量，使用单位缩放。本项目把它限于第 10–19 层的注意力输出投影，保留全参微调。每层 R4C 四个秩 4 分支，R4S 一个共享秩 16 分支，均增加 491,520 个参数。两组同用主干峰值学习率 1e-5、适配器 1e-4，保留 E0 采样与选轮。修正项在 FP32 中计算并加到原投影后再转回原精度。要求零输出初始化与 E0 一致。

主比较为 R4C − R4S，另对照 E0、B0 及各自 K3 − K1。每轮每个 token 的十层额外前向乘加分别为 122,880 和 491,520 次。两者参数总数相等，活跃秩、实际计算量与参数暴露次数不同。第四个专属分支只在 K4 接收本批梯度，堆叠张量的其他分支仍可能因 AdamW 历史动量和衰减更新。同一检查点做 K3 重复、关闭与专属分支反序干预。检查是否改变答案，以及按正常轮次放置能否改善答题。关闭后的结果不能代替独立训练的 E0。

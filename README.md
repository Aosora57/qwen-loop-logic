# Qwen3-0.6B 中文行测循环推理实验

第一次参与项目？请从[组员上手指南](TEAM_GUIDE.md)开始，跟着两道例题复核模型改对和改错的题数，并学习如何提交自己的分析。

对同一道中文逻辑题，让千问重复计算中间层，能多答对几题？我们让模型直接读取题干、问句和四个选项，比较独立单遍、共享权重循环、跨轮记忆与外挂修正模块。模型根据四个选项的分数作答，全程不手工转换逻辑表达式。

## 当前研究 · 模型如何利用隐式位置的信息

**V4 复验后保留前段四层短循环 T1-C。** V4-2B 让八个隐式位置中的最后一个直接用原语言模型头作答。种子 42 初筛只多答对 1 题。换入另一道题前七个位置的状态后，答案会明显偏向那道题的正确选项，因此只给这一组补跑了两个种子。

种子 43、44 的信息传递效应复现，但正常作答分别少答对 30 和 21 题。三种子开发集 K3，V4-2B 为 **64.04%**，T1-C 为 **65.11%**。配对差 −1.07 个百分点，95% 区间 [−2.36, +0.19]。暂缓扩大隐式位置实验。未用测试集或封存数据选型。

[研究方案](QwenLogic/LoopLab/attention/latent_utilization_plan.md) · [完整报告](QwenLogic/LoopLab/attention/latent_utilization_results.md) · [运行记录](QwenLogic/LoopLab/attention_progress.md#v4-progress) · [复现](QwenLogic/LoopLab/attention/runbook.md#v4-reproduce)

## 前期研究 · 额外的隐式位置能帮助推理吗？

在四个选项后、原聊天模板的结束标记前插入 8 个独立向量。它们与题面一同通过共享循环，最终仍按原来的四个字母分数答题。没有使用新数据、教师模型或显式推理链。

种子 42 的开发集初筛中，原短循环 T1-C 与添加向量的 V3-D 在 K3 分别答对 1,020、1,016 题，换用 K2 均答对 1,025 题。V3-D 的八个位置随输入和循环轮次改变，但把学到的八个向量恢复为初始值后，1,562 题中没有一道更换答案。现阶段保留 T1-C 为主候选。

[研究方案与文献](QwenLogic/LoopLab/attention/latent_token_plan.md) · [实验报告](QwenLogic/LoopLab/attention/latent_token_results.md) · [进度](QwenLogic/LoopLab/attention_progress.md#v3-progress) · [复现](QwenLogic/LoopLab/attention/runbook.md#v3-reproduce)

## U 阶段 · 前段四层短循环能否泛化？

锁定 T1C 的前段四层、K1/K3 联合监督和 K3 主预算后，新增的两个训练种子在开发集上分别多答对 24、33 题。五种子成绩和一次性外部验证如下，差值区间按题干配对重采样计算。

| 评测集 | 独立单遍 B0 | T1C 浅预算 | T1C 主预算 | 主预算相对 B0，百分点及 95% 区间 |
|---|---:|---:|---:|---:|
| 中文 LogiQA 开发集，1,562 题 | 63.57% | 64.43% | 65.03% | +1.46 [0.32, 2.55] |
| MTR-QA 项目内未用逻辑题，454 题 | 40.93% | 42.56% | 45.07% | +4.14 [1.81, 6.43] |

外部题来自 Wang Qiang 等的 [MTR-QA V1](https://doi.org/10.57760/sciencedb.23774)。还原历史划分后额外排重、过滤、去掉解析，保留 454 道题。此处独立限于项目内可核实的使用记录，不能排除预训练污染。评测只做一次。主预算相对浅预算的提升在外部逻辑题上为 2.51 个百分点，开发集上为 0.60 个百分点。后者的区间跨零。

**训练算量对照**　原版 T1C 训练每批都运行 K1 和 K3，训练层 token 约为 B0 的 2.29 倍。将单遍延长到近似相同计算量后，三种子 T1C 对延长单遍为 65.11% 对 64.00%，差值 +1.11 个百分点，95% 区间 [−0.34, 2.57]。三个种子方向相同，尚无法将准确率收益单独归因于循环结构。[同更新次数与同计算量对照](QwenLogic/LoopLab/attention/short_loop_validation_results.md#u1)

**推理成本**　同一份权重按 K2 计算，五种子开发集准确率为 65.12%。原三个种子的同卡批量计时为每题 2.111 毫秒，K3 为 2.375 毫秒，节省约 11%。K2 是成本候选，主验证仍采用锁定的 K3。[预算外推](QwenLogic/LoopLab/attention/short_loop_validation_results.md#u3)和[自适应路由](QwenLogic/LoopLab/attention/short_loop_validation_results.md#u5)均未显示继续增加复杂度的必要。

[研究计划](QwenLogic/LoopLab/attention/short_loop_validation_plan.md) · [独立数据与排重](QwenLogic/LoopLab/attention/short_loop_holdout.md) · [完整报告](QwenLogic/LoopLab/attention/short_loop_validation_results.md) · [运行记录](QwenLogic/LoopLab/attention_progress.md#u-progress) · [复现](QwenLogic/LoopLab/attention/runbook.md#u-reproduction)

## T 阶段 · 保留单遍判断后，循环还能多答对几题？

S6H 在三个种子的开发集上，从浅预算到深预算多答对 106 题次，但浅预算比独立单遍 B0 少答对 86 题次，最终只多 20 题次。逐题拆解后，106 中有 66 来自 B0 原先答对的题，40 来自 B0 原先答错的题，均为扣除改错后的净值。T 阶段分别检验缩短循环窗口、保持正确判断、从 B0 继续训练和保留完整第一步的影响。

**T 阶段结果**　前段四层普通联合训练 T1C 的 K3 在三个种子上分别比独立 B0 多答对 17、16、24 题。平均准确率 65.11%，B0 为 63.89%。差值的 95% 配对区间为 −0.19 至 +2.58 个百分点。保留 T1C 作为独立确认候选。加入条件保持后没有观察到稳定的额外收益。冻结主干可以严格保持单遍输出，第二次计算的独立贡献仍待核验。

[研究方案](QwenLogic/LoopLab/attention/baseline_preservation_plan.md) · [实验报告](QwenLogic/LoopLab/attention/baseline_preservation_results.md) · [最新进度](QwenLogic/LoopLab/attention_progress.md#preservation-progress) · [复现命令](QwenLogic/LoopLab/attention/runbook.md#t-reproduction) · [研究结论](QwenLogic/LoopLab/attention/findings.md)

## S 阶段 · 轮次分工与条件式纠错

同一组权重反复计算时，给每轮增加少量专属参数能否让模型多答对几题？浅层已经答对时，怎样减少深层改错，又保留真正的纠错能力？

**三种子复验已完成。** 在 1,562 道开发集题上，独立单遍 B0 平均 63.89%，条件保持 S4A 为 64.36%，前段四层动量 S6H 为 64.32%。相对 B0 的配对区间都包含零。专属 LoRA 没有显示稳定的轮次分工。S4A 比普通联合监督多改对 11 题次、少改错 11 题次，但浅层起点更低，最终只多答对 7 题次。保留 B0 和 E0，后续优先做独立数据验证。

| 阶段 | 如何判断 | 代码 |
| --- | --- | --- |
| R3B 复验 | 三个种子比较 K1/K3 联合监督、原共享循环 E0 和独立单遍 B0，同时核算训练成本 | [联合监督](QwenLogic/LoopLab/attention/decision_train.py) · [预算收益](QwenLogic/LoopLab/attention/budget_effect.py) |
| S1、S2 | 专属与共享 LoRA 增加同样多的参数。固定权重后再禁用、交换、平均各轮增量，观察答案和隐藏状态 | [轮次适配器](QwenLogic/LoopLab/attention/specialize.py) · [干预](QwenLogic/LoopLab/attention/specialize_train.py) · [机制分析](QwenLogic/LoopLab/attention/specialize_probe.py) |
| S3、S4 | 固定相同预算和监督成本，分别验证轨迹对齐、保留正确答案、将深轮纠错迁回浅轮 | [训练目标](QwenLogic/LoopLab/attention/transfer_train.py) · [配对报告](QwenLogic/LoopLab/attention/transfer_report.py) |
| S5、S6 | 独立检验树形模型的换序稳定性与准确率，以及前段四层动量循环 | [冻结教师与树形蒸馏](QwenLogic/LoopLab/attention/tree_distill.py) · [动量与位置对照](QwenLogic/LoopLab/attention/momentum_train.py) |

[完整实验报告](QwenLogic/LoopLab/attention/specialization_results.md) · [跨路线复核](QwenLogic/LoopLab/attention/specialization_overview.py) · [预设实验与论文依据](QwenLogic/LoopLab/attention/specialization_plan.md) · [实时进度](QwenLogic/LoopLab/attention_progress.md#linux-progress) · [结论与局限](QwenLogic/LoopLab/attention/findings.md) · [复现步骤](QwenLogic/LoopLab/attention/runbook.md)

## R 阶段 · 选项判别与循环计算

多算两轮，模型能否比独立训练的单遍模型答对更多题？新一轮用同一套确定性训练协议重训 B0 和 E0，在 1,562 道开发集题上先用种子 42 筛选。正式成绩只用原始选项顺序，四种排列用于诊断，不投票。

**本轮结论**　13 组的预定预算下，种子 42 仍以 B0 的 64.21% 最高。三种子复验中 B0 为 63.89%，加入排序损失后为 63.68%。新评分头和增加循环均未证明能稳定超过独立单遍，尚未达到 65%。

**换序稳定性有明显改善。** 排除 74 道可能因换序改变题意的题后，1,488 题中至少换过一次答案的比例，B0 为 39.52%，中性树形单遍 R2C 为 2.49%，中性树形三轮 R2D 为 1.61%。这两组原序全量准确率分别为 61.52%、61.91%。保留其稳健性研究价值，继续使用 B0 作为准确率基线。

| 路线 | 研究问题 | 代码与记录 |
| --- | --- | --- |
| R0 · 错误分析 | 正确选项原来排第几，换位和增加计算分别改变哪些答案 | [排名](QwenLogic/LoopLab/attention/rank_audit.py) · [轨迹](QwenLogic/LoopLab/attention/trajectory.py) · [排列](QwenLogic/LoopLab/attention/permutation.py) |
| R1 · 评分头 | 直接比较选项语义，或用它修正字母分数，能否改善排序 | [共享投影与残差读出](QwenLogic/LoopLab/attention/decision.py) |
| R2 · 树形注意力 | 全层隔离、位置重置与移除字母标记各自带来什么变化 | [分支掩码与位置编码](QwenLogic/LoopLab/attention/tree.py) |
| R3 · 训练目标 | 区分最强干扰项或同时监督两个计算预算，是否值得 | [训练与重载](QwenLogic/LoopLab/attention/decision_train.py) |
| R4 · 循环更新 | 固定共享块调用数时，积分方法、循环位置和块长有何影响 | [中点回放](QwenLogic/LoopLab/attention/trajectory.py) · [动量与位置对照](QwenLogic/LoopLab/attention/frozen_sweep.py) |

[方案与 13 篇论文对照](QwenLogic/LoopLab/attention/decision_plan.md) · [研究结论与局限](QwenLogic/LoopLab/attention/findings.md) · [最新进度与复现命令](QwenLogic/LoopLab/attention_progress.md#linux-progress) · [配对报告生成](QwenLogic/LoopLab/attention/decision_report.py)

## 前期研究 · 循环注意力

让模型先按顺序读题，再让题干位置看到后面的问句和选项，能否提高准确率？主比较 **E3 − E0** 固定三轮评测。E3 后两轮改用双向注意力，E0 三轮都用因果注意力。另看 **E3 − B0**，判断整套方案能否超过独立单遍。

| 从哪一层看 | 核心内容与入口 |
| --- | --- |
| 模型层 | Qwen3-0.6B 只在第 10–19 层改变注意力方向，循环时共享这十层权重。前后段始终因果。见[模型](QwenLogic/LoopLab/attention_model.py)与[掩码](QwenLogic/LoopLab/attention_masks.py) |
| 实验层 | [实验方案](QwenLogic/LoopLab/attention_experiment_plan.md)定义对照和验收标准。[实验矩阵](QwenLogic/LoopLab/attention/README.md)列出各组路径，[操作指南](QwenLogic/LoopLab/attention/runbook.md)说明如何训练、评测和复核 |
| 研究记录层 | [实验进度](QwenLogic/LoopLab/attention_progress.md)按时间记录运行与故障。[研究结论](QwenLogic/LoopLab/attention/findings.md)按问题汇总证据、限制与复验判断 |

**实验顺序**　A 用种子 42 在开发集筛选，B、C 做机制对照，D 做多种子复验。

| 阶段 | 分组与差异 |
| --- | --- |
| A · 注意力方向 | B0 因果单遍，E1 双向单遍。E0 全因果循环，E2 全双向循环，E3 首轮因果、后续双向 |
| B · 轮次与预算编码 | E4 在 E0 上加编码，E5 在 E3 上加编码 |
| C · 头门控 | E6 在 E0 上加门控，E7 在 E5 上加门控。修复后同一对照内均使用局部 FP32 输出投影 |
| D · 复验 | 用种子 42、43、44 复验 B0、E0、E3，并补齐入选探索组和直接对照 |

**注意力方向复验（pilot01，种子 42、43、44）**　B0 准确率最高（64.58%），平均每题 1.76 ms。E3 三轮为 63.85%，每题 3.09 ms，主比较 E3 − E0 为 −0.04 个百分点（95% 配对区间 −1.22 至 +1.16）。E3 在五组主预算中 NLL 和 Brier 最低。保留 B0 作为准确率基线。详见[研究结论](QwenLogic/LoopLab/attention/findings.md)和[双卡调度](QwenLogic/LoopLab/attention/dispatch.md)。

**门控精度修复**　旧批次 `pilot01` 中 E6、E7 的门值转成 BF16 后全部变成 1。新批次 `gatepilot01` 采用 P2，在第 10–19 层把逐头缩放和输出投影放到 FP32 计算，随后恢复 BF16。E0、E5 使用同精度投影并固定门值为 1。见[复验方案](QwenLogic/LoopLab/attention/gate_precision_plan.md)与[运行命令](QwenLogic/LoopLab/attention/runbook.md#gate-precision)。

**门控复验（gatepilot01）**　种子 42 的 E6 比 E0 少答对 19 题，止于筛选。E7 比 E5 多答对 2 题，扩展至 43、44 后分别少答对 13、7 题。三种子平均准确率为 B0 63.59%、E5 63.59%、E7 63.21%。E7 − E5 的 95% 配对区间为 [−1.52, +0.75] 个百分点。门控能改变答案，未见稳定准确率增益。B0 每题 1.77 ms，约为循环组的一半，继续保留 B0。两轮 B0 均独立重训，比较限于同一批次。详见[门控复验结论](QwenLogic/LoopLab/attention/findings.md)。

每批运行报告保存在本地 `.local/attention/<run_id>/report.md`，同目录的 `summary.json` 和 `predictions.csv` 用于复核。追加种子后单独汇总到该批次的 `reports/` 目录。[研究结论](QwenLogic/LoopLab/attention/findings.md)分别列出各批次的开发集证据。下方历史成绩来自其他实验的测试集，不能与本批开发集分数直接相减。

## 历史研究 · 阻尼循环与其他架构

**历史实验选出的复验候选是三步阻尼循环。** 在中文 LogiQA 2.0 的 1,594 道测试题上，独立全参单遍为 **62.32%**，三步为 **62.65%**。三个训练种子分别净少答对 6 题、多答对 2 题和 20 题。平均提升 0.33 个百分点，按题干分组的 95% 配对区间为 −0.74 至 +1.46 个百分点，尚未证实稳定增益。预先指定的四步为 62.23%，三步是查看结果后选出的复验候选。

[历史实验报告](QwenLogic/LoopLab/README.md) · [架构设计](QwenLogic/LoopLab/architecture.md) · [完整指标与消融](QwenLogic/LoopLab/tables.md) · [逐题预测](QwenLogic/LoopLab/predictions.csv) · [数据与复现](REPRODUCE.md)

## 在自己的电脑上核对结果

只需 Python 3.10 或更高版本。克隆后可以离线复核，无需显卡、千问权重或原始题库。

```bash
git clone https://github.com/ahzyang/qwen-loop-logic.git
cd qwen-loop-logic
python verify_results.py
```

脚本从 17,718 行预测中按题号和种子重新计数，校验各组准确率及三步相对两种对照的改对、改错题数。若要进一步读取原始选项分数、复核四个阶段及三步的配对区间，运行以下命令。

```bash
python -m pip install -r requirements.txt
python verify_results.py --full
```

## 试过哪些架构

每行比较同一阶段的单步对照和多步方案。数字是种子 42、43、44 在中文 LogiQA 测试集上的准确率均值。差值按百分点计。各阶段的训练参数和数据存在差异，跨行差值不能直接归因于循环。

| 实验方案 | 具体改动 | 单步对照 | 多步 | 差值 |
| --- | --- | ---: | ---: | ---: |
| [末三层 LoRA](QwenLogic/tail.py) | 混合首轮输出与入口状态，复用末三层 | 42.87% | 2 步 44.21% | +1.34 |
| [多层选项比较](QwenLogic/options.py) | 读取五层表示，重复比较题干与各选项 | 47.70% | 3 步 47.99% | +0.29 |
| [全层 LoRA](QwenLogic/DepthStudy/joint.py) | 在 28 层训练适配器，复用末三层 | 59.51% | 4 步 59.41% | −0.10 |
| [跨轮记忆](QwenLogic/RecurStudy/core.py) | 冻结相同 LoRA，第 12–14 层读取前几轮状态 | 59.51% | 4 步 55.83% | −3.68 |
| [全参阻尼循环](QwenLogic/LoopLab/inner.py) | 第 10–19 层运行 K 遍，每遍只采纳 1/K 的改变量 | 62.32% | **3 步 62.65%** | +0.33 |
| [独立答案头](QwenLogic/LoopLab/latent.py) | 直接用外挂模块的表示选答案 | 49.73% | 4 步 49.12% | −0.61 |
| [残差修正](QwenLogic/LoopLab/latent.py) | 保留千问原始分数，学习每个选项的修正量 | 62.00% | 4 步 62.17% | +0.17 |
| [预测误差反馈](QwenLogic/LoopLab/latent.py) | 用特征预测误差指导下一轮读取 | 61.94% | 4 步 62.07% | +0.13 |
| [选项反馈](QwenLogic/LoopLab/belief.py) | 结合各选项的概率与冲突信息更新查询 | 61.67% | 4 步 61.94% | +0.27 |

**哪个基线回答哪个问题？** 同一个阻尼模型只运行一步为 61.88%，改用三步提升 0.77 个百分点。与独立训练的全参单遍相比只高 0.33 个百分点。前者衡量同一模型增加计算的作用，后者衡量换用循环架构是否值得。按题分配步数的方案平均用 2.22 步，得分 61.96%。详见[追加分析](QwenLogic/LoopLab/posthoc.json)和[主结果](QwenLogic/LoopLab/summary.json)。

## 换一套题，结果如何

| 评测数据 | 题数 | 独立单遍 | 阻尼一步 | 阻尼三步 | 阻尼四步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 中文 LogiQA 测试集 | 1,594 | 62.32% | 61.88% | 62.65% | 62.23% |
| MTR-QA 新增逻辑题 | 1,024 | 43.95% | 44.92% | 44.43% | 44.30% |
| 国考逻辑判断 | 93 | 48.39% | 48.03% | 48.75% | 47.67% |
| MTR-QA 原抽样 | 1,536 | 44.29% | 42.88% | 43.73% | 44.40% |
| C-Eval 四科子集 | 97 | 41.24% | 45.36% | 44.67% | 42.96% |

国考样本只有 73 组题干。中文 LogiQA 的 62.65% 不能当作真实国考成绩。外挂模块使用额外的 5,120 道 MTR-QA 训练题，比较时应配对使用同样训练数据的单步模型。65% 是中文 LogiQA 上的挑战目标，尚未达到。

## 代码和数据从哪里读起

| 阶段 | 主要问题 | 报告与可复核记录 |
| --- | --- | --- |
| 01 初步实验 | 选项顺序和多层表示的影响 | [报告](QwenLogic/README.md) · [测试集预测](QwenLogic/results/test-answers.csv) · [融合结果](QwenLogic/results/aligned_summary.json) |
| 02 DepthStudy | LoRA 放在哪些层，末层循环何时停 | [报告](QwenLogic/DepthStudy/README.md) · [逐题对照](QwenLogic/DepthStudy/answers.csv) · [八步轨迹](QwenLogic/DepthStudy/joint_trajectories.csv) |
| 03 RecurStudy | 固定 LoRA 后加入跨轮记忆，全参训练成本如何 | [报告](QwenLogic/RecurStudy/README.md) · [配对统计](QwenLogic/RecurStudy/paired_summary.json) · [分数文件](QwenLogic/RecurStudy/runs) |
| 04 LoopLab | 内部阻尼、外挂预测误差与动态步数 | [报告](QwenLogic/LoopLab/README.md) · [实验约定](QwenLogic/LoopLab/plan.md) · [训练与分数文件](QwenLogic/LoopLab/runs) |

公开版保留训练和分析代码、题目编号、参考选项、逐步预测、分数数组和统计报告。原始题库、内嵌题目的网页、权重、缓存和服务器配置留在本地。数据来源、恢复顺序、训练环境和协作流程见[复现指南](REPRODUCE.md)。

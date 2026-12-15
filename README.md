# Qwen3-0.6B 中文行测循环推理实验

第一次参与项目？请从[组员上手指南](TEAM_GUIDE.md)开始，跟着两道例题复核模型改对和改错的题数，并学习如何提交自己的分析。

对同一道中文逻辑题，让千问重复计算中间层，能多答对几题？我们让模型直接读取题干、问句和四个选项，比较独立单遍、共享权重循环、跨轮记忆与外挂修正模块。模型根据四个选项的分数作答，全程不手工转换逻辑表达式。

## 当前研究 · 循环注意力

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

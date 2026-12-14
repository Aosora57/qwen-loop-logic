# 如何复核和重训

[结果](README.md) · [架构与依据](architecture.md) · [初始实验约定](plan.md) · [分析规则](analysis_plan.md) · [开发集诊断后增加的比较](extension.md)

## 离线复核

在仓库根目录执行 `cd QwenLogic/LoopLab`。离线复核只依赖 Python 3.10+ 和 NumPy，使用不含原文的 [eval_index.csv](data/eval_index.csv) 恢复分组。若已[准备原始数据](../../REPRODUCE.md)，运行 `python verify.py --raw` 可额外复查数据散列、排重和分组。逐题题号、标签、各模型答案和预估步数保存在 predictions.csv，原始四选一分数在 runs 的 NPZ 文件中。每份 NPZ 包括 ids、gold、logits，gold 为 0–3，答案按最后一维 argmax 读取。NPY 保存停止器预测或误差诊断信号。所有概率分数只在四个候选内归一化。

```bash
python verify.py --sha
```

在工作副本中可重建全部主统计、逐题预测与额外诊断。重算可能因环境而改变文本哈希。

```bash
python analyze.py
python diagnose.py
python posthoc.py
python tables.py
python verify.py
```

- `one` 是新训练的全参单遍，`full` 指上轮的全参底座。`d1` 至 `d4` 是同一阻尼训练模型的四种独立预算。`untrained` 是单遍训练模型直接使用阻尼四次，`undamped` 是四步模型去掉阻尼，两者只有开发集。
- `v1_1` 是独立答案头一步，`v1_4` 是其四步模型的第四步。文件名 `aux-v11`、`aux-v14` 分别对应这两种配置。其余模型遵循相同命名。`pc_4.1` 是四步训练模型的第一次，和 `pc_1` 的权重不同。`zero`、`rotate` 指 PC 推理时反馈清零或槽位错置。`open`、`latest` 指选项反馈版本固定初始概率或只保留最新槽。
- `adaptive` 与 `free` 是内部按题选择的预算，额外一步的成本分别为 0.01 或 0。`exit` 是 PC 模型动态退出，可直接选原底座（0 次）。所有动态策略基于已保存的完整输出离线计分，未测量线上节时。
- `summary.json` 里 `paired` 的 `fixed` 为将原本错的题改对的数量，`spoiled` 为改错数量。按 42、43、44 排列。`pp` 是前者相对后者的百分点差。`oracle` 是事后知道答案后任选一个正确出口的覆盖率，不可用于部署。
- `diagnostics.json` 中 inner 的变化表示不同总预算间的变化。外挂的变化表示同一轨迹内不同步骤的变化。`evidence_mse` 和 `update_rms` 分别是预测误差均方值和槽状态步间变化均方根。原训练集上的 PC 补充实验只有种子 42。

## 训练环境

原实验使用 RTX 5090。Python 3.10.20、torch 2.11.0+cu128、transformers 5.16.1、numpy 2.2.6。实验只在物理 2、6 上执行。主目录中的 `../RecurStudy/gpu_policy.py` 在初始化 CUDA 前将允许卡号解析为 UUID，对非法选择直接拒绝。可执行脚本另经 `../RecurStudy/run_on_card.py` 指定单卡。不要将进程内的逻辑编号当作服务器物理卡号。

下面按 Bash 编写，使用新的项目副本，重训会覆盖同目录的 runs。先按[复现指南](../../REPRODUCE.md)准备题库和上轮权重。仓库省略模型权重、路由器参数和逐词表征。重训依赖既有 `../model`（Qwen/Qwen3-0.6B 对话版）、`../cache/dev.pt` 和 `../RecurStudy/runs/full-s42.pt` 至 `full-s44.pt`。底座下载与上轮训练方式见 `../RecurStudy/reproduce.md`。若替换底座，还要更新配套参考分数。训练使用同一中文模板和 tokenizer。

```bash
PY=python
export PYTHONPATH=../RecurStudy:..:../DepthStudy TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export LOOP_TEMP="$(mktemp -d /dev/shm/looplab-rerun.XXXXXXXX)"
set -e
for seed in 42 43 44
do
    "$PY" ../RecurStudy/run_on_card.py 2 inner.py damp "$seed"
    "$PY" ../RecurStudy/run_on_card.py 6 inner.py one "$seed"
    "$PY" ../RecurStudy/run_on_card.py 2 budgets.py "$seed"
    "$PY" ../RecurStudy/run_on_card.py 6 features.py "$seed" dev aux test national mtr ceval fresh
    "$PY" ../RecurStudy/run_on_card.py 6 external.py fit "$seed"
    "$PY" ../RecurStudy/run_on_card.py 6 external.py score "$seed"
    "$PY" ../RecurStudy/run_on_card.py 6 external.py fit "$seed" --grid belief1 belief4
    "$PY" ../RecurStudy/run_on_card.py 6 external.py score "$seed" --grid belief1 belief4
done
"$PY" ../RecurStudy/run_on_card.py 6 features.py 42 train
"$PY" ../RecurStudy/run_on_card.py 6 external.py fit 42 --split train --grid pc1 pc4
"$PY" ../RecurStudy/run_on_card.py 6 external.py score 42 --split train --grid pc1 pc4
"$PY" analyze.py
"$PY" diagnose.py
"$PY" posthoc.py
"$PY" tables.py
"$PY" verify.py
```

本次实际使用队列在两卡并行执行不同作业。上面给出串行的等价依赖顺序。GPU 内核、工作负载和批次形状会影响吞吐及数值，重训不保证逐位一致。每次改变权重或题目后应更换空的 LOOP_TEMP。临时目录仅存放可再生的逐词特征，约 16 GiB。已生成完整分数后，分析不再依赖它。

## 数据与训练细节

- 输入的完整中文文本由 `../extract.py` 负责。按题干划分与查重由 `../corpus.py` 负责。`split_extra.py` 在本机从已下载的 MTR-QA V1 文件生成新增两份数据，校验文件 MD5，并核实重建的历史样本完全一致。数据许可与筛选详情见[架构说明](architecture.md)。
- `inner.py` 继承原 Qwen 前向与 tokenizer，BF16 混合精度，FP32 主权重、AdamW、3 周期、峰值学习率 10⁻⁵，约 6% 预热后余弦下降，权重衰减 0.02，梯度范数上限 1。801 次优化更新。四步组每批随机训练一个完整预算，非论文原本的四预算遍历。`budgets.py` 分预算计算并在开发集拟合预算控制器。
- `features.py` 从冻结的上轮模型提取全序列，按原题顺序存储。`latent.py` 定义共享读出和 PC-Feature，`belief.py` 定义概率反馈。`external.py` 在修正数据上优化小模块。AdamW 峰值学习率 0.0003，权重衰减 0.045，7.5% 预热、余弦下降、梯度范数上限 1，6 周期。统计归一化只使用各自训练输入。
- `checkpoint_index.py --weights` 为服务器完整权重生成校验清单。`--reports` 生成代码、逐题数据、报告和日志的校验清单。`verify.py --sha --weights` 可在服务器检验两份清单。排队进程编号和缓存不属于模型交付物。

# 数据、复核与重训

[项目首页](README.md) · [LoopLab 实验报告](QwenLogic/LoopLab/README.md) · [按模型列出的全部结果](QwenLogic/LoopLab/tables.md)

## 1. 用电脑复核已有结果

在仓库根目录运行。两种命令都只读本地文件，不下载题库、连接训练服务器或初始化 CUDA。建议使用独立的 Python 3.10+ 环境。

```bash
python verify_results.py
python -m pip install -r requirements.txt
python verify_results.py --full
```

第一条只使用 Python 标准库，逐题对齐题号、答案、随机种子和模型预测，复算 LoopLab 的准确率，并核对三步相对两种基线改对和改错的题数。完整检查增加 NumPy，依次复核以下记录。请保持 Python 断言开启。

| 阶段 | 检查脚本 | 检查内容 |
| --- | --- | --- |
| 初步实验 | [verify.py](QwenLogic/verify.py) | 单顺序和四顺序的选项分数及命中数 |
| DepthStudy | [check_outputs.py](QwenLogic/DepthStudy/check_outputs.py) | 逐题 CSV、两类循环的八步输出和停止位置 |
| RecurStudy | [check.py](QwenLogic/RecurStudy/check.py) | 73,230 行预测、冻结权重首遍一致性、分数、退出概率与文件散列 |
| LoopLab | [verify.py](QwenLogic/LoopLab/verify.py) | 17,718 行预测、训练预算、各出口选项、停止策略、三步配对区间与文件散列 |

查看结果时以 [predictions.csv](QwenLogic/LoopLab/predictions.csv) 的 `split + id + seed` 定位一道题的一次训练。每个划分内，种子 42、43、44 对应同一批问题的重复测量。总行数包含开发集和所有评测集，不能当作独立测试题数。

- `gold` 为参考选项，`one` 为本轮独立全参单遍，`full` 为上一轮全参单遍。各步准确率按三个种子分别判分后取平均。
- `d1` 至 `d4` 使用同一阻尼模型的四种计算预算。步数改变时，每步更新幅度也会变化。
- `pc_1` 是独立训练的一步外挂模型。`pc_4.1` 是四步外挂模型在第一步的输出，`pc_4` 是它的最终答案。
- [eval_index.csv](QwenLogic/LoopLab/data/eval_index.csv) 保存题号、标签、题干分组编号及 MTR 子类。组号按每个数据划分内的规范化题干排序生成，只在本划分内有效。配对抽样按组进行。
- `runs/*.json` 记录训练过程、所选周期或规则。分数文件 `runs/<配置>/<划分>.npz` 含 `ids`、`gold`、`logits`。按最后一维取最大值的下标，0 至 3 对应 A 至 D。`.npy` 为状态变化或停止预测。

## 2. 从分数重新生成 LoopLab 报告

以下命令会写回同名文件，请在独立副本运行。仅需要 NumPy 和公开仓库中的分数与分组索引。

```bash
cd QwenLogic/LoopLab
python analyze.py
python diagnose.py
python posthoc.py
python tables.py
python verify.py
```

`--sha` 比对已发布快照的字节散列，适合在重算之前使用。不同数值库产生的浮点尾数和换行差异可能改变散列。重算后按指标和逐题命中核对。若要更换题单，需要同步更新组号、标签、配套的逐题输出和对照，不能沿用旧索引。

## 3. 恢复训练所需的数据

公开仓库只提供可复核的实验输出和数据处理代码。原题、解析、含原文的生成页面、权重、训练缓存及个人环境配置不入库。数据和基础模型请从各自来源获取并遵守相应使用条款。

| 来源 | 用途 | 记录 |
| --- | --- | --- |
| [中文 LogiQA 2.0](https://github.com/csitfun/LogiQA2.0_Chinese) | 规范化题干排重后，训练 12,126 题、开发 1,562 题、测试 1,594 题 | [版本与文件 SHA-256](QwenLogic/data/source.json) |
| [国考历年试卷整理](https://kaoweilai.cn/zhenti-gk-xc-tongji.html) | 93 道逻辑判断题，先抽 40 题再补 53 题 | [按题来源与选择](QwenLogic/results/national-answers.csv) · [去重记录](QwenLogic/national_manifest.json) |
| [C-Eval](https://huggingface.co/datasets/ceval/ceval-exam) | 四科验证集筛选后 97 道题 | [分科记录与源文件](QwenLogic/RecurStudy/external/ceval_manifest.json) |
| [MTR-QA V1](https://doi.org/10.57760/sciencedb.23774) | Wang Qiang、Jiang Chenglin、Ma Ning 等，Science Data Bank，2025。去重、筛选、分层抽样、移除解析。原始样本 1,536 题，新增留出 1,024 题，外挂训练 5,120 题 | [原始抽样](QwenLogic/RecurStudy/external/mtr_manifest.json) · [新增抽样](QwenLogic/LoopLab/data/source.json) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | 对话版为主要底座，Base 版只用于对照 | [对话版校验值](QwenLogic/repo.json) · [Base 版校验值](QwenLogic/RecurStudy/base_repo.json) |

准备训练时，先在仓库外放置从来源取得的 MTR-QA V1 原始 JSON，用环境变量 `MTR_JSON` 指定其绝对路径。处理顺序影响后续排重。以下 Bash 命令从仓库根目录开始，C-Eval 处理需要额外安装 `pyarrow`。网页变更可能影响国考题抽取，请检查题号和清单。

```bash
set -e
cd QwenLogic
python download.py
python exam.py
python national.py
python RecurStudy/ceval.py
python RecurStudy/mtr.py "${MTR_JSON:?Set MTR_JSON to the MTR-QA V1 JSON file}"
python LoopLab/split_extra.py "$MTR_JSON"
python LoopLab/verify.py --raw
```

`--raw` 额外核对源数据分组、两个新增划分的 SHA-256 和交叉去重。逻辑划分名 `aux` 保持不变，公开版将其磁盘文件命名为 `aux_train.json` 和 `aux_train.npz`，兼容 Windows 保留名规则。

## 4. 训练和协作

原实验在 Linux 上使用 Python 3.10.20、PyTorch 2.11.0+cu128、Transformers 5.16.1、NumPy 2.2.6。训练依赖单独准备，模型下载脚本还需要 curl。原共享训练机将实验限制在物理 GPU 2 和 6。当前使用 [run_on_card.py](QwenLogic/RecurStudy/run_on_card.py) 启动训练，第一个参数填写用户指定的本机物理 GPU 编号，每个进程使用一张卡。

1. 研究选项顺序或 LoRA 覆盖范围时，按[初步实验](QwenLogic/README.md)和 [DepthStudy](QwenLogic/DepthStudy/README.md) 操作。
2. 复现本轮结果时，按 [RecurStudy 重训说明](QwenLogic/RecurStudy/reproduce.md) 生成千问缓存、LoRA 与全参单遍检查点，再按 [LoopLab 重训说明](QwenLogic/LoopLab/reproduce.md) 训练阻尼循环、外挂模块和退出策略。重训会写入同名目录，请保留历史快照。
3. 早期的本地回放需要先恢复题库并运行对应的页面生成脚本。实时模式仅在配置 `QWEN_SSH_HOST`、`QWEN_REMOTE_DIR` 和可选的 `QWEN_REMOTE_PY` 后使用。目录指远端 QwenLogic 的绝对路径，手动输入的题目会发送到该主机。离线核验不读取这些配置。

建议每项新实验单独建分支，先记录假设、对照组、随机种子与成功标准，再提交代码、结果摘要和逐题预测。比较新模型时保留独立单遍和同模型一步两套参照。提交前运行核验并检查 `git diff --cached --stat`，避免把原题、密钥或权重加入提交。

# 复核数据与运行模型

[回到实验报告](README.md) · [数据和文献](paper_notes.md) · [选择约定](protocol.md)

## 本机复核，无须 GPU

从仓库根目录进入 `QwenLogic/RecurStudy`。下列命令中，第一条只需要 Python 3.10 或更新版标准库。第二条另需 NumPy。

```bash
python -B check.py --sha
python -B check.py --sha --logits
```

检查项包括 73,230 条逐模型记录、每题冻结首遍一致性、分组计数、选定出口与汇总值、GPU 选卡规则。`--logits` 还会从 NPZ 的四个分数还原每道题各遍的选择，从 NPY 继续概率重新执行停止规则。`--sha` 会核验研究清单和本机已有权重，带 `--all-weights` 则要求全部 15 个权重文件都存在。公开版不含模型权重。仅在本地恢复了原始归档时使用 `--all-weights`。

- `predictions-42.csv` 含九组模型，另外两份 CSV 各含严格对照三组。`prior` 是沿用的单遍，`locked` 加载同一文件冻结，`full` 为独立全参。`single` 只在种子 42 的额外重训中出现。
- `runs/*-main` 保存常规测试分数，`*-off` 为关闭记忆读取，`*-recent` 每层只读上一遍。`rules.json` 为开发集选择的参数。`exam` 与 `extra` 按顺序拼成 `national`。
- `summary-42.json` 等为单种子结果，`paired_summary.json` 为三种子配对统计。训练时间、深度直方图和开发集选择保存在 `runs/方法-s种子.json`。
- 本仓库保留四选一分数、停止概率和规则。重新训练前请先按[复现指南](../../REPRODUCE.md)恢复数据。

已安装 torch、numpy、transformers 时可在副本里按以下命令重新生成统计和页面。这些命令会写回同名文件。跨平台换行符和依赖版本可能改变字节级哈希，原始归档先用 `check.py` 校验。

```bash
for s in 42 43 44
do
  python analysis_run.py "$s"
done
python aggregate.py
python make_page.py
python check.py --logits
```

## 在 RTX5090 上运行新题

使用完整本地模型和训练数据。原实验环境为 Python 3.10.20、torch 2.11.0+cu128、transformers 5.16.1、numpy 2.2.6、safetensors 0.8.0、tokenizers 0.23.2。请先生成或恢复目标模型检查点。以下命令使用 Bash。

```bash
cd QwenLogic/RecurStudy
PY=python
export PYTHONPATH=..:../DepthStudy OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$PY" check.py --logits
"$PY" run_on_card.py 2 live.py --method locked --seed 42 --mode linear1 <<'EOF'
{"text":"学校把开放时间延至晚十点后，图书馆晚间到馆人数增加。有人因此断言，延长开放时间提高了学生全天的阅读时长。","question":"以下哪项如果为真，最能削弱上述论证？","options":["学校同期增设了一批自习座位","晚间新增读者主要是将白天的阅读移到了晚上，每天阅读总时长没有变化","部分学生偏好阅读纸质书","图书馆晚间也有工作人员值班"]}
EOF
```

上面是接口示例，不属于任何计分集。输出 `choice`、`depth`、`continue_p` 和四项归一化分数 `scores`。单题命令会重新加载权重，不能用其进程总耗时和热机毫秒数比较。固定两遍用 `--mode R2`，预测误差停止用 `--mode pc1`。单遍底座对照用 `--method prior` 或 `--method full`。`--bench` 运行热机评测并写入延迟文件。

**物理卡选择**　原实验使用物理卡 2 和 6，以下示例保留原卡号。当前可按用户指定，将 `run_on_card.py` 的第一个参数替换为本机实际存在的物理卡号。启动器在 CUDA 初始化前通过 `gpu_policy.py` 把物理编号映射到 UUID，每进程只暴露一张卡。进程内的 `cuda:0` 是映射后的逻辑编号。若直接调用 `gpu_policy.select()` 而未显式传入物理编号，则仍遵循原 2、6 分配规则，未设置设备掩码时优先选择两者中可用显存较多的卡。旧目录脚本也统一经 `run_on_card.py` 调用。不同训练可分配给不同卡，单个任务没有跨卡并行。

## 在新副本重训

先按[数据准备流程](../../REPRODUCE.md)恢复题库。下面命令会写入新副本的 `runs`，复现实验时请保留原归档。先按上节设置 `PY` 和环境变量，进入新副本的 `QwenLogic/RecurStudy`。下载依赖 curl 和原始模型托管站。检查点 SHA-256 见 `WEIGHTS.sha256`。已有正确文件可跳过下载。

```bash
set -e
(cd .. && "$PY" fetch.py)
"$PY" get_base.py
"$PY" run_on_card.py 2 ../extract.py --sets dev test train exam extra
"$PY" run_on_card.py 2 ../DepthStudy/all_layers.py --seeds 42 43 44
for s in 42 43 44
do
  "$PY" run_on_card.py 2 train.py locked --seed "$s"
  "$PY" run_on_card.py 6 train.py full --seed "$s"
  "$PY" run_on_card.py 2 evaluate.py prior locked full --seed "$s"
  "$PY" halt.py locked --seed "$s"
done
for m in single plain lma full_lma
do
  "$PY" run_on_card.py 6 train.py "$m" --seed 42
done
"$PY" run_on_card.py 2 evaluate.py raw base single plain lma full_lma --seed 42
"$PY" halt.py lma full_lma --seed 42
for mode in off recent
do
  "$PY" run_on_card.py 6 evaluate.py locked lma --mode "$mode" --seed 42
done
for s in 42 43 44
do
  "$PY" analysis_run.py "$s"
done
"$PY" aggregate.py
"$PY" make_page.py
"$PY" check.py --logits
```

如果已有三份匹配的 LoRA 检查点 `../DepthStudy/depth/L28-r16-s*.pt`，可跳过 all_layers.py。重训可能有数值波动。

训练中采用梯度范数上限 1、权重衰减 0.02、约 6% 预热及余弦衰减。LoRA 峰值学习率 2.8×10⁻⁴，全参 10⁻⁵，记忆和注入 10⁻⁴。按长度组批，批内拆分累计梯度。输入采用原始四选一题目，训练与评测分别在 `train.py` 与 `evaluate.py`。判分、阈值与配对区间实现见 `halt.py`、`analysis_run.py`、`aggregate.py`。`ceval.py` 另需 pyarrow，`mtr.py` 接收原始 JSON 路径。仅核对历史得分无需下载题目。

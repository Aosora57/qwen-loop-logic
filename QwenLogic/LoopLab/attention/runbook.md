# Linux 上运行循环注意力实验

从仓库根目录执行。脚本使用仓库的 `.venv/bin/python`（Python 3.11+），需要已安装 CUDA 版 PyTorch 和匹配的 Transformers，备齐 `QwenLogic/model/` 和 `QwenLogic/data/{train,dev,test}_zh.txt`。环境与配对设置见[交接记录第 11 节](../attention_progress.md)。

<a id="gate-precision"></a>
## 门控复验用卡 2、3、4、5

本节对应[门控精度计划](gate_precision_plan.md)。默认路径 P0 保留原 BF16 计算，必须显式传 `--gate-path P2` 才会对中间十层的缩放和投影使用 FP32。P2 的 E0、E5 不注册可训练门参数，直接使用全 1。B0 只用 P0。下方阶段 A 脚本默认使用 P0。

从仓库根目录设置环境。已有的四个 `gate*01` 批次均保留，只在重做时选择新的运行编号。下表命令均为单项示例，按执行阶段替换变量，完整决策顺序见[计划第 3、4 节](gate_precision_plan.md)。

```bash
export PATH="$PWD/.venv/bin:$PATH"
cd QwenLogic/LoopLab
export PYTHONPATH="../RecurStudy:..:../DepthStudy"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
card() { python ../RecurStudy/run_on_card.py "$@"; }
batch="gate-$(date -u +%Y%m%dT%H%M%SZ)"
seed=42
scale=1.0
gpu=3
arm=E6
path=P2
```

| 步骤 | 单项命令 |
|---|---|
| 原生预检 | `card 4 attention_train.py --preflight --run-id "$batch-probe"` |
| 旧权重回放 | `card "$gpu" attention/probe_precision.py --arm "$arm" --split train --run-id "$batch-probe"` |
| 两次更新 | `card "$gpu" attention_train.py --arm "$arm" --gate-path "$path" --seed "$seed" --micro-scale "$scale" --smoke --run-id "$batch-smoke"` |
| 前 32 次更新 | `card "$gpu" attention_train.py --arm "$arm" --gate-path "$path" --seed "$seed" --micro-scale "$scale" --short --run-id "$batch-short"` |
| 从基座正式训练 | `card "$gpu" attention_train.py --arm "$arm" --gate-path "$path" --seed "$seed" --micro-scale "$scale" --run-id "$batch"` |
| 单独计时 | `card 2 attention_eval.py --arm "$arm" --seed "$seed" --split dev --run-id "$batch"` |
| 同权重干预 | `card "$gpu" attention/intervene.py --arm "$arm" --seed "$seed" --run-id "$batch"` |
| 汇总 | `python attention_report.py --run-id "$batch" --split dev --seeds 42 --arms B0 E0 E5 E6 E7` |

回放读取 `pilot01/{E6,E7}/s42/` 的历史权重、配置、训练记录和 dev 评测产物，需预先备齐。先测训练集前 64 题，选择计算路径后再用 `--split dev` 回放全量。五组都做冒烟。短跑选 E6、E7 和固定 1 的 E0。重复误差、置 1 选项分数差、参数更新和重载通过后再正式训练。每项单独保存日志，按卡号和任务名区分。本轮获分配物理卡 2、3、4、5，最多同时跑四个进程。独立计时统一在卡 2 上依次运行。干预在该组计时结束后运行，结果位于对应的 `interventions.json`。

报告会核验题号、预算、模型、题库、超参数、精度、训练源码、检查点和重载指标。复算时应使用训练时的代码。复验只选满足扩种条件的组、其直接对照和 B0，指定 `--seeds 42 43 44` 并加 `--output-dir "../../.local/attention/$batch/reports/dev-42-44"`。目标目录须尚未创建。

## 阶段 A 双卡示例

[run_on_card.py](../../RecurStudy/run_on_card.py) 的第一个参数为用户指定的物理 GPU 编号，可选本机实际存在的任意一张卡。启动器把物理编号映射到 UUID，进程内的 `cuda:0` 对应所选设备。直接调用 `gpu_policy.select()` 且未传入物理编号时仍沿用原 2、6 规则。本例使用物理 GPU 2、3，两卡同时训练不同的实验组。

1. 先查两卡的进程、待执行队列、日志及已有产物。确认单测、模型校验、预检和冒烟均通过。预检只运行一份，避免并发写参考缓存。已有队列会自动执行的组不得重复启动。
2. 按 `run_id/arm/seed` 分配任务。每组每个种子只允许一个训练进程写入，配对组共用同一 `run_id`、种子和 `micro_scale`。若要把待执行的组移到另一张卡，先确认原队列已不再负责该组。保留每组独立日志，核对卡号与 UUID。
3. 每组训练完成后先核对 `train.json` 和 `best.pt`。每组只在物理 GPU 2 上评测一次 dev，包括卡 3 训练的组。已评测的组保留结果。所有 dev 产物齐备后由一个进程汇总，再执行只读复核。

下表给出从 `QwenLogic/LoopLab/` 启动单项任务的命令格式。变量 `id`、`seed`、`scale` 沿用已核对的批次配置，`arm2` 和 `arm3` 必须是两个不同的待训练组，`arm` 为已完成训练且尚未评测的组。启动器不预约或锁定设备。

| 任务 | 命令格式 |
| --- | --- |
| 卡 2 训练 | `../../.venv/bin/python ../RecurStudy/run_on_card.py 2 attention_train.py --run-id "$id" --arm "$arm2" --seed "$seed" --micro-scale "$scale"` |
| 卡 3 训练 | `../../.venv/bin/python ../RecurStudy/run_on_card.py 3 attention_train.py --run-id "$id" --arm "$arm3" --seed "$seed" --micro-scale "$scale"` |
| 卡 2 评测 | `../../.venv/bin/python ../RecurStudy/run_on_card.py 2 attention_eval.py --run-id "$id" --arm "$arm" --seed "$seed" --split dev` |

## 单卡脚本预览和执行

[run_stage_a.sh](run_stage_a.sh) 的所有 GPU 步骤在同一张物理卡上串行运行。它会安排五组完整任务，勿与双卡队列共用批次。以下命令从仓库根目录执行。

```bash
runner=QwenLogic/LoopLab/attention/run_stage_a.sh
bash "$runner" --gpu 2 --run-prefix server02 --seed 42 --micro-scale 1.0 --dry-run
```

预览只检查参数、解释器路径和目录冲突，打印执行顺序与日志位置。它不创建文件，也不核验输入内容或调用 GPU。确认指定物理卡可用且有足够显存后，使用同一组参数正式运行。

```bash
bash "$runner" --gpu 2 --run-prefix server02 --seed 42 --micro-scale 1.0
```

- `--gpu` 指定物理 GPU 编号，默认为 2。该参数也会决定 dev 评测用卡。当前双卡任务统一用卡 2 评测，不能用单卡脚本另开卡 3 全流程。
- `--run-prefix` 必填，首字符为英文字母或数字，其余可加点、下划线、连字符，最多 128 字符。`reference` 为保留名。
- `--seed` 默认为 42，接受 0 至 4294967295 的无前导零十进制整数。
- `--micro-scale` 默认为 1.0，接受 (0, 1] 内的十进制小数或 1，冒烟和训练全组共用。32 GiB 卡可用 1.0，24 GiB 卡建议 0.5，16 GiB 卡建议 0.2。评测沿用现有 CLI 的批次设置。

## 单卡脚本执行顺序与结果

1. 在 CPU 上运行 `ATTENTION_TEST_REAL=1` 单测，逐文件核对 `QwenLogic/repo.json` 中的模型大小及 SHA-256。
2. 通过 `../RecurStudy/run_on_card.py <物理卡号>` 运行完整预检，含中文题库校验与开发集原生参考对比。预检必须在 CUDA 上通过。后续冒烟、训练与评测也使用该启动器，固定在同一张卡上。脚本不预约或锁定 GPU。
3. 依次冒烟 B0、E0、E1、E2、E3。全部通过后按相同顺序正式训练，每组训练结束立即评测 dev。
4. 在 CPU 上生成五组配对报告。只汇总 dev，不运行 test 评测。
5. 运行 [verify_pilot.py](verify_pilot.py) 复核同一批次和种子的五组配置、逐题预测、指标与配对统计。成功后可在 `logs/verify.log` 查看 E3 与 E0 在 K=3 时的准确率差、改对数和改错数。

以 `server02` 为例，以下路径相对于仓库根目录的 `.local/attention/`。

| 路径 | 内容 |
|---|---|
| `server02/logs/` | unit、model_sha256、preflight、各组 smoke、train、dev、report 和 verify 独立日志 |
| `server02-check/preflight.json` | 预检结果及实际设备 |
| `server02-smoke/<arm>/s42/` | 冒烟结果 |
| `server02/<arm>/s42/` | 配置、权重、训练记录和 dev 预测 |
| `server02/` | report.md、summary.json、predictions.csv |

三个批次目录中任一个已存在即拒绝启动。预检沿用共享缓存 `reference/dev_native.npz`，缺失或题号、标签不一致时现有 CLI 会重建它。避免并发执行预检。

任一步失败即退出，终端显示对应命令与日志路径。保留原目录排查，修复后换新前缀重跑整批。若预检出现数值偏差，先核对软件版本、设备及参考缓存来源，保留原验收阈值。

## 单独复核与测试

从仓库根目录运行以下命令，按实际批次替换 `server02` 和种子。复核只读已有 dev 结果，不加载模型或重写报告。

```bash
.venv/bin/python QwenLogic/LoopLab/attention/verify_pilot.py --run-id server02 --seed 42
```

独立测试在临时目录构造五组数据，只需 NumPy，无需 GPU 或训练结果。

```bash
.venv/bin/python -m unittest discover -v -s QwenLogic/LoopLab/attention -p test_verify_pilot.py
```

# 循环注意力实验交接提示词

从仓库根目录开始，将下方内容交给新会话。

---

接手 Qwen3-0.6B 中文逻辑推理实验，研究中间十层循环时改变注意力方向的效果。先确认已有任务和成果，再按用户本次要求继续工作。

## 分工与分支核对

按用户当前偏好，主线程负责研究设计、证据判断、实验取舍和最终审查。代码实现与测试工作委托给 `gpt-6.3-astra` 子线程，推理强度为 `medium`。向子线程说明文件范围、验收条件和设备限制。

在 Linux 服务器仓库根目录先执行以下只读检查。

```bash
git status --short
git branch --show-current
git log --oneline -5
git remote -v
```

训练分支 `feat/attention-experiments` 来自 [ahzyang/qwen-loop-logic](https://github.com/ahzyang/qwen-loop-logic/tree/feat/attention-experiments)，服务器迁入时核对的提交为 `dfbe2bc04a1f9fe7b849ef8f4a2550089e552cc6`。这里的 `origin` 指向 [Aosora57/qwen-loop-logic](https://github.com/Aosora57/qwen-loop-logic)，不能假定该远端含有同名实验分支。保留工作区修改，不直接修改 main，未经授权不推送或合并。如有本地提交，向用户报告提交号。

## 恢复上下文

先看[导航](attention/README.md)，再按以下清单完整阅读。进度文档是唯一实时记录，结合本机进程、日志末尾、输出文件和时间戳，区分旧 Windows 记录和 Linux 上同名的实验。

1. [实验方案](attention_experiment_plan.md)中的路线、验收、统计与决策标准，以及[门控精度复验计划](attention/gate_precision_plan.md)和[研究结论](attention/findings.md)。
2. [实验进度](attention_progress.md)中的已完成项、事故、迁移记录与下一步。
3. [本提示词](attention_continuation_prompt.md)和[服务器操作指南](attention/runbook.md)。
4. 注意力实现与测试，包括 [attention_masks.py](attention_masks.py)、[attention_model.py](attention_model.py)、[attention_train.py](attention_train.py)、[attention_eval.py](attention_eval.py)、[attention_report.py](attention_report.py)、[test_attention.py](test_attention.py)。
5. 原实现，包括 [inner.py](inner.py)、[common.py](common.py)、[budgets.py](budgets.py)、[core.py](../RecurStudy/core.py)、[extract.py](../extract.py)、[corpus.py](../corpus.py)。
6. 复现与数据准备，包括 [REPRODUCE.md](../../REPRODUCE.md)、[reproduce.md](reproduce.md)、[data/source.json](../data/source.json)、[repo.json](../repo.json)。

## 环境与显存

- 新服务器使用仓库根目录的 `.venv/bin/python`，阶段 A 脚本需要 Python 3.11+。按用户分配，将实际存在的物理 GPU 编号作为 [run_on_card.py](../RecurStudy/run_on_card.py) 的第一个参数。直接调用 `gpu_policy.select()` 且未传入物理编号时仍沿用原 2、6 规则。门控复验使用**物理 GPU 2、3、4、5**，总并发不超过四个进程。
- 按[操作说明](attention/runbook.md#gate-precision)检查现有进程、待执行队列与日志。每个 `run_id/arm/seed` 只安排一个训练进程写入，禁止重复启动。统一送回卡 2 计时 dev。新批次 `gatepilot01` 的 E0、E5、E6、E7 训练显式指定 `--gate-path P2`，B0 指定 P0。重载由配置恢复精度。勿混用旧批次 `pilot01` 结果。再次汇总使用 `--output-dir` 指定新目录。
- 原共享训练机的参考环境为 Linux、Python 3.10.20、PyTorch 2.11.0+cu128、Transformers 5.16.1、NumPy 2.2.6、RTX 5090 32 GiB。实际版本、CUDA、可用显存、模型、数据、历史权重和缓存以本机核查为准。
- 32 GiB 参考配置使用 `--micro-scale 1.0`，24 GiB 级别用 0.5，低于 20 GiB 用不超过 0.25 的值。旧 15.92 GiB 机器曾因原始微批耗尽显存，后使用 0.2。训练脚本会拒绝显存低于 26 GiB 且系数超过 0.5，或低于 20 GiB 且系数超过 0.25 的配置。冒烟与正式训练的配对组统一使用同一系数并核对 `config.json`。
- 基座目录为 `QwenLogic/model/`，中文题库为 `QwenLogic/data/{train,dev,test}_zh.txt`，均未纳入 Git。核对对话版 Qwen3-0.6B 的 28 层、隐藏维度 1024、16 个查询头、8 个 KV 头、头维度 128、无滑动窗口、A–D 编号 32–35，以及题数 12,126 / 1,562 / 1,594。预检按题号和标签复用或重建 `.local/attention/reference/dev_native.npz`，无需旧版 `QwenLogic/cache/dev.pt`。
- 首次汇报列出分支与 SHA、环境、已核实的模型与题库校验、单测和预检结果、运行中的任务及下一步。把未核实的内容单独标明。交接本身不触发训练或重新评测。

## 继续已有任务或启动新实验

- 先查仓库根目录下的 `.local/attention/`。已有任务按运行记录跟进，阶段 A 开发集报告生成后使用[核查脚本](attention/verify_pilot.py)检查产物。不要重复启动或覆盖已有目录。遇到中断先核实最后成功的步骤，保留失败日志，不把冒烟或未完成的训练计入结果。
- 如需新开单卡阶段 A，按操作指南使用[阶段 A 脚本](attention/run_stage_a.sh)，先用 `--dry-run` 检查命令。选择全新前缀，确认该前缀及其 `-check`、`-smoke` 目录均未使用。所有正式配对组共用同一运行编号及 `micro_scale`，按显存选择统一值。用 `--gpu` 指定单张物理卡（默认 2），脚本的 GPU 步骤在该卡串行执行，覆盖预检、冒烟、正式训练和开发集评测。不要在同一批次叠加双卡队列。
- 区分两项校验。[训练预检](attention_train.py)检查基座文件是否存在并记录大小匹配情况，验证中文题库 SHA-256、分词器和模型配置。模型文件的 SHA-256 与大小由阶段 A 脚本依据 [repo.json](../repo.json) 另行核对。旧任务需查找独立校验记录，不能仅凭预检通过认定模型散列一致。
- 阶段 A 在开发集用种子 42 比较 B0、E0、E1、E2、E3。检查 E3−E0、E3−B0、E1−B0、E2−E1 和各循环模型自身 K3−K1。报告准确率、按题干配对的区间、改对与改错、答案变化率、NLL、Brier、参数量、峰值显存、训练耗时和推理延迟。单种子只做描述性筛选，协议锁定前不评测测试集。
- 按方案第 3 节决定阶段 B 的 E4/E5 编码实验与阶段 C 的 E6/E7 门控实验。阶段 D 用种子 42、43、44 复验 B0、E0、E3，并按方案补齐入选探索路线及其对照。自适应阻尼、原始特征交叉注意力和按题停止属于第 9 节暂缓路线。

## 实验与代码约束

- 第 10–19 层（零起始切片 `[9:19]`）跨轮共享权重，RoPE 和 GQA 不变。前后段始终保持因果注意力。因果路径使用 `attention_mask=None` 并核对 SDPA 因果标志，双向路径使用 `[B,1,1,L]` 布尔掩码屏蔽填充 Key。
- E4、E5、E7 在每轮中间十层入口加一次轮次、预算和剩余轮次编码，三张 `Embedding(4,D)` 表均从零初始化。阻尼起点保留未加条件的 `h`。E6、E7 使用零初始化的 `gate_logits[4,10,16]`，通过两倍 sigmoid 使初始门值为 1，在 SDPA 后、`o_proj` 前按查询头缩放。新增参数须在构造 FP32 主参数列表前注册并参与更新。
- 训练 3 个 epoch，AdamW 学习率 1e-5，权重衰减 0.02，预热 6% 后余弦衰减，BF16 前向、FP32 主权重、梯度裁剪 1.0，损失为 CE + 0.5 × Brier。同种子配对组保持数据顺序、预算采样、更新次数（原配置约 801 次）与有效批次一致。预算单独使用 `random.Random(2026 + seed)`，每批调用一次 `randint(1, 4)` 均匀采样 K∈{1,2,3,4}，单遍组按采样预算切分微批，只执行 K=1。
- 循环组用开发集 K=3 选权重，单遍组用 K=1。优先选正确数高的权重，平局依次选 NLL 较低、epoch 较早的权重。
- 输入排除答案、解析与思维链。保留历史结果和失败日志。每个重要阶段结束后更新[实验进度](attention_progress.md)，写明时间、阶段、变更、运行编号、配置、种子、指标、产物和日志路径。区分已验证结论与假设，记录故障原因、运行中的任务和可继续执行的步骤。

## 手工 CLI 参考

双卡训练按[服务器操作指南](attention/runbook.md)分组。仅需单卡串行运行时可使用[阶段 A 脚本](attention/run_stage_a.sh)。以下 Bash 示例仅用于在卡 2 手工串行运行的全新批次，从仓库根目录开始。先核实队列空闲、物理 GPU 2 可用，确认没有其他预检在写共享参考缓存。示例按 32 GiB 配置，按实际显存调整 `scale`。不要与自动脚本重复执行或套用已有 ID。

```bash
(
set -euo pipefail
unset PYTHONOPTIMIZE
py="$PWD/.venv/bin/python"
base="$PWD/.local/attention"
id="manual-$(date -u +%Y%m%dT%H%M%SZ)"
scale=1.0
arms=(B0 E0 E1 E2 E3)
mkdir -p "$base"
mkdir "$base/$id" "$base/$id-check" "$base/$id-smoke"
echo "run_id=$id"
cd QwenLogic/LoopLab
export PYTHONPATH="../RecurStudy:..:../DepthStudy"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export ATTENTION_TEST_REAL=1 CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
gpu=("$py" ../RecurStudy/run_on_card.py 2)
{
"$py" -m unittest -v test_attention
"$py" -I -S - <<'PY'
import hashlib, json
from pathlib import Path
files = json.loads(Path("../repo.json").read_text())["Data"]["Files"]
if not files:
    raise SystemExit("Empty model manifest")
for record in files:
    path = Path("../model") / record["Path"]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(digest, path)
    if digest != record["Sha256"] or path.stat().st_size != record["Size"]:
        raise SystemExit(f"Model mismatch: {path}")
PY
"${gpu[@]}" attention_train.py --preflight --run-id "$id-check"
"$py" -I -S - "$base/$id-check/preflight.json" <<'PY'
import json, sys
from pathlib import Path
result = json.loads(Path(sys.argv[1]).read_text())
if not result["ok"] or result["device"] != "cuda":
    raise SystemExit("Preflight did not pass on CUDA")
PY
for arm in "${arms[@]}"; do
    "${gpu[@]}" attention_train.py --arm "$arm" --seed 42 --micro-scale "$scale" --smoke --run-id "$id-smoke"
done
for arm in "${arms[@]}"; do
    "${gpu[@]}" attention_train.py --arm "$arm" --seed 42 --micro-scale "$scale" --run-id "$id"
    "${gpu[@]}" attention_eval.py --arm "$arm" --seed 42 --split dev --run-id "$id"
done
"$py" attention_report.py --run-id "$id" --split dev --seeds 42 --arms "${arms[@]}"
"$py" attention/verify_pilot.py --run-id "$id" --seed 42
} >"$base/$id/manual.log" 2>&1
)
```

手工流程将日志写入 `.local/attention/<run_id>/manual.log`。预检失败先核对模型、数据、环境和参考缓存，不绕过校验。冒烟仅运行两次更新，覆盖 K=1 与 K=4，检查保存和严格重载。五组全部通过后才开始正式训练。不要覆盖 LoopLab 的历史 `runs/`、`summary.json` 和 `predictions.csv`。

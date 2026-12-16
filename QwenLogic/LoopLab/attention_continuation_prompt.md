# 循环注意力实验交接提示词

从仓库根目录开始，将下方内容交给新会话。

---

接手 Qwen3-0.6B 中文逻辑推理实验。优先读 [V4 方案](attention/latent_utilization_plan.md)、[V4 报告](attention/latent_utilization_results.md)、[运行记录](attention_progress.md#v4-progress)和[复现](attention/runbook.md#v4-reproduce)。当前仅使用物理卡 4、5、6、7，每卡最多一个本项目 GPU 任务。冻结特征、交换及梯度回放放在卡 4。只在主预算相对同种子 T1-C 准确率有提升时考虑三种子，优先净增至少 8 题。冻结探针、辅助头及互换结果均不得作为新增模型种子的触发依据。前期研究在前段四层短循环中引入额外隐式计算位置。先读 [V3 方案](attention/latent_token_plan.md)、[结果](attention/latent_token_results.md)、[最新运行记录](attention_progress.md#v3-progress)和[复现命令](attention/runbook.md#v3-reproduce)。V3 首轮 7 组种子 42 已完成，K3 未触及扩种门槛，主候选仍为 T1-C。不要重跑原编号。S 阶段训练已完成。中间十层注意力和门控复验已完成。先确认已有任务和成果，再按用户本次要求继续工作。

**V4 已完成的范围。** 0、0B、1A、2A/B 和匹配文本对照已结束，仅 V4-2B 扩至 43、44。三种子 K3 对 T1-C 的差为 +1、−30、−21 题，第 19 层后的定向交换效应复现，准确率没有稳定收益。V4-3/4 只做了冻结回放。保留 T1-C，不自动启动五种子、其他架构或引入教师数据。历史各编号和检查点只读。详见[完整复验](attention/latent_utilization_results.md#v4-replication)。如需查看新种子共同改对或改错的题目，读取 .local/attention/latent_util_audit01/paired-dev-cases.csv。

## 分工与分支核对

按用户当前偏好，主线程负责研究设计、证据判断、实验取舍和最终审查。代码实现与测试工作委托给 `gpt-6.3-astra` 子线程，推理强度为 `medium`。向子线程说明文件范围、验收条件和设备限制。

在 Linux 服务器仓库根目录先执行以下只读检查。

```bash
git status --short
git branch --show-current
git log --oneline -5
git remote -v
```

训练分支 `feat/attention-experiments` 迁入时为 `dfbe2bc04a1f9fe7b849ef8f4a2550089e552cc6`。这里的 `origin` 指向 [Aosora57/qwen-loop-logic](https://github.com/Aosora57/qwen-loop-logic/tree/feat/attention-experiments)，已上传门控复验提交 `5808b91`。保留工作区修改，不直接修改 main，未经授权不推送或合并。如有本地提交，向用户报告提交号。

## 恢复上下文

先看[导航](attention/README.md)，再按以下清单完整阅读。进度文档是唯一实时记录，结合本机进程、日志末尾、输出文件和时间戳，区分旧 Windows 记录和 Linux 上同名的实验。

1. [R 阶段方案与论文原文](attention/decision_plan.md)、[研究结论](attention/findings.md)、[原实验方案](attention_experiment_plan.md)与[门控精度复验计划](attention/gate_precision_plan.md)。
2. [实验进度](attention_progress.md)中的已完成项、事故、迁移记录与下一步。
3. [本提示词](attention_continuation_prompt.md)和[服务器操作指南](attention/runbook.md)。
4. 注意力实现与测试，包括 [attention_masks.py](attention_masks.py)、[attention_model.py](attention_model.py)、[attention_train.py](attention_train.py)、[attention_eval.py](attention_eval.py)、[attention_report.py](attention_report.py)、[test_attention.py](test_attention.py)。
5. 原实现，包括 [inner.py](inner.py)、[common.py](common.py)、[budgets.py](budgets.py)、[core.py](../RecurStudy/core.py)、[extract.py](../extract.py)、[corpus.py](../corpus.py)。
6. 复现与数据准备，包括 [REPRODUCE.md](../../REPRODUCE.md)、[reproduce.md](reproduce.md)、[data/source.json](../data/source.json)、[repo.json](../repo.json)。

## V3 阶段交接

当前只用物理 GPU 3、4。复用 B0、T1C 的同种子原预测。V3 框架使用 latent_token_model.py 等独立文件。模板插入点取有效长度减 9，8 个训练样本不能以原 D 选项结束索引加一切分。主实验 latent_token01，V3D 即 D3。原生和显式掩码的分数略有差异，按同一实现的因果对照解释。V3 的单种子结果限原开发集，禁止解封 unseen01 重选，禁止用正式测试集调参。训练前后均核查 latent_audit01/protocol.sha256。U 与更早阶段的研究结论、调度信息均保留作历史记录。

## U 阶段交接

只用物理 GPU 3、4。ulock02 是启动前锁定的版本。主比较 T1C K3 对独立 B0，旧三种子 decision01 与 t101，新两种子 u001。开发集五种子净增 114 题次，不能消除重复筛选偏差。unseen01 的 454 题已按协议一次性评分，主比较净增 94 题次。保留封存，不得追加模型或重复选型。历史见过的测试集、国考、C-Eval、MTR-QA 既有划分都不能改称新留出题。

U1 和 U3 的训练对照看 u101。等算量单遍三种子复验见 u101/reports/matched42-44/。T1C 虽净增 52 题次，区间仍跨零。K2 节省约 11% 批量推理时间，不替换已锁定的 K3。冻结拆分未过门槛，未做 U4 匹配训练。U5 暂停，未开启额外模型。U2 的梯度、表示和干预分别见 ugrad01、u2observe01、u2replay01。冻结回放与新训练、K2 插值与 K4–6 外推、实际耗时和估算 FLOPs 要分开阅读。判断是否继续前先核对进度和停止条件。T 阶段的待验证判断保留为历史记录。

## T 阶段交接

以[进度第 12 节](attention_progress.md#preservation-progress)为准。T0 读取 decision01、transfer01 和 s601 的 27 份原始分数。T1 对照复用已核验的 S4J、S4A，C、D 为前段四层 K1/K3 联合训练，别用 S6 的固定 K2 代替。T3 回放保留完整首步。T2 与 T3F 从同种子的独立 B0 开始，终点固定为继续训练一轮。T2 观察到 K1 下降，已完成 T4C/P 冻结主干对照与 T1C/D 三种子复验。后续优先独立确认 T1C。先确认运行记录和可用卡，再执行[对应命令](attention/runbook.md#t-reproduction)。下文各阶段的卡号、步数和选轮规则只适用于原批次。

所有开发集筛选需同时列浅预算与 B0 的差、深浅净纠错、深预算与 B0 的差、三模型八种正误组合和校准。注意不同种子仍然使用同一批题。不得把离线 Oracle、冒烟、事后改选预算或多次使用的开发集结果视作独立验证。

## S 阶段交接

先读[S 阶段方案](attention/specialization_plan.md)、[完整研究报告](attention/specialization_results.md)及进度末尾。已完成 R3B 与 S1–S6 首轮和入选配对复验，检查点在 `.local/attention/`，本轮已无运行任务。主预算复核可在 LoopLab 下设置操作指南中的环境并执行 `python -B attention/specialization_overview.py --seeds 42 43 44`。禁止重复启动相同目录。沿用用户指定卡 1、2、3，须先查看实时占用。门控、普通双向、纯换评分头和排序调权暂停。下一步优先锁定 S4J/U/A、S6E/H 配方，在独立留出数据上对照 B0、E0，停止用本批 dev 搜索新窗口。

## R 阶段交接

R 阶段历史报告在 `.local/attention/decision01/reports/screen42/` 和 `rank42-44/`。单种子 13 组、B0 与 R3A 三种子均已完成，原序准确率保留 B0。不要再次启动这些目录的训练。稳健性结果见 `permdecision01/reports/screen42.md`、`treeprec01/{R2C,R2D}/s42/report.md`。六窗口和事后校准见 `frozen01/reports/`。已由 S 阶段取代的 R4C、R2CC 不启动。

## 环境与显存

- 新服务器使用仓库根目录的 `.venv/bin/python`，阶段 A 脚本需要 Python 3.11+。按用户分配，将实际存在的物理 GPU 编号作为 [run_on_card.py](../RecurStudy/run_on_card.py) 的第一个参数。直接调用 `gpu_policy.select()` 且未传入物理编号时仍沿用原 2、6 规则。当前只允许**物理 GPU 3、4**，每卡至多一个本项目实验。后续使用这两张卡，旧批次卡号仅供追溯。
- 服务器一次性授权的 GitHub 上传止于 `5808b91`。后续研究保留本地工作区，未经新授权不推送、合并或修改 main。门控方向暂停。优先看 `rank01`、`trace01`、`perm01`、`decision01`。先核对 [R 阶段训练与重载](attention/decision_train.py)和[汇总脚本](attention/decision_report.py)，使用同批确定性 B0、E0，原批次 B0 不作新方案的匹配对照。单种子筛选，再按协议选择是否扩种。
- 按[操作说明](attention/runbook.md#gate-precision)检查现有进程、待执行队列与日志。每个 `run_id/arm/seed` 只安排一个训练进程写入，禁止重复启动。同批次的正式计时固定在同一空闲卡，另记卡号。新批次 `gatepilot01` 的 E0、E5、E6、E7 训练显式指定 `--gate-path P2`，B0 指定 P0。重载由配置恢复精度。勿混用旧批次 `pilot01` 结果。再次汇总使用 `--output-dir` 指定新目录。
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

## 历史 A–D 实验与代码约束

以下描述原始注意力实验。R 阶段的树形掩码、评分方式及联合预算按[新方案](attention/decision_plan.md)和每组 config.json 核对。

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

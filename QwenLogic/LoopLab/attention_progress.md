# 注意力实验进度与交接记录

**Linux 最新进度见[第 14 节](#v3-progress)**　[V3 方案](attention/latent_token_plan.md) · [V3 报告](attention/latent_token_results.md) · [U 阶段记录](#u-progress)　[U 系列计划](attention/short_loop_validation_plan.md) · [独立验证协议](attention/short_loop_holdout.md) · [T 记录](#preservation-progress) ·　[T 阶段方案](attention/baseline_preservation_plan.md) · [实验报告](attention/baseline_preservation_results.md) · [历史记录](#linux-progress)。　按用户最新指定，后续只使用物理 GPU 3、4。每卡至多一个本项目实验。新测时与历史卡 2 记录分开。第 1–10 节是 Windows 迁移前的历史记录，勿重复启动同名批次。

**U 阶段已完成**　[U 阶段报告](attention/short_loop_validation_results.md) · [复现](attention/runbook.md#u-reproduction)。T1C K3 对独立 B0 的五种子配对差在开发集为 +1.460 pp，在 454 道项目内未用逻辑题为 +4.141 pp。后者已封存，后续不做调参或追加评测。

**T 阶段本轮结束**　T1C 主预算 65.109%，对 B0 为 +1.216 pp，区间跨零。保留为独立确认候选。仅开发集，未使用测试集调参。[新增种子与取舍](attention/baseline_preservation_results.md#t1-followup) · [同卡计时](attention/baseline_preservation_results.md#paired-timing)。

**S 阶段已完成**　[实验报告](attention/specialization_results.md) · [复现实验](attention/runbook.md#轮次分工与条件式纠错) · [方案与取舍](attention/specialization_plan.md)。三种子均值最高 S4A 64.362%，与 B0 的配对区间跨零。所有本批任务已结束。

[研究导航](attention/README.md) · [操作指南](attention/runbook.md) · [实验方案](attention_experiment_plan.md) · [交接说明](attention_continuation_prompt.md)

**开发分支**　`feat/attention-experiments`，本机从 ahzyang/qwen-loop-logic 拉取，未合并 main。

## 1　当前研究阶段

阶段 A（注意力机制优化）代码实现、11 项验收测试、真实模型全量 preflight、
B0/E0/E1/E2/E3 与 E7 低显存冒烟测试全部通过。
**2026-12-15 07:59 UTC 按用户要求暂停本地训练并准备迁移到 Linux 训练服务器运行。**
本机 `pilot01` 仅完成 B0 约 10 个更新（无 `best.pt`、无 `train.json`），**不是有效实验结果**，服务器上请用新的
`run_id`（例如 `server01` 或服务器全新目录下的 `pilot01`）重新开始。
后续阶段 A–D 的完整运行交接命令见第 10 节。

## 2　环境核查结果

| 项目 | 结果 |
|---|---|
| 操作系统 | Windows 10.0.26200 x64（Git Bash） |
| GPU | AMD Radeon RX 9070 XT，显存 15.92 GiB（ROCm 后端，`torch.cuda` 可用） |
| 系统内存 | 约 16 GB（`TotalVisibleMemorySize` 16,117,600 KB） |
| Python | 3.12.10（项目 `.venv`，通过 `.venv/Lib/site-packages/rocm_torch.pth` 复用 `D:\ai\envs\pytorch-rocm` 的 ROCm PyTorch） |
| PyTorch | 2.13.0+rocm10.1.0（原训练环境为 2.11.0+cu128；ROCm 版本不同，已记录） |
| Transformers | 5.16.1（与原环境一致） |
| NumPy | 2.2.6（与原环境一致） |
| 基座模型 | `QwenLogic/model/` 已下载，8 个文件大小与 SHA-256 全部匹配 `QwenLogic/repo.json` |
| 中文题库 | `QwenLogic/data/{train,dev,test}_zh.txt` 已下载，SHA-256 匹配 `QwenLogic/data/source.json`；`corpus.load()` 得 12,126 / 1,562 / 1,594；dev/test 的 ID 与 gold 与 `data/eval_index.csv` 逐行一致 |
| 历史缓存 | 无 `QwenLogic/cache/dev.pt`；已用原生 Qwen3 生成新实验目录开发集参考 `.local/attention/reference/dev_native.npz` |
| Git | 起点 `3f48dcc`；开发分支 `feat/attention-experiments` |

说明：原训练服务器使用 Linux + NVIDIA 物理 GPU 2/6 策略（`gpu_policy.py`）。
本机为 Windows + ROCm；`attention_model.select_device()` 仅在 Linux 且存在 `nvidia-smi` 且非 HIP 时
调用原 `gpu_policy.select()`，未修改共享服务器策略。

## 3　已完成代码文件

| 文件 | 说明 |
|---|---|
| `attention_masks.py` | 纯 torch 掩码：`valid_key_mask`（[B,1,1,L] 布尔，True=可读）、`causal_mask`、`bidirectional_for_round`、`round_mask` |
| `attention_model.py` | `AttentionDamped` 继承 `Damped`，路线表 `ARM_SPECS`（B0/E0–E7）、模式选择、轮次条件、o_proj 前置头门控钩子、显式 eager 参考路径、设备/数据工具、`predict_budgets` |
| `attention_train.py` | 统一 CLI：`--preflight`、`--smoke`、正式训练；配置校验、参数量断言、配对随机种子/微批、开发集选权重、详细元数据、显存保护 |
| `attention_eval.py` | 严格加载 `config.json`/`best.pt`，核对 state_dict 键与共享层身份，按预算独立完整前向计时并写 NPZ/JSON |
| `attention_report.py` | 纯 CPU（NumPy）：按 `eval_index.csv` 校验题号/标签/预算轴，指标、配对 bootstrap、错误转移、`summary.json`/`predictions.csv`/`report.md` |
| `test_attention.py` | 11 项验收测试，覆盖掩码真值、后文干预、填充隔离、路径与 SDPA 标志、共享权重/参数数、初始等价、显式参考、梯度/新增参数更新、保存加载、评测链路拒绝错配 |

所有新产物统一写入仓库根目录 `.local/attention/<run_id>/<arm>/s<seed>/`（`.local/` 已被 `.gitignore` 忽略），
未修改历史 `runs/`、`summary.json`、`predictions.csv`。

## 4　已验证结论

### 4.1 单元测试（`python -m unittest -v test_attention`）

11 项全部通过（`ATTENTION_TEST_REAL=1` 时含真实模型配置/分词器/模板静态检查）：

- **掩码真值**：ends=[2,4]、L=5 时 B 首行仅前 3 个 Key 可见，次行全开；C 保持下三角；每行至少可见一个 Key。
- **后文干预**：CPU FP32 微型 Qwen3（28 层）上，E0 前部位置每轮均不变；E2 首轮即变化；E3 首轮不变、第二轮起变化。
- **填充隔离**：改变右填充 token 值（0 vs 61）及单题 vs 混批，有效输出在 `atol=1e-5, rtol=1e-5` 内一致。
- **路径与 SDPA 标志**：E3 K=3 共 48 次层调用（9 前缀 + 30 中间 + 9 后缀）；SDPA 实际参数：28 次因果调用 `is_causal=True, attn_mask=None`，20 次双向调用 `is_causal=False, attn_mask=[B,1,1,L] bool`（不展开为 [B,H,L,L]）；中间层对象跨轮为同一身份。
- **共享权重与参数数**：E4/E5 新增 12,288（Qwen3-0.6B），E6 新增 640，E7 新增 12,928；新增参数零初始化、门值初始恒为 1；state_dict 中共享层只保存一份。
- **初始等价**：E3 K=1 == E0 K=1；E4/E6 == E0；E5/E7 == E3（K=1、K=3）；E1 K=1 == E2 K=1；E0 K=1 == 顶层 Qwen3 原生前向。
- **显式参考**：微型 FP32 上 E1/E2/E3 与 eager 参考差 < 1e-5；真实 BF16 上 FP32 抽查差约 5e-5（logits 量级 24）。
- **梯度/新增参数/保存加载**：E7 K=4 损失有限、梯度有限且非零；新增 4 个参数张量均有非零梯度并更新；门控缩放数学与 o_proj 前置钩子一致；保存后加载到另一份底座严格通过且 logits 一致；错配路线严格加载被拒绝。
- **评测链路**：错置题号顺序、错置标签、预算轴长度/路线预算顺序错配、轴转置、NaN 均被拒绝；相同预测自比较净差 0、改对 0、改错 0、答案变化率 0；输出文件与列名完整。

### 4.2 真实模型 preflight（`.local/attention/check01/preflight.json`）

- 模型规格：28 层、hidden 1024、16 查询头 / 8 KV 头、head_dim 128、sliding_window=None、全 full_attention、tie_word_embeddings=True、词表 151936；基座可训练参数 596,049,920。
- A–D 编码 32–35；prompt 与原 `extract.prompt` 一致（非 thinking 模式为空 `<think>\n\n</think>` 块）。
- 1562 道开发集上 E0 初始 K=1 logits 与原生参考最大绝对差 **0.0**。
- E1/E2 强制因果旁路 vs 原生差 0.0；双向路径 vs 显式 eager 参考最大差 0.47（logits 最大幅值 30.5，相对差 1.54%，阈值 5%），同路径重复误差 0.0。FP32 抽查确认实现精确等价，BF16 差异来自 SDPA/math 内核数值路径。
- E3 K=3 trace：30 次中间层调用，轮次 0 全因果 mask=None，轮次 1/2 全双向 `[B,1,1,L]` torch.bool；层身份共享；总层调用 48。

### 4.3 显存事故与微批缩放决策

**事故**：`smoke01` 使用原始微批（`micro_scale=1.0`）时，PyTorch ROCm 峰值分配达 18.2–18.5 GiB，
超过 15.92 GiB 显存；Windows/ROCm 回退共享内存叠加 16 GB 系统内存导致电脑卡死重启。
B0/E1 的 smoke01 结果保留在 `.local/attention/smoke01/`（重载均 0.0，但不再使用该配置）。

**机制与实测**：`micro_scale` 只把每个优化更新批次再切成更小微批（梯度累积更细）；
有效批次、更新次数（801）、数据顺序、K 采样 RNG、优化器/学习率/损失全部不变，只有浮点求和顺序微差。
本机在含优化器状态的条件下实测单更新耗时与峰值：

| micro_scale | 微批数/更新（均值模拟） | K=1 更新耗时 | 峰值显存 | 备注 |
|---:|---:|---:|---:|---|
| 0.05 | 46 | ~2.5 s | 9.8 GiB | 过碎，慢 |
| 0.10 | 27 | ~1.0 s | 10.6 GiB | 稳定 |
| 0.15 | 18 | ~0.9 s | 11.3 GiB | 稳定 |
| 0.20 | 13 | ~0.78 s | 12.0 GiB | **选定**：速度与显存平衡 |
| 0.25 | 9 | ~1.74 s | 12.9 GiB | 触发显存吃紧降速 |
| 1.00 | 2.5 | — | 18.2+ GiB | 卡死风险 |

**最终统一配置**：所有配对组统一 `--micro-scale 0.2`（K=4 约 1.96 s/更新，峰值约 12.0 GiB）。
代码增加显存保护：显存 < 18 GiB 且 `micro_scale > 0.25` 直接拒绝启动。
此外 `_micro_update` 在优化器步进后立即 `opt.zero_grad(set_to_none=True)` 释放 FP32 主梯度（约 2.38 GiB）。

### 4.4 最终配置冒烟（`run_id=smoke04`，`micro_scale=0.2`）

| 路线 | 2 更新耗时(s) | 峰值显存(GiB) | 重载 max diff | state_dict 键一致 | 新增参数梯度/更新 |
|---|---:|---:|---:|---|---|
| B0 | 7.412 | 10.616 | 0.0 | True | — |
| E0 | 8.609 | 11.930 | 0.0 | True | — |
| E1 | 7.275 | 10.642 | 0.0 | True | — |
| E2 | 8.468 | 12.020 | 0.0 | True | — |
| E3 | 8.550 | 11.991 | 0.0 | True | — |
| E7（附加验证） | 8.838 | 12.093 | 0.0 | True | 4 个新增张量均有非零梯度，参数变化 1.67–2.00e-5 |

另保留低缩放验证：`smoke02`（0.1，5 路线全过，峰值 10.18–10.69 GiB）、`smoke03`（0.25，B0/E3 过，
E3 峰值 12.04 GiB）。冒烟结果均标记 `smoke=True`，报告脚本拒绝纳入正式统计。

## 5　已完成的实验

### 5.1 正式训练

**已暂停**：本机 2026-12-15 07:58:35 UTC 启动 `pilot01`（seed 42，B0→E0→E1→E2→E3，`micro_scale=0.2`），
07:59 UTC 按要求停止。仅 B0 运行约 10 个更新，留下 `.local/attention/pilot01/B0/s42/config.json`
与 `.local/attention/pilot01/logs/pilot.log`；无 `best.pt`/`train.json`，不计入任何结果。
该目录不要续训；服务器上使用新 `run_id` 重新训练配对组。

### 5.2 历史失败/中断记录

- `smoke01`：`micro_scale=1.0` 显存/内存超限导致整机卡死；B0/E1 完成，E0/E2 仅留下空目录。
- 原测试对 prompt 断言“不含 `<think>`”与 Qwen3 `enable_thinking=False` 模板实际行为不符，已改为核对空 think 块后缀。
- 真实 BF16 双向参考阈值原 0.25 过严，已改为相对阈值 5% 并记录绝对差/重复误差（FP32 已确认精确等价）。

## 6　当前最佳方案

尚无训练后模型指标；代码与验证链路已就绪。待 `pilot01` 开发集结果比较 B0/E0/E1/E2/E3。

## 7　已发现的问题

1. 本机 15.92 GiB 显存 + 16 GB 系统内存；必须使用 `--micro-scale 0.2`（配对组一致），且代码已加保护。
2. 无原 `cache/dev.pt`；已生成 `.local/attention/reference/dev_native.npz`。
3. 本机 ROCm PyTorch 2.13 与原服务器 CUDA 2.11 不同，全部组在本机同环境配对比较。
4. ROCm 下 K=1 单更新约 0.78–0.9 s、K=4 约 1.96 s，5 组完整训练预计约 1.3–1.5 小时，需关注显存余量。

## 8　后续建议与下一条命令

1. 启动阶段 A seed 42 正式训练 `pilot01`（后台运行，日志 `.local/attention/pilot01/logs/pilot.log`）。
2. 五组完成后对 dev 逐组独立评测（`attention_eval.py --split dev`），生成 `attention_report.py --split dev --seeds 42 --arms B0 E0 E1 E2 E3`。
3. 按主比较 E3 − E0、E3 − B0、E1 − B0、E2 − E1 及自身 K3 − K1 决策：是否锁定并扩展种子 43/44，或进入阶段 B（E4/E5）。

下一条可执行命令（在 `D:\loop\QwenLogic\LoopLab`，Git Bash）：

```bash
export PYTHONPATH="../RecurStudy:..:../DepthStudy" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
mkdir -p ../../.local/attention/pilot01/logs
for arm in B0 E0 E1 E2 E3; do
  ../../.venv/Scripts/python.exe attention_train.py --arm "$arm" --seed 42 --micro-scale 0.2 --run-id pilot01 \
    >> ../../.local/attention/pilot01/logs/pilot.log 2>&1
done
```

## 9　需要后续接手者注意

- 不得直接运行旧 `inner.py` / `budgets.py` / `analyze.py` 向历史 `runs/`、`summary.json`、`predictions.csv` 写入。
- 训练目录非空时默认拒绝覆盖；更改协议或训练代码需换 `run_id` 重跑配对组。
- 当前仅 seed 42 开发集筛选；测试集在锁定协议前不得用于调参。
- 评测默认只评 dev；`--split test` 仅在锁定协议后使用。
- E4–E7 的机制干预（条件置零、轮次错位、门值置 1、轮次线性探针）尚未实现独立脚本，待阶段 B/C 训练后补充。

## 10　服务器迁移与重跑清单

**代码来源**：本地分支 `feat/attention-experiments`（最新提交见 `git log`）；也可使用
`.local/handoff/attention_experiments.patch` 或 `attention_code.zip`（见交接目录）。
**需要随代码同步到服务器的私有输入**（未入 Git，`.gitignore` 忽略）：

- `QwenLogic/model/`：对话版 Qwen3-0.6B 的 8 个文件（约 1.54 GB；SHA-256 与 `QwenLogic/repo.json` 一致）
- `QwenLogic/data/{train,dev,test}_zh.txt`：中文 LogiQA 2.0 三个划分（约 12 MB；SHA-256 与 `QwenLogic/data/source.json` 一致）

**不需要同步**：`.venv/`（Windows ROCm 环境）、`.local/`（本机冒烟/pilot 临时产物）。服务器 preflight 会在
`.local/attention/reference/dev_native.npz` 重新生成原生开发集参考分数；若服务器有原 `QwenLogic/cache/dev.pt` 也无需改动。

**服务器环境**（原训练机配置：Linux、Python 3.10.20、torch 2.11.0+cu128、transformers 5.16.1、
numpy 2.2.6、RTX 5090 32 GiB；共享机仅使用物理 GPU 2 或 6，由 `run_on_card.py` 指定）。
本代码在 `select_device()` 中仅当 Linux + 存在 `nvidia-smi` + 非 HIP 时调用原 `gpu_policy.select()`，
不修改共享机策略。

**显存与 `micro_scale`**：

- 32 GiB 服务器（RTX 5090）：使用默认 `--micro-scale 1.0`（与原方案/原实验峰值约 22.9 GiB 一致）。
- 24 GiB 级别卡：所有配对组统一 `--micro-scale 0.5`（代码会拦截 <26 GiB 且 >0.5 的设置）。
- <20 GiB 卡：所有配对组统一 `--micro-scale <= 0.25`（本机 15.92 GiB 用 0.2，峰值约 12.0 GiB）。

**服务器执行顺序**（从仓库根目录进入 `QwenLogic/LoopLab`，Bash）：

```bash
set -e
cd QwenLogic/LoopLab
export PYTHONPATH="../RecurStudy:..:../DepthStudy"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
card() { python ../RecurStudy/run_on_card.py 2 "$@"; }   # 物理卡 2；另一张卡可改 6

python -m unittest -v test_attention
card attention_train.py --preflight --run-id check01
for arm in B0 E0 E1 E2 E3; do
  card attention_train.py --arm "$arm" --seed 42 --smoke --run-id smoke01
done

# 阶段 A seed 42 开发集初筛（32 GiB 卡默认 micro_scale=1.0；小显存卡按上面统一加 --micro-scale）
for arm in B0 E0 E1 E2 E3; do
  card attention_train.py --arm "$arm" --seed 42 --run-id pilot01
  card attention_eval.py --arm "$arm" --seed 42 --split dev --run-id pilot01
done
python attention_report.py --run-id pilot01 --split dev --seeds 42 --arms B0 E0 E1 E2 E3

# 看 dev 结果后，再按方案决定是否扩展种子 43/44 或进入阶段 B（E4/E5）：
# card attention_train.py --arm E4 --seed 42 --run-id pilot01
# card attention_train.py --arm E5 --seed 42 --run-id pilot01
# card attention_eval.py --arm E4 --seed 42 --split dev --run-id pilot01
# card attention_eval.py --arm E5 --seed 42 --split dev --run-id pilot01
# python attention_report.py --run-id pilot01 --split dev --seeds 42 --arms B0 E0 E1 E2 E3 E4 E5
```

说明：`attention_train.py --preflight` 会失败退出并给出缺项提示，直到模型与三个中文数据文件齐全且 SHA-256 正确；
`attention_eval.py` 默认只评 dev，锁定协议后才用 `--split test`。冒烟与正式训练目录名不能相同；
非空训练目录默认拒绝覆盖。

<a id="linux-progress"></a>

## 11　Linux 服务器接手（2026-12-15 08:16 UTC）

**最新状态**　门控方向暂停。decision01 已完成 13 组单种子初筛、B0 与 R3A 三种子复验、四序诊断、树形精度与冻结窗口回放。S 阶段以[新方案](attention/specialization_plan.md)为准。三卡追加 E0、R3B 的种子 43、44，并开始 S1A。保留 B0，未用测试集调参。见[研究结论](attention/findings.md)与[新方案](attention/decision_plan.md)，运行记录及接手命令见第 11 节末尾。

本节及后续记录优先于上文 Windows 状态。最初在 Aosora57 仓库未找到目标代码，单测和预检均缺入口。已从 ahzyang/qwen-loop-logic 拉取 feat/attention-experiments 并核对 dfbe2bc04a1f9fe7b849ef8f4a2550089e552cc6，检出时工作区干净。历史四阶段 CPU 复核通过，无旧 dev.pt 或旧训练权重。独立 SHA-256 核验模型 8/8 和题库 3/3 均通过（预检脚本本身仅对题库算散列，模型记录大小）。排重后 12126/1562/1594。

物理 GPU 2 为 RTX 5090，PyTorch 可见 31.36 GiB，驱动 580.105.08，CUDA 运行时 12.8。临时环境 Python 3.12.9、torch 2.8.0+cu128、Transformers 4.56.1、NumPy 2.2.6。沿用第 10 节环境变量及 card 函数。ATTENTION_TEST_REAL=1 python -m unittest -v test_attention 通过 11/11。card attention_train.py --preflight --run-id check01 在 E1/E2 强制因果对原生最大差 0.754642 超出 0.05 处中止。日志位于仓库根 .local/attention/check01/{unit,preflight,install}.log。正在独立 .venv 对齐 Transformers 5.16.1，下一步重跑上述两条命令。冒烟、正式训练未启动，所有收益假设未验证。

### 11.1　服务器预检通过（08:18 UTC）

从 LoopLab 执行 `export PATH="$PWD/../../.venv/bin:$PATH"` 并沿用第 10 节设置。项目 .venv 继承 deepseek-ocr-eval 的 Python、torch、NumPy，安装 transformers==5.16.1 及依赖，未修改共享包。torchao 可选 C++ 扩展不兼容，未使用。重跑 11/11 项通过，check01/preflight.json 通过。日志 check01/unit516.log、preflight516.log。未改训练代码或阈值。E0 K1 对新建 reference/dev_native.npz 全 dev 最大差 0，E1/E2 强制因果差 0，双向显式参考最大差 0.59669，相对 1.966%，重复差 0。E3 K3 共 48 层调用，三轮双向调用为 0/10/10，十层对象共享。

已启动第 10 节五组 smoke01（seed 42，micro_scale=1.0），日志 .local/attention/smoke01/logs/<arm>.log。每组两次更新，检查重载、有限损失和梯度后自动按第 10 节运行 pilot01 训练、dev 评测和报告。出现失败即停止。仅进度文档有跟踪变更，故配置中的 dirty 为 true。

### 08:21 UTC　五组冒烟通过，阶段 A 已启动

smoke01 每组严格重载差均为 0，键一致，损失和梯度有限。B0/E0/E1/E2/E3 训练峰值分别为 18.087、21.647、18.381、22.131、22.010 GiB。冒烟不纳入正式统计。pilot01 正在训练 B0，seed 42，统一 micro_scale=1.0，267 批/epoch，3 epoch，801 更新，2,492,412 训练 token。已核实配置 UUID 与物理卡 2 相同，所有后续任务仅用该卡。日志 .local/attention/pilot01/logs/<arm>.train.log 和 <arm>.dev.log。下一条队列命令为 `card attention_eval.py --arm B0 --seed 42 --split dev --run-id pilot01`，无需手工重复执行。

### 08:27 UTC　B0 完成，E0 训练中

pilot01/B0/s42 已完成 801 更新，选 epoch 3。独立 dev K1 命中 990/1562（63.3803%），NLL 1.967887，Brier 0.654066，训练 255.907 s，峰值 22.509 GiB，推理 1.7632 ms/题。通过单组复核。epoch 1→3 准确率上升但 NLL 和 Brier 变差。下一步队列执行 `card attention_eval.py --arm E0 --seed 42 --run-id pilot01 --split dev`。

新增 attention/ 目录集中研究导航、操作指南、GPU 2 启动脚本和只读复核工具。根 README 与交接说明已更新，原训练、评测、统计实现保持不变。新脚本只做 CPU 测试及预览，当前 pilot01 沿用第 10 节手工队列。

### 08:35 UTC　E0 完成，按最新要求改用卡 2、3 并行

E0 选 epoch 2，K3 为 994/1562（63.6364%），NLL 1.197272，Brier 0.560756，训练 379.263 s，峰值 22.909 GiB，推理 2.9680 ms/题。K1 987 题。已单组复核。主比较待五组报告。

原共享启动器仅允许 2/6。新增 attention/run_on_gpu.py 仅对本进程的注意力任务选卡时临时指定 2/3，不改共享策略文件。卡 3 为同型号空闲 RTX 5090，`python attention/run_on_gpu.py 3 attention_train.py --preflight --run-id check03` 已通过，因果差 0，双向相对差 1.966%。卡 2 继续 E1、E2，卡 3 执行 `python attention/run_on_gpu.py 3 attention_train.py --arm E3 --seed 42 --run-id pilot01`，日志 pilot01/logs/E3.gpu3.train.log。所有组 dev 独立评测仍统一物理卡 2。原串行队列包含 E3，已有目录保护会阻止重复训练，后续须单独执行 `card attention_eval.py --arm E3 --seed 42 --split dev --run-id pilot01` 并汇总复核。

### 08:39 UTC　E1 完成，原启动器已支持显式指定物理卡

E1 选 epoch 3，独立 dev 985/1562（63.0602%），NLL 1.903180，Brier 0.643671，训练 264.915 s，峰值 22.803 GiB，推理 1.8130 ms/题。卡 2 运行 E2，卡 3 运行 E3。最新授权后更新了 RecurStudy/run_on_card.py 和 gpu_policy.py，显式传入的物理卡号按 nvidia-smi 唯一 UUID 解析。无显式参数的 select() 保持原 2/6 默认范围。临时入口已删除，E3 原进程不受影响，后续统一用 `python ../RecurStudy/run_on_card.py 3 attention_train.py --help` 形式。run_stage_a.sh 支持 --gpu，默认 2。5 项选卡测试、卡 3 帮助命令、预览及 verify_results.py --full 通过。STUDY.sha256 已同步代码、文档和测试项。

### 08:48 UTC　阶段 A seed 42 已复核，扩展双卡复验

五组均完成训练与卡 2 独立 dev 评测。E2 选 epoch 3，1004/1562（64.2766%），E3 选 epoch 2，1000/1562（64.0205%）。卡 3 的 E3 先训完，旧队列到达 E3 时非空目录保护按预期拒绝重复写入（logs/E3.train.log），有效训练日志为 logs/E3.gpu3.train.log。已单独运行 E3 dev、按第 10 节生成报告、执行 python attention/verify_pilot.py 成功。详见 [研究结论](attention/findings.md) 和本地 .local/attention/pilot01/{report.md,summary.json,predictions.csv,logs/verify.log}。所有正式评测只用 dev。

E3−E0 +0.3841 pp（95% 区间 −1.5995 至 +2.3121），E3−B0 +0.6402 pp，不能认定稳定增益。E2−E1 +1.2164 pp 但区间跨零，E2 自身 K3−K1 +1.4725 pp，值得复验。决定先补齐 B0/E0/E3 及探索性 E2 和对应 E1 的 43、44，暂不正式训练 B/C。

补充冒烟用卡 3、seed 42、smoke01、micro_scale=1.0。E4/E5 两项重载差 0，训练峰值 21.646/22.010 GiB，条件参数有更新。E6 第一更新在 float(grad) 同步时报 CUDA illegal memory access，异步错误来源未定位，见 .local/attention/smoke01/logs/E6.log。E7 因队列停止未运行。后续有空槽时使用新目录重试，保留原失败记录。

双卡调度器 PID 278855，命令及恢复说明见 [调度手册](attention/dispatch.md)。主日志 .local/attention/pilot01/logs/replication.log，分组日志 logs/dispatch-xq_tyxmr/。一调度进程、最多两个实验进程，卡 3 连续训练，卡 2 优先 dev，待训任务耗尽时允许空闲。启动命令如下，运行期间不要重复启动。

```bash
python -u attention/dispatch.py --run-id pilot01 --arms B0 E0 E3 E2 E1 --seeds 43 44 --micro-scale 1.0
```

后续先保留单种子报告，再生成独立三种子报告。模型代码、训练超参数和预算未改。此批日志中的 Git dirty 包含文档、选卡和调度代码。

### 09:11 UTC　seed 43 完成

pilot01 五组 seed 43 均已完成 801 次更新和 dev 独立评测，卡 3 在 E0 后直接接续 E2，再转入 seed 44。卡 2 负责全部 dev。seed 44 的 B0 已训完，E0、E3 正在并行，余下 E2、E1 在同一队列中。未进行测试集评测。下一步核对全部 15 个检查点、选权重指标与预算，在独立目录生成三种子报告。

### 09:27 UTC　三种子复验完成，E6/E7 修复验证完成

- 调度器已正常退出，无在途任务。pilot01 的 15 组全部完成，均为 micro_scale=1.0，seed 42、43、44，卡 2 独立计时。seed 42 报告保留原位，43、44、42–44 报告在 pilot01/reports/dev-{43,44,42-44}/pilot01/，组目录为指向原产物的链接。每个种子均通过 verify_pilot.py，汇总 CSV 65,604 行、18 项比较的改对、改错、换答率均已复算。
- 详见[研究结论](attention/findings.md)。主比较 E3−E0 为 −0.0427 pp，95% 区间 [−1.22,+1.16]，E3−B0 为 −0.7256 pp。保留 B0。各循环组同一权重 K3 均值高于 K1，但没有超过 B0。E3 在主预算的概率指标最佳，泛化性未知。未运行测试集评测。
- 卡 3 开启 CUDA_LAUNCH_BLOCKING=1 重现 E6 错误，定位到 torch._foreach_copy_，日志 gatecheck01/E6.log。仅 E6/E7 改为逐张量 copy_，其余保持原回写路径。根因未进一步定位到具体 CUDA 内核。新 run_id gatecheck02，seed 42，原始微批。E6 卡 3、E7 卡 2 均完成两次更新，新增参数有更新，重载差均为 0，训练峰值分别 22.132 和 22.496 GiB。日志 gatecheck02/{E6,E7,unit}.log。12 项注意力测试、6 项调度与复核测试、5 项选卡测试均通过。
- 后续优先检验 E4/E5 轮次编码。未启动正式阶段 B/C。先按下方命令预览，确认任务分配后去掉 --dry-run。若另改训练协议，换新 run_id 并补齐配对基线。

```bash
python attention/dispatch.py --run-id pilot01 --arms E4 E5 --seeds 42 --micro-scale 1.0 --dry-run
```

### 09:27 UTC　卡 2、3、4 并行筛选

用户指定三卡并行。启动前 3 张 RTX 5090 均无计算进程，空闲显存分别 32091/32091/32088 MiB。阶段 B 的 E4、E5 分别用卡 2、3，阶段 C 的独立 E6 用卡 4，先在卡 4 执行 check04 预检，成功后才训练。不启用组合 E7。沿用 pilot01 seed 42，micro_scale=1.0，BF16，801 更新，K3 选权重。三条独立命令直接经原启动器运行，不另开调度进程。相对仓库根的日志为 .local/attention/check04/preflight.log 和 .local/attention/pilot01/logs/E{4,5,6}.s42.gpu{2,3,4}.train.log。

```bash
python ../RecurStudy/run_on_card.py 2 attention_train.py --arm E4 --seed 42 --run-id pilot01 --micro-scale 1.0
python ../RecurStudy/run_on_card.py 3 attention_train.py --arm E5 --seed 42 --run-id pilot01 --micro-scale 1.0
python ../RecurStudy/run_on_card.py 4 attention_train.py --preflight --run-id check04 && python ../RecurStudy/run_on_card.py 4 attention_train.py --arm E6 --seed 42 --run-id pilot01 --micro-scale 1.0
```

各组训练完成后在卡 2 逐组运行 `card attention_eval.py --arm E4 --seed 42 --split dev --run-id pilot01`（分别替换为 E4、E5、E6），对照同 seed 的 E0 和 E3，在独立报告目录汇总。

### 09:35 UTC　按用户要求追加 E7

E4、E5、E6 分别在卡 2、3、4 训练结束，分别选 epoch 2、2、3。卡 2 已完成 E4 独立评测，正在按顺序评测 E5、E6。卡 3 完成 E5 后接续 `python ../RecurStudy/run_on_card.py 3 attention_train.py --arm E7 --seed 42 --run-id pilot01 --micro-scale 1.0`，日志 logs/E7.s42.gpu3.train.log。E7 由用户指定追加，不按 E5/E6 表现筛选。下一步卡 2 评测 E7，按同种子对照，保留旧报告。

### 09:44 UTC　阶段 B、C 单种子筛选完成

E4–E7 均完成 801 次更新，卡 2 独立评测 dev。E7 卡 3 选 epoch 3，训练 403.0 s，峰值 23.85 GiB。K3 命中数依次 982、996、995、996。新增参数分别 12288、12288、640、12928。每组已核对 best.pt 哈希、所选 epoch 正确数及原始 K3 logits，未评测 test。所有进程结束。

同 seed 42 的 B0 和 E0–E7 统一报告保存在 .local/attention/pilot01/reports/dev-all-42/pilot01/，各组目录链接至原产物，使用 attention_report.py --base-dir ../../.local/attention/pilot01/reports/dev-all-42 --run-id pilot01 --split dev --seeds 42 --arms B0 E0 E1 E2 E3 E4 E5 E6 E7。未覆盖原报告。日志为 pilot01/logs/<arm>.s42.{dev,probe}.log。用 python ../RecurStudy/run_on_card.py <卡号> attention/intervene.py --run-id pilot01 --arm <组别> --seed 42，E6 用卡 4，其余卡 2。新增验证结果见各组 interventions.json。

E7−E5 0.00 pp，E6−E0 +0.064 pp，配对区间均跨零。E6、E7 的 K3 门值转 BF16 后各 480/480 等于 1，门控反序与置 1 均未改变 logits。E7 条件置零净少答对 7 题。详见研究结论。暂不扩展该配方，后续先验证新门控方案的实际缩放。查看本次结果可从 LoopLab 运行 `cat ../../.local/attention/pilot01/reports/dev-all-42/pilot01/report.md`。

### 10:34 UTC　下一轮门控精度计划

已复核 pilot01/E6、E7 的 s42/interventions.json，两个检查点各 480 个门值转成 BF16 后全部为 1。已写入[门控精度修复与复验计划](attention/gate_precision_plan.md)，并在根 README 与研究导航增加入口。本次仅整理计划，未改训练实现，未启动新实验。下一步拟先复现旧路径并对冻结权重做分层对照，验证信号能传至最终选项分数后再安排短跑和正式配对训练。

### 10:43 UTC　门控精度修复启动，64 题诊断完成

环境沿用项目 .venv，Python 3.12.9、torch 2.8.0+cu128、transformers 5.16.1、numpy 2.2.6，分支 feat/attention-experiments，HEAD dfbe2bc，含本地未提交改动。已复核模型 8/8、题库 3/3 和 pilot01 E6/E7 文件哈希，见 .local/attention/gateprobe01/logs/inputs.log。P0 保留原实现，P1 投影前降精度，P2 局部 FP32 投影，P3 与 P3BF 分别用 FP32 与 BF16 投影增量。E6 卡 2 与 E7 卡 3 已完成训练集前 64 题的固定权重诊断。命令为 `python ../RecurStudy/run_on_card.py 2 attention/probe_precision.py --arm E6 --run-id gateprobe01 --split train`，E7 替换卡号和组名。按同一方式正在运行 --split dev，卡 4 复查原生 preflight。结果位于 gateprobe01/<arm>/s42/{train,dev}.json，日志位于 gateprobe01/logs/。

P0、P1 置 1 差均为 0。P3 的增量在合并前与 FP32 参考的余弦均值 >0.9999，但最终量化后的投影差相对 P2 的余弦均值仅 E6 0.0423、E7 0.0392。P2 置 1 时最大选项分数差 0.1846/0.2366，同路径重复误差为 0。依照训练样本信号选择 P2，正式比较时 E0/E5 固定 1 同精度运行。下一步完成 dev 与数值检查，再测冒烟和 32 更新。

### 10:50 UTC　门控信号通过验证，正式重训开始

gateprobe01 的卡 4 原生预检通过，1,562 题因果参考与强制因果差均为 0。旧 E6、E7 K3 全 dev 逐值复现，P0、P1 同路径置 1 对最终选项分数的影响为 0。P2 置 1 的最大绝对差分别 0.6487、0.5501，换答 14、17 题，重复差均为 0。P2 固定 1 对 P0 的最大差为 0.4474、0.5484，故须重训同精度对照。未据 dev 命中数选择精度。

- CPU 测试通过 12 + 25 + 5 项，见 gatesmoke01/logs/cpu-tests.log。设置 ATTENTION_TEST_REAL=1，依次运行 `python -B -m unittest -v test_attention`、`python -B -m unittest discover -v -s attention -p 'test_*.py'`、`python -B -m unittest discover -v -s ../RecurStudy -p test_gpu_policy.py`。
- gatesmoke01 的 B0/E0/E5/E6/E7 两次更新通过，循环组覆盖 K1、K4，B0 仅 K1。所有重载最大误差为 0，新增参数均有梯度和更新，峰值 18.087–23.957 GiB。gateshort01 的 E0、E6、E7 完成前 32 次更新，重载误差为 0。固定训练集前 64 题，E6/E7 第 0 步差均为 0，第 1、8、16、32 步置 1 选项分数差均高于零重复噪声，第 32 步最大差分别 0.25874、0.14146，E0 全程为 0。短跑最高 25.127 GiB。这两批均不纳入统计。
- 正式 gatepilot01 从基座重训，统一 seed 42、micro_scale 1.0、3 epoch、801 更新，E0 固定 1、E6 学习门控，均 P2，B0 保留 P0。卡 2/3/4 顺序启动 E0/E6/B0。卡 3、4 分别续接 E7、E5。只在卡 2 串行计时 dev，各阶段日志在 .local/attention/<run_id>/logs/<arm>.s42.<任务>.gpu<卡号>.log。未启动 test。

在 LoopLab 目录按所列组与卡号替换相应变量。诊断训练另加 --smoke 或 --short 并分别指定 gatesmoke01、gateshort01。正式评测后，E6 和 E7 分别做同权重干预。

```bash
python ../RecurStudy/run_on_card.py "$gpu" attention_train.py --micro-scale 1.0 --gate-path "$path" --arm "$arm" --seed 42 --run-id gatepilot01
card attention_eval.py --split dev --arm "$arm" --seed 42 --run-id gatepilot01
card attention/intervene.py --arm "$arm" --seed 42 --run-id gatepilot01
python attention_report.py --run-id gatepilot01 --split dev --seeds 42 --arms B0 E0 E5 E6 E7
```

### 10:55 UTC　B0 重训完成，卡 4 接续 E5

gatepilot01/B0/s42 选 epoch 3，训练时 dev 984/1,562，旧 pilot01 同种子为 990。比较两份 config.json，旧有字段除运行编号、执行信息外一致，GPU 型号和软件版本相同，物理卡分别为旧 2、新 4。第 1 次更新两份日志均记录 loss 2.5849，梯度范数已分别为 374.919 与 374.864。不能从这些记录单独定位差异来源。相同训练种子未实现跨批次逐值一致。本轮仅与新批次 B0 比较，后续按计划做独立重载。

B0 卡 4 退出后同卡启动 E5 P2，E0、E6 在卡 2、3 进入第 3 epoch。下一步卡 2 依次重载 E0、B0、E6，卡 3 续接 E7。已在 gatepilot01/repro/ 保存 HEAD、脚本差异、新增脚本归档与 SHA256SUMS，哈希复核通过。

### 10:59 UTC　E6 主比较未通过追加种子条件

gatepilot01 的 B0、E0、E6 均完成 801 次更新，已在卡 2 独立重载并通过报告的精度、权重与训练指标校验。E0 选 epoch 2，K3 1,006/1,562，E6 选 epoch 3，K3 987/1,562。E6−E0 为 −1.2164 pp，题干配对 95% 区间 [−3.1430,+0.7024]，改对 106、改错 125、换答率 20.4866%。E6 相对 B0 为 +0.1921 pp，区间 [−1.9859,+2.3122]。

卡 2 对 E6 的同权重干预逐值复现 K3，重复误差为 0。置 1 的最大选项分数差 1.04524，16 题换答，净多对 5 题。反序与均值分别净少对 3、2 题。真实门控影响可测，但直接差为负，不给 E6/E0 补种子。E5 卡 4、E7 卡 3 正在训练，后续按上方命令依次执行卡 2 dev 评测、E7 干预及五组报告。

### 11:07 UTC　seed 42 五组汇总完成，E7 路线开始多种子复验

E5、E7 均选第 2 epoch，K3 各答对 986、988 题，E7−E5 +0.1280 pp，95% 区间 [−1.80,+2.05]，119 题改对、117 题改错，换答率 19.65%。E7 对 B0 为 +0.2561 pp。E7 重复回放最大差 0，固定门值为 1 时最大差 0.36405，改对 3、改错 2、换答 9 题。E7 直接配对差为正且门控影响可复现，满足补种条件。该干预没有显示门值本身提高了准确率。E6 直接配对差为负，止于 seed 42。

已运行 `python attention_report.py --run-id gatepilot01 --split dev --seeds 42 --arms B0 E0 E5 E6 E7`。报告位于 .local/attention/gatepilot01/{report.md,summary.json,predictions.csv}。根据原始 dev.npz 和题号索引独立复算 26,554 条预测，核对正确数、NLL、Brier 和 18 项比较的改对、改错、换答率及 95% 区间，见 logs/verify.log。保留本次报告原位。

已启动 B0、E5、E7 seed 43，物理卡依次为 2、3、4。完成后同卡接续 B0、E7、E5 seed 44。继续使用本轮训练命令，仅替换种子和卡号。各组均从基座重训，微批系数 1.0，dev 计时用卡 2，E7 逐种子做同权重干预。日志见 gatepilot01/logs/<arm>.s<seed>.<任务>.gpu<卡号>.log。全部完成后执行

```bash
python attention_report.py --run-id gatepilot01 --split dev --seeds 42 43 44 --arms B0 E5 E7 --output-dir ../../.local/attention/gatepilot01/reports/dev-42-44
```

### 11:13 UTC　按用户确认并入卡 5，并发上限调到 4

已取消原先待执行的 seed 44 排队安排，已启动的训练继续运行。卡 5 启用前空闲 32091 MiB，RTX 5090。seed 43 的 B0 卡 2 完成训练，卡 3 的 E5 与卡 4 的 E7 正进行最后一轮。新排布如下，B0 等卡 3 的 E5 退出后再启动。卡 2 完成训练后统一串行计时 dev，E7 完成评测后按种子追加干预。暂不扩展其他路线，单种子用于探索，复验对象仍按原定判据选择。

```bash
python ../RecurStudy/run_on_card.py 5 attention_train.py --micro-scale 1.0 --gate-path P2 --arm E7 --seed 44 --run-id gatepilot01
python ../RecurStudy/run_on_card.py 2 attention_train.py --micro-scale 1.0 --gate-path P2 --arm E5 --seed 44 --run-id gatepilot01
python ../RecurStudy/run_on_card.py 3 attention_train.py --micro-scale 1.0 --gate-path P0 --arm B0 --seed 44 --run-id gatepilot01
```

### 11:21 UTC　11 组训练全部结束，追加种子的评测与干预进行中

seed 43 和 44 均已完成 B0、E5、E7 的 801 次更新。seed 43 所选 epoch 为 3、3、2，训练期 dev 答对 1,007、996、983 题。seed 44 所选 epoch 为 3、2、3，答对 989、998、991 题。卡 5 完成 E7 seed 44，训练峰值 25.433 GiB。卡 2 依次重载 E7、E5、B0 的种子 43、44，各组独立计时。E7 在卡 4、5 分别运行 seed 43、44 的 `attention/intervene.py`，日志为 gatepilot01/logs/E7.s{43,44}.intervene.gpu{4,5}.log。待全部重载校验通过后，用上方多种子命令汇总。已确认脚本与 gatepilot01/repro 快照一致，RecurStudy/STUDY.sha256 通过，见 logs/snapshot-check.log。

### 11:25 UTC　gatepilot01 复验结束，保留 B0

11 次正式训练和独立 dev 评测、E6 种子 42 及 E7 种子 42、43、44 的干预均完成，卡 2、3、4、5 已释放，无排队任务。上述三种子命令已成功执行，报告在 .local/attention/gatepilot01/reports/dev-42-44/{report.md,summary.json,predictions.csv}。日志见 gatepilot01/logs/{report-multi,verify-multi,verify-probabilities}.log。核对了 42,174 条预测、9 项配对 95% 区间和所有预算的 NLL、Brier。单种子与三种子报告各自的文件哈希均通过复核。未运行 test，未覆盖旧结果。

E7−E5 的净答对数为 +2、−13、−7，平均 −0.3841 pp，95% 区间 [−1.5200,+0.7488]。B0 与 E5 均为 63.5937%，每题分别 1.7709、3.5530 ms。E7 为 63.2095%，每题 3.5707 ms。门值反序分别少答对 2、8、3 题，置 1 后变化 +1、−7、+1。门控影响可测，未验证出稳定准确率增益。E7 平均 NLL、Brier 最低，跨种子不一致，选中 epoch 差异是未排除的影响因素。详见[结论与逐题配对表](attention/findings.md)。

本轮按计划停止。若研究概率质量，先独立设计固定 epoch 的对照，另用新运行编号，不以 test 调参。下一步只读复核可从 LoopLab 执行

```bash
cat ../../.local/attention/gatepilot01/reports/dev-42-44/report.md
cat ../../.local/attention/gatepilot01/logs/verify{,-multi,-probabilities}.log
```

### 11:51 UTC　R 阶段启动，B0 复核、R0 和 R4-A 冻结回放完成

按一次性授权，已将此前门控阶段的 30 个文件上传到 Aosora57/qwen-loop-logic 的 feat/attention-experiments。服务器 HTTPS Git 未配置登录，改由已授权的 GitHub 连接创建提交 5808b91acfdb5285c06c0ba8478841b84e5fc8b2，文件树 7768f9fab01467c22d9d98b0f428ac9b9f2832c9 与本地临时提交 5cfa2a7 完全相同。已 fetch 并将当前分支对齐到远端，同步后工作区干净。main 仍为 3f48dcc。下列新工作只保留本地，不在此次上传内。改用 GPU 1、2、3，各卡 RTX 5090，统一 micro_scale=1，环境仍为仓库 .venv，所有路径均相对 .local/attention/。

- rank01 审计 21 份历史检查点，66 个预算单元。B0 新减旧为 −0.9816 pp，95% 区间 [−2.1008,+0.1496]。两批题单、主要配方和选轮规则一致。若都取第三轮，旧批优势从 46 个题次变为 21 个题次，另 25 个来自旧批 seed 43 选中第二轮。无法还原旧版全部运行细节。历史 E0、E3 从 K1 到 K3 改对的 160、131 题次中各 139、121 个原本正解排第二。详见 rank01/report.md。
- 固定 seed 44 的 B0，分别用卡 3、3、1 重复 32 次更新。b0repeat01–03 的首步损失、预算、微批与批次编号一致，梯度范数从首步分歧，损失从第二步分歧。b0det01–03 开启确定性算法并设置 cuBLAS 工作区，三次每步日志与检查点 SHA-256 均相同，见 rank01/repeat.log。可确认同代码训练存在非确定性，尚不能把全部旧差距归因于具体算子。正式 decision01 统一 --deterministic，不跨批次拼基线。
- 卡 2 的 decisioncheck01 预检通过，原生 dev 1,562 题最大差 0。trace01 用 pilot01/E0、E3 和 gatepilot01/E5、E7 的种子 42。固定 K3 各自重算终点及重复读出逐值匹配。全量状态与前 16 题的熵、片段交互见每组 report.md、trajectory.npz。E0 卡 2 两步等步长 Midpoint 比四步 Euler 少 17 题，95% 区间 [−2.30,+0.13]，NLL、Brier 同时变差，暂不扩展。
- perm01 对上述四组和 pilot01/B0 的种子 42 执行四个循环排列。保留原 dev 逐题分数，主统计排除 74 个风险题号，1,488 题的六对内容翻转率 20.37%–22.79%。仅诊断，未投票。输出 <arm>/s42/{summary.json,dev.npz,excluded.json}。
- decisionsmoke01 中 B0、E0、R1A、R1B、R3A、R3B 两次更新和严格重载通过，最大分数差均 0。decision01 正式 seed 42 的 R1A、B0、R1B 分别在卡 1、2、3 训练。计划卡 1 接 E0，卡 3 接 R3B，卡 2 串行重载已完成各组再训练 R3A。各批日志在 <run_id>/logs/。新增分支和种子先按筛选结果决定，尚未评测 test。

```bash
# LoopLab 目录，沿用第 11 节环境变量
python -B attention/rank_audit.py --run-id rank01
python ../RecurStudy/run_on_card.py 3 attention_train.py --arm B0 --seed 44 --short --gate-path P0 --micro-scale 1 --run-id b0repeat01
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -B -c 'import torch,runpy; torch.use_deterministic_algorithms(True); runpy.run_path("../RecurStudy/run_on_card.py",run_name="__main__")' 3 attention_train.py --arm B0 --seed 44 --short --gate-path P0 --micro-scale 1 --run-id b0det01
python ../RecurStudy/run_on_card.py 2 attention_train.py --preflight --run-id decisioncheck01
python ../RecurStudy/run_on_card.py 2 attention/trajectory.py --run-id trace01 --source-run pilot01 --arm E0 --seed 42
python ../RecurStudy/run_on_card.py 1 attention/permutation.py --run-id perm01 --source-run pilot01 --arm B0 --seed 42
python ../RecurStudy/run_on_card.py 1 attention/decision_train.py --run-id decisionsmoke01 --arm R1A --seed 42 --deterministic --micro-scale 1 --smoke
python ../RecurStudy/run_on_card.py 1 attention/decision_train.py --run-id decision01 --arm R1A --seed 42 --deterministic --micro-scale 1
python ../RecurStudy/run_on_card.py 2 attention/decision_train.py --run-id decision01 --arm R1A --seed 42 --deterministic --micro-scale 1 --eval
```

### 11:57 UTC　评分头首筛，排序和联合监督在训

完成 decision01/B0、R1A、R1B 的种子 42 全量训练与卡 2 独立评测。全部 801 次更新，训练层 token 均为 209,951,700，均选 epoch 3。B0 1,003/1,562，R1A 966、R1B 942，直接差 −2.3688 与 −3.9052 pp，两个新头的 Top-2 也低于 B0。R1B 的 NLL 较低但 Brier 较高。见 decision01/reports/heads42/report.md。单种子不足以归因，先不扩种。已读[论文与实验对照](attention/decision_plan.md)，本项目用决策位置和选项末位，未使用论文多字段格式或单独调节头学习率。下一步试保留字母分数的 R1C，检验单独改读出与丢失原字母先验的影响。

卡 1 正训练 E0，卡 2 正训练 R3A，卡 3 正训练 R3B，仍为种子 42。后续安排 E0、R3A、R3B 独立评测与 R2A、R2B、R1C 冒烟及训练。R2A、R2B 只改全层掩码和 RoPE，保留原提示。新检查点的排列输出单独放入 permdecision01。各任务命令使用上一节格式替换 arm。当前协议不做 test，未追加其他种子。另计划用 B0 只读回放固定长度 4 和 10 的早中晚三个位置，每个位置对比两次调用的阻尼 Euler 与 β=0.5 动量，记录所有结果，不按最佳位置宣称增益。

```bash
python -B attention/decision_report.py --run-id decision01 --arms B0 R1A R1B --seeds 42 --output-dir ../../.local/attention/decision01/reports/heads42
python ../RecurStudy/run_on_card.py 2 attention/permutation.py --source-run decision01 --arm B0 --seed 42 --run-id permdecision01
```

### 12:05 UTC　同协议循环基线与排序损失重载完成


decision01 种子 42，E0 的 K3 对自身 K1 改对 53、改错 25，+1.7926 pp，95% 区间 [+0.7047,+2.8902]。E0 K3 对 B0 改对 139、改错 155，−1.0243 pp，区间 [−3.1370,+1.1480]，两者 Top-2 都为 81.882%。R3A 对 B0 改对 131、改错 132，Top-2 增加 0.3841 pp。NLL、Brier 差 −0.78560、−0.09780，但两组选择第 2、3 轮。相同第 2 轮下 R3A 多答对 25 题，NLL、Brier 差 −0.05433、−0.01702。第 3 轮少答对 7 题，差 −0.09246、−0.00331。固定第 2 轮的收益是事后观察，后续按原主指标完整训练，再用种子 43、44 单列同轮差，不改变选轮规则或调 λ。只在开发集复验。独立报告见 decision01/reports/rank42。

卡 1 的 R2A 与卡 2 的 R1C 已通过冒烟并在训练。卡 3 的 R3B 正在第三轮。下接 R2B、R2C 和卡 2 重载、冻结位置回放。R2C 用 R1A 点积头，因其在两个不依赖字母的头中 dev 较好。R1C 的字母路径保留序号，不适合作为排列等变读出。后续补同头因果循环及 R2D 做对照。日志见 decision01/logs/d<arm>42{train,eval}.gpu<N>.log 和 frozen01/logs/sweep.gpu2.log。各组沿用上方命令替换组名。

```bash
python -B attention/decision_report.py --run-id decision01 --arms B0 E0 R1A R1B R3A --seeds 42 --output-dir ../../.local/attention/decision01/reports/rank42
python ../RecurStudy/run_on_card.py 2 attention/frozen_sweep.py --source-run decision01 --seed 42 --run-id frozen01
```

### 12:12 UTC　联合预算、残差单遍、分支隔离与冻结窗口


卡 2 独立重载 R1C、R3B、R2A，及之前三组对照的报告在 decision01/reports/objectives42/{report.md,errors.md,summary.json,predictions.csv}。独立脚本复算 18,744 行预测和 8 项配对区间通过，日志 decision01/logs/verify-objectives42.log。CPU 测试含真实模型配置 12 项、attention 子目录 67 项、GPU 规则 5 项均通过，见 decision01/logs/full-tests.log。

- R3B 的主预算 K3 为 998/1,562，比 E0 多 11 题，+0.7042 pp，95% 区间 [−1.3402,+2.7494]。比独立 B0 少 5 题，训练层 token 为 E0 的 1.79 倍。R3B 选第 2 轮，E0 第 3 轮。两者在第 2 轮时 R3B 多 15 题，第 3 轮少 4 题。保留候选，暂不升到四预算。K4 的 1,004 题属于次要观测，不能替代 K3。
- R1C 选第 2 轮，992 题，低于 B0 的 1,003 题，高于点积与余弦头。保留点积循环 R1AL 作为 R2D 的同头对照，补残差循环 R1CL，分开检查残差和循环贡献。R2A 953 题，六对翻转率相对 B0 增加 2.1953 pp，见 permdecision01/reports/isolation42.md。单独隔离选项暂不扩种。
- frozen01/B0/s42/report.md 记录 6 个事先固定的窗口、12 种更新、36 个对照。K1 分数完全复现。6 组动量均高于同窗 Euler，最高原序准确率 64.5327%（中间四层动量），相对 B0 多 5 题，95% 区间 [−0.8323,+1.4725] pp。后段十层 Euler 仅换答 27 题，NLL 降 0.59796。下一步利用 B0 种子 43、44 的复验检查所有窗口，重点看动量的方向和后段概率质量，不根据单次最高值决定替换。
- 卡 1、3 分别训练 R2C、R2B，接 R2D、R1CL，卡 2 完成上述回放后接 R1AL。全部种子 42。后续卡 2 统一独立重载和计时，四序诊断不参与模型选择。再复验 B0 与 R3A，仍用 decision01 新种子路径，冻结回放使用 frozen01 新种子路径。无 test 评测。

```bash
python -B attention/decision_report.py --run-id decision01 --seeds 42 --arms B0 E0 R1C R3A R3B R2A --output-dir ../../.local/attention/decision01/reports/objectives42
python -B attention/verify_decision.py --run-id decision01 --tag objectives42
python -B attention/decision_errors.py --run-id decision01 --tag objectives42
python -B attention/permutation_report.py --source-run decision01 --run-id permdecision01 --seed 42 --arms B0 R1A R1C R2A
```

### 12:22 UTC　树形掩码的四序诊断及候选安排


decision01 种子 42 的 R1AL、R2B、R2C 已训练并重载。卡 2 实测 R1AL K3 972 题，高于同头单遍 R1A 的 966 题，低于字母头循环 E0 的 987 题。R2B 939 题，R2C 961 题。permdecision01/reports/tree42.md 汇总六组四序结果。B0、R2A、R2B、R2C 在共同保留的 1,488 题上任一翻转为 588、609、265、37 题。R2C 的四序全对比同头 R1A 高 14.9194 pp，但原序全量少 5 题。R2C 对 R2B 同时改变提示、分词和读出，主要同头对照为 R1A。R2C 仍有 37 题换答，四序最小分差中位数 0.01498，未翻转题为 4.62315。尚不能断言实现了逐值等变。拟以相同权重关闭 TF32、用 FP32 及数学注意力后端回放翻转题和固定的未翻转对照，单独放在 treeprec01。

本批 13 组的冒烟已结束。R1AL、R1CL、R2D 的重载最大差均为 0。卡 1 正训练 R2D，接 R3A 种子 43、44。卡 3 正训练 R1CL，接 B0 种子 44。卡 2 正训练 B0 种子 43，接 R1CL、R2D 和复验组计时。仅 B0、R3A 加入三种子复验，随后重用 B0 回放六窗口，不重复训练。源码和运行清单见 decision01/repro/，首份快照 51 个文件。decision01/logs/final-tests.log 记录 12+70+5 项 CPU 回归通过。新增诊断需另行保存并重测。

```bash
python -B attention/permutation_report.py --source-run decision01 --run-id permdecision01 --seed 42 --arms B0 R1A R1C R2A R2B R2C
python ../RecurStudy/run_on_card.py 2 attention/decision_train.py --arm B0 --seed 43 --deterministic --micro-scale 1 --run-id decision01
python ../RecurStudy/run_on_card.py 3 attention/decision_train.py --arm B0 --seed 44 --deterministic --micro-scale 1 --run-id decision01
for seed in 43 44; do
  python ../RecurStudy/run_on_card.py 1 attention/decision_train.py --arm R3A --seed "$seed" --deterministic --micro-scale 1 --run-id decision01
done
```

### 12:31 UTC　单种子筛选完成，三种子复验与排列诊断在跑


decision01 的 13 组种子 42 都已完成两个更新的冒烟（全量重载最大差 0）、801 次训练更新和卡 2 重载。结果见 decision01/reports/screen42/{report.md,summary.json,predictions.csv,errors.md}。独立脚本审核 43,736 行、28 项配对及各项 10,000 次按题干重采样，均通过，见 logs/verify-screen42.log。原序 B0 64.2125% 仍最高。R1CL 与 R1C 均为 992 题，改对、改错各 125 题。R2D 比 R2C 多 6 题，较 R1AL 少 5 题。R2C 比 R2B 多 22 题，但对同头 R1A 少 5 题。未将多因素变化的差值当作树形掩码增益。详见[结论](attention/findings.md)。

R2C 精度诊断在卡 3 完成。37 道 BF16 原翻转题在 BF16 数学注意力下仍有 18 题翻转，FP32 数学注意力下为 0。固定随机种子 62194 取 37 题作对照，三条路径均无换答。按原翻转情况选择的子集不能当作完整准确率，见 treeprec01/R2C/s42/report.md。卡 3 接 R2D 同样的回放和剩余循环对照的排列测量。卡 2 已重载 B0 种子 43、44 和 R3A 种子 43，正追加 frozen01 另外两组回放。卡 1 正训练 R3A 种子 44。新增精度脚本和测试打包于 decision01/repro/tree_precision.tar.gz，配合首份 source.tar.gz 使用。90 项 CPU 测试通过，见 decision01/logs/all-tests-precision.log。

```bash
python -B attention/decision_report.py --run-id decision01 --seeds 42 --arms B0 E0 R1A R1B R1C R1AL R1CL R2A R2B R2C R2D R3A R3B --output-dir ../../.local/attention/decision01/reports/screen42
python -B attention/verify_decision.py --run-id decision01 --tag screen42
python -B attention/decision_errors.py --run-id decision01 --tag screen42
python ../RecurStudy/run_on_card.py 3 attention/tree_precision.py --source-run decision01 --perm-run permdecision01 --run-id treeprec01 --arm R2C --seed 42
for seed in 43 44; do
  python ../RecurStudy/run_on_card.py 2 attention/frozen_sweep.py --source-run decision01 --seed "$seed" --run-id frozen01
done
```

### 12:37 UTC　本轮完成，保留 B0，复验结果与下一步


本轮只使用物理卡 1、2、3。13 次冒烟和 17 次完整训练与独立重载结束，卡 1、2、3 上没有在跑或排队的本项目任务。未在测试集评测或选参，未投票。一次性远端提交仍为 5808b91，R 阶段新代码与文档只保留本地，未改 main。原模型、数据、历史权重及报告均保留。

- decision01/reports/rank42-44/ 汇总 B0 与 R3A。三种子各自净增 −1、0、−9 题。R3A 准确率 63.6790%，B0 为 63.8924%，差 −0.2134 pp，区间 [−1.3462,+0.9200]。卡 2 独立重载并核验 9,372 行预测，见 decision01/logs/verify-rank42-44.log。第 2 轮 +25 题的幅度在种子 43、44 未复现。事后按题干五折拟合温度，R3A 的 NLL 和 Brier 较相同校准的 B0 低 0.02097 和 0.00781，保留概率对照。原始成绩不变。
- permdecision01/reports/screen42.md 含全部 13 组。共同 1,488 题上，B0、R2C、R2D 任一翻转 588、37、24 题。R2D 实际四序全对率为 61.49%，原序全量准确率 61.91%。原翻转题在数学 BF16、数学 FP32 下分别剩 10、0 题，等量未翻转对照为 0、0，见 treeprec01/R2D/s42/report.md。换序稳定性和原序正确率分开报告。每组和每卡记录在 permdecision01/logs/ 与 treeprec01/logs/。
- frozen01/reports/windows42-44.md 复核三份 B0、全部窗口。动量对同窗 Euler 的均差均为正，最好的动量窗口 [6,9] 对原单遍增益仅 +0.2774 pp，区间跨零。后段 [15,24] Euler 与 B0 同准确率，两边按题干五折温度校准后，三个种子的 NLL 差均转为小幅正值。见 frozen01/reports/temperature42-44.md。选轮已使用 dev，交叉拟合只隔离温度拟合与评分，不计作正式泛化结果。
- decision01/logs/complete-tests.log 为最终 CPU 测试，真实配置与提示 12 项，attention 子目录 77 项，GPU 规则 5 项，合计 94 项通过。训练及独立重载输出位于 decision01/<arm>/s<seed>/，每组日志见 decision01/logs/d<arm><seed>{train,eval}.gpu<卡号>.log。最终本地交接包为 decision01/repro/research-handoff.tar.gz，包含本次代码、文档和主要报告，不含模型权重或原始题库。

复验及诊断命令如下。训练和汇总写入已有产物的命令仅作记录，复跑应使用新目录。只读核验可直接运行下方 verify、permutation_report、frozen_report 和 frozen_calibration 命令。

```bash
python ../RecurStudy/run_on_card.py 2 attention/decision_train.py --run-id decision01 --arm R3A --seed 44 --micro-scale 1 --deterministic --eval
python -B attention/decision_report.py --run-id decision01 --seeds 42 43 44 --arms B0 R3A --output-dir ../../.local/attention/decision01/reports/rank42-44
python -B attention/verify_decision.py --run-id decision01 --tag rank42-44
python -B attention/permutation_report.py --source-run decision01 --run-id permdecision01 --seed 42 --arms B0 E0 R1A R1B R1C R1AL R1CL R2A R2B R2C R2D R3A R3B
python ../RecurStudy/run_on_card.py 3 attention/tree_precision.py --source-run decision01 --perm-run permdecision01 --run-id treeprec01 --arm R2D --seed 42
python -B attention/frozen_report.py --source-run decision01 --run-id frozen01 --seeds 42 43 44
python -B attention/frozen_calibration.py --source-run decision01 --run-id frozen01 --seeds 42 43 44
python -B attention/frozen_calibration.py --source-run decision01 --decision-tag rank42-44
python -B attention/frozen_calibration.py --source-run decision01 --decision-tag screen42
```

**研究取舍。** 原序目标仍未达到 65%。R3B 比同协议 E0 高 0.7042 pp，低于 B0，进入候选队列。下一轮若继续，优先对 R3B 与 E0 追加种子 43、44，复用本批同种子 B0。先核对源码快照与 GPU，再启动尚未执行的配对，如下为首对命令。若修改了训练源码则用新 run_id 重建对照。暂不展开四预算组合。跨预算一致性、低秩专属参数、同轨迹中间监督、深浅蒸馏、动态步长及深度残差仍是未验证假设，详见[新方案](attention/decision_plan.md)。

```bash
python -B attention/verify_decision.py --run-id decision01 --tag screen42
python ../RecurStudy/run_on_card.py 1 attention/decision_train.py --run-id decision01 --arm E0 --seed 43 --micro-scale 1 --deterministic
python ../RecurStudy/run_on_card.py 3 attention/decision_train.py --run-id decision01 --arm R3B --seed 43 --micro-scale 1 --deterministic
```

### 12:44 UTC　双卡续验启动，卡 2 和 3


根据最新指令仅使用物理卡 1、2、3，一卡一项，正式计时卡 2。仓库 feat/attention-experiments，HEAD 5808b91，保留上轮本地未提交文件。已复核 decision01/repro/handoff.sha256 清单，复算 screen42 的 43,736 行及 28 项配对均通过，见 decision01/logs/recheck-before-extension.log。新增的训练组和种子路径原先不存在。命令从 LoopLab 执行，沿用 .venv、PYTHONPATH、线程设置、确定性算法和微批系数 1.0，均只用 train 与 dev。

GPU 2 正在训练 E0 种子 43，评测后接种子 44。GPU 3 正训练 R3B 种子 43，接种子 44。各组完成后卡 2 统一重载。日志为 decision01/logs/d<arm><seed>{train,eval}.gpu<编号>.log。计划用 CPU 汇总同批种子 42、43、44 的 B0/E0/R3B，再按[双卡续验预设比较](attention/decision_plan.md#双卡续验的预设比较)做 R2CC 与轮次专属 R4C、共享 R4S。尚未启动新结构的 GPU 任务。

```bash
python -B attention/verify_decision.py --run-id decision01 --tag screen42
python ../RecurStudy/run_on_card.py 2 attention/decision_train.py --run-id decision01 --arm E0 --seed 43 --micro-scale 1 --deterministic
python ../RecurStudy/run_on_card.py 3 attention/decision_train.py --run-id decision01 --arm R3B --seed 43 --micro-scale 1 --deterministic
# 上述各自在本卡接种子 44，重载示例
python ../RecurStudy/run_on_card.py 2 attention/decision_train.py --run-id decision01 --arm E0 --seed 43 --micro-scale 1 --deterministic --eval
```

### 12:54 UTC　用户调整为 GPU 1、2、3，启动 S 阶段


按新指令暂停门控、普通双向、纯读出替换、Ranking Loss 调权。未上卡的 R2CC 和 R4C 仅 O 投影计划被取代。先写入 attention/specialization_plan.md，后于卡 1 对 S1A 专属 Q/V 秩 4 和 S1S 等参数共享 Q/V 秩 16 做三步冒烟，种子 42。每组新增 819,200 个参数。首个 dev 批次的 K1–4 与 E0 初始分数、重载分数逐值相等。S1A 四个分支有效 BA 范数 0.03612、0.01906、0.01863、0.01844。三步后 K3 关闭分支的最大分数差分别为 0.2360、0.3800。见 s1smoke01/<arm>/s42/train.json。冒烟不纳入统计。

卡 1 正在 s1pilot01 训练 S1A。卡 2 已完成 E0 种子 43 重载，正在训练 E0 种子 44，之后依次重载 E0 种子 44 和 R3B 种子 43，再训练 S1S。卡 3 训练 R3B 种子 44。日志在每个运行编号下的 logs/。R3B 是首个待汇总复验，S1 原始架构对照固定用 E0，独立任务可并行。S3–S6 尚未开始训练。

```bash
for arm in S1A S1S; do
  python ../RecurStudy/run_on_card.py 1 attention/specialize_train.py --arm "$arm" --seed 42 --deterministic --micro-scale 1 --run-id s1smoke01 --smoke
done
python ../RecurStudy/run_on_card.py 1 attention/specialize_train.py --arm S1A --seed 42 --deterministic --micro-scale 1 --run-id s1pilot01
python ../RecurStudy/run_on_card.py 2 attention/specialize_train.py --arm S1S --seed 42 --deterministic --micro-scale 1 --run-id s1pilot01
```

### 13:04 UTC　S1A 训练结束，S3 配对冒烟通过

s1pilot01/S1A/s42 训练完成，801 步、438.1 秒更新、24.055 GiB，选第 3 轮，训练时开发集 K3 为 1,010/1,562。独立重载与机制检验未完成。各适配器参与 801、578、387、190 个批次，额外前向乘加 3,750,762,700,800 次。CPU 逐层逐分支以 FP64 重算 BA，Q/V 有效矩阵范数最大误差 3.38e−8。27 个 S1/S2、S3/S4、S6 相关 CPU 测试通过，见 s1pilot01/logs/targeted-tests.log。卡 2 的 S1S 仍训练中。R3B 种子 43 K3 与 E0 为 998 和 1,003，卡 3 仍训练 R3B 种子 44。

卡 1 的 transfersmoke01/{S3J,S3C}/s42 均两步重载分数差为零，峰值 19.588 GiB，S3C 加权项 0.001300，S3J 为 0。卡 1 已接 transfer01/S3J，卡 3 结束 R3B 后接 S3C。两条路径独立计算，联合监督权重相等。卡 2 空出后优先重载 R3B、S1，复查 S2 干预。日志为 <run_id>/logs/<arm>s42{smoke,train,eval}.gpu<编号>.log。重现入口见 [操作指南](attention/runbook.md#轮次分工与条件式纠错)。

```bash
for arm in S3J S3C; do
  python ../RecurStudy/run_on_card.py 1 attention/transfer_train.py --arm "$arm" --seed 42 --micro-scale 1 --deterministic --smoke --run-id transfersmoke01
done
python ../RecurStudy/run_on_card.py 1 attention/transfer_train.py --arm S3J --seed 42 --micro-scale 1 --deterministic --run-id transfer01
```

### 13:10 UTC　R3B 三种子复验结束，保留 E0

复用 decision01 的种子 42 和 B0 全部种子，补训 E0、R3B 的种子 43、44。独立核验 42,174 条开发集分数和 5 个配对，均通过。R3B K3 为 64.149%，相对 E0 为 +0.213 pp，分种子 +11、−5、+4 题。相对 B0 为 +0.256 pp，两个主区间均跨零。R3B 相对自身 K1 改对 140、改错 95，E0 为 159、110。R3B 训练更新平均 741 秒，对照 E0 为 410 秒。固定第三轮 R3B 三次都低，概率质量优势也受选轮影响。完整结果见 [S 阶段报告](attention/specialization_results.md)。卡 1、3 已进入 S3J、S3C 正式训练。卡 2 正进行 S1 重载和 S2 干预，重载后 S1A 与 S1S 的 K3 正确数分别为 1,010 和 993。

```bash
p=../../.local/attention/decision01/reports/joint42-44
python -B attention/decision_report.py --run-id decision01 --arms B0 E0 R3B --seeds 42 43 44 --output-dir "$p"
python -B attention/verify_decision.py --run-id decision01 --tag joint42-44
python -B attention/decision_errors.py --run-id decision01 --tag joint42-44
python -B attention/budget_effect.py --run-id decision01 --tag joint42-44
python -B attention/frozen_calibration.py --source-run decision01 --decision-tag joint42-44
```

### 13:11 UTC　S1A、S1S 种子 42 和 S2 全量干预通过，触发配对复验

独立重载分数及 K3 复算逐值相同。S1A 与 S1S 的 K3 正确数为 1,010 和 993，+1.0883 pp，95% 区间 [−0.7688, +2.9525]。S1A 比 E0 多 23 题，比 B0 多 7 题。S1A 自身改对 48、改错 34，S1S 为 48、50。专属组 NLL 和 Brier 均高于共享组，选中轮为 3 和 2。S1A 关掉分支、交换二三轮、反序、用均值分别少 4、3、2、5 题，均不足以确认顺序依赖。BF16 实际留存为 38%–47%。详见 s1pilot01/reports/dev42/ 和 sprobe01/{S1A,S1S}/s42/，包含逐题分数与逐层诊断。

按 +1 pp 规则复验 S1A 和 S1S 两组种子 43、44，复用原同批 E0、B0。待卡 1、3 的 S3 训练结束后各自承接，卡 2 正在做 S4J、S4A 冒烟，均通过后同卡训练 S4J。S1-B–E 待复验再决定。

```bash
for arm in S1A S1S; do
  python ../RecurStudy/run_on_card.py 2 attention/specialize_train.py --arm "$arm" --run-id s1pilot01 --seed 42 --micro-scale 1 --deterministic --eval
  python ../RecurStudy/run_on_card.py 2 attention/specialize_probe.py --arm "$arm" --run-id sprobe01 --source-run s1pilot01 --seed 42
done
python -B attention/specialize_report.py --run-id s1pilot01 --source-run decision01 --seeds 42 --output-dir ../../.local/attention/s1pilot01/reports/dev42
```

### 13:13 UTC　S3 与 S4 配对对照并行，第一轮综合测试通过

12 项入口测试、116 项 attention 目录测试、5 项设备策略测试全部通过，使用 CUDA_VISIBLE_DEVICES 置空和 ATTENTION_TEST_REAL=1，日志 decision01/logs/S-stage-tests.log。S4J 与 S4A 两个冒烟均完成两步并通过重载，峰值 20.869 GiB。S4A 冒烟的 75 题中 16% 触发浅到深条件，仅验证功能。卡 2 已启动 transfer01/S4J/s42。卡 1、3 分别训练 S3J 和 S3C。S1 种子 42 固定训练轮次与差分见 s1pilot01/reports/dev42/effect.md，专属减共享第 2 轮少 16 题，第 3 轮多 26 题。

```bash
for arm in S4J S4A; do
  python ../RecurStudy/run_on_card.py 2 attention/transfer_train.py --arm "$arm" --seed 42 --micro-scale 1 --deterministic --run-id transfersmoke01 --smoke
done
python ../RecurStudy/run_on_card.py 2 attention/transfer_train.py --arm S4J --seed 42 --micro-scale 1 --deterministic --run-id transfer01
python -B attention/specialize_effect.py --run-id s1pilot01 --tag dev42
```

### 13:29 UTC　S3J、S4J 结束，复验启动

S3J 训练 1,375.223 秒，选第 3 轮。S4J 训练 918.430 秒，选第 2 轮。S4J 训练时符合 K3 正确、K1 错误的比例逐轮为 4.66%、1.27%、0.20%，这组没有加入迁移项。卡 1 已启动 S1A 种子 43，接种子 44 和 S4U、S4A。卡 2 依次重载 S3J、S4J，接 S5 冻结教师训练集缓存。卡 3 正收尾 S3C，随后接 S1S 复验和 S4B、S4C。卡 2 待 S3C 正式评测后运行同时间点轨迹复核。独立比较尚未完成。以下是接续命令，已完成的运行编号不可复用。

```bash
for seed in 43 44; do
  python ../RecurStudy/run_on_card.py 1 attention/specialize_train.py --arm S1A --run-id s1pilot01 --seed "$seed" --micro-scale 1 --deterministic
done
# 卡 3 同参数替换 S1S
python ../RecurStudy/run_on_card.py 2 attention/tree_distill.py --source-run decision01 --seed 42 --cache --run-id s5cache01
python ../RecurStudy/run_on_card.py 2 attention/transfer_probe.py --source-run transfer01 --seed 42 --run-id s3probe01
```

### 13:35 UTC　S3 主比较和轨迹验证完成，S5 训练启动

卡 2 分别重载 S3J 与 S3C，复核 1,562 题两个时间点的 K2、K4 末点分数逐值一致。两组均为 719,834,400 层 token。S3C 平均余弦距离低 43.8%，K4 比对照少 1 题，K2 多 20 题。S3C 浅到深改对、改错各 42 题，S3J 为 46 和 25。保留浅预算线索，不扩三种子、不叠加适配器。见 transfer01/reports/s3dev42 和 s3probe01/S3J-S3C/s42。

s5cache01/B0/s42 的 4 序教师缓存耗时 104.6 秒（含分词），使用训练集 11,687 行软目标，其余 439 行仅真实监督。有效行概率和最大误差 1.2e−7，风险行软目标全零。卡 2 的 s5smoke01/S5/s42 两步冒烟通过，峰值 18.594 GiB，正在正式训练 s501/S5/s42，后接重载和四序诊断。卡 1、3 分别复验 S1A、S1S 种子 43，接种子 44。

```bash
python -B attention/transfer_report.py --run-id transfer01 --arms S3J S3C --seeds 42 --output-dir ../../.local/attention/transfer01/reports/s3dev42
python ../RecurStudy/run_on_card.py 2 attention/tree_distill.py --arm S5 --seed 42 --deterministic --micro-scale 1 --run-id s501
python ../RecurStudy/run_on_card.py 2 attention/tree_distill.py --arm S5 --seed 42 --deterministic --micro-scale 1 --run-id s501 --eval
python ../RecurStudy/run_on_card.py 2 attention/tree_distill.py --arm S5 --seed 42 --source-run s501 --run-id perms501 --permute
```

### 13:41 UTC　S5 重载与四序复核完成

s501/S5/s42 与 R2C 同为 596,574,208 参数，更新耗时 291.65 秒。原序 966/1,562，比 R2C 多 5 题、B0 少 37 题。NLL 1.2858，Brier 0.5571，较 R2C 改善。四序诊断仅 1,488 合格题，平均 62.366%、最差 62.231%、任一翻转 1.882%。原序和四序均值的蒸馏差区间跨零。暂不扩三种子。报告在 s501/reports/dev42/，命令 python -B attention/tree_distill_report.py，另加 --json 输出结构化报告。

卡 1、3 训练 S1A、S1S 种子 44，卡 2 重载种子 43，随后做 S6E/S6H/S6M 冒烟。S6 启动时先复现 frozen01 参考分数，训练从 Qwen3 基座开始。各组 run_id 为 s6smoke01 与 s601，命令见操作指南。

### 13:51 UTC　S1 与 S2 三种子完整复核结束，继续 S4 和 S6

卡 2 已重载 s1pilot01/S1A 和 S1S 的种子 43、44，在 sprobe01 下逐种子复算 K3，六次均与独立分数逐值相同。已完成所有预设 K3 干预。S1A 平均 63.8924%，对等参数 S1S 的净差 +17、−7、+5 题。对 B0 均差 0，对 E0 低 0.0427 pp。反序少 0.0427 pp，全用第一轮均差 0，均未检出稳定依赖。不扩 S1-B–E。完整表格见 s1pilot01/reports/dev42-44 和研究报告。加入 S3 轨迹和 S4 同题集诊断后综合测试 12 + 124 + 5 项全通过，日志 s1pilot01/logs/all-tests.log。

S4U、S4B 冒烟均通过，卡 1、3 已正式训练，分别接 S4A 与 S4C。卡 2 完成 s6smoke01 的 S6E/S6H/S6M 三组冒烟，三组均逐值重现冻结 K1、K2，峰值 19.156 GiB，重载误差 0。卡 2 启动 s601，依次训练和重载三组。S6 窗口由 dev 筛选，结论限于探索。

```bash
python -B attention/specialize_report.py --run-id s1pilot01 --source-run decision01 --seeds 42 43 44 --output-dir ../../.local/attention/s1pilot01/reports/dev42-44
python -B attention/specialize_effect.py --run-id s1pilot01 --tag dev42-44
for arm in S6E S6H S6M; do
  python ../RecurStudy/run_on_card.py 2 attention/momentum_train.py --arm "$arm" --run-id s601 --seed 42 --deterministic --micro-scale 1
  python ../RecurStudy/run_on_card.py 2 attention/momentum_train.py --arm "$arm" --run-id s601 --seed 42 --deterministic --micro-scale 1 --eval
done
```

### 14:04 UTC　S6 前段四层达到配对复验线

卡 2 上 s601/S6H/s42 和 S6E 均完成训练、重载与切换更新方式。动量组在 K2 为 1,013 题，切 Euler 为 999。Euler 组为 997，切动量为 991。独立匹配训练相差 16 题，+1.024 pp，达到预设扩种子线。第 2、3 轮固定轮次差分别 +25、+5 题，保留原预定选轮。卡 2 在训 S6M 位置对照，后续安排 S6E/H/M 种子 43、44，固定同一组窗口。dev 预筛窗口的偏差无法靠追加种子消除。

卡 1 已完成 S4U 训练，训练检查 K3 为 1,009 题，待独立重载。卡 1 训练 S4A，卡 3 完成 S4B 后接 S4C 冒烟与训练。各组执行 attention/transfer_train.py，统一 --run-id transfer01 --seed 42 --micro-scale 1 --deterministic，重载加 --eval。

### 14:10 UTC　S6 首轮配对和 S4U 重载

s601/reports/dev42 已生成，K2 的 S6H、S6E、S6M 分别 1,013、997、1,011 题。同窗口动量的配对准确率差为 +1.024 pp [−0.955, +2.932]。中段 Euler 仅落后动量 2 题。前段 Euler 与中段 Euler 差 −14 题。继续三组对应种子复验，不再搜索窗口。

卡 2 重载 S4U。S4J 的 K1/K3 为 987/993，S4U 为 992/1,009，同一主预算 S4U 多 16 题，K3−K1 净差多 11 题，两者均选第 2 轮。预设复验 S4J 和 S4U 两组种子 43、44。卡 1 跑 S4A，后接 S4J；卡 3 跑 S4C，后接 S4U。卡 2 接续 S6H/E/M 和正式计时。保留全部旧权重。运行示例见操作指南。

### 14:26 UTC　S4 五组首筛及共同题集复核完成

S4J/U/A/B/C 各自 K3 正确数为 993、1,009、1,007、1,007、990，净纠错 +6、+17、+23、+9、0。S4A 同时多改对 7 题、少改错 10 题，净差 +1.088 pp，95% 区间 [−0.320, +2.438]。两组共同高置信正确题中，S4A 仍多改错两题。根据预设机制条件把 S4A 纳入种子 43、44 复验，S4B、S4C 停留在初筛。J、U 种子 43 已分别在卡 1、3 训练，随后各接 44，结束后分别接 A 的 43 和 44。卡 2 继续 S6 复验和全组计时。S6E 种子 43 答对 1,017 题，高于 S6H 的 999 题。单个种子达到 65% 不能当作总体突破。

```bash
python -B attention/transfer_report.py --run-id transfer01 --arms S4J S4U S4A S4B S4C --seeds 42 --output-dir ../../.local/attention/transfer01/reports/s4dev42
python -B attention/keep_analysis.py --run-id transfer01 --seeds 42
python -B attention/momentum_report.py --run-id s601 --source-run decision01 --frozen-run frozen01 --seeds 42 --output-dir ../../.local/attention/s601/reports/dev42
```

### 14:53 UTC　S6 三种子及交叉回放完成，最后两份 S4A 训练中

s601/reports/dev42-44 报告完成，分析 13 路分数、24 项配对。冻结的前段动量减 Euler 为 +1.707 pp，匹配训练后仅 +0.021 pp [−1.173, +1.196]。S6H、S6E、S6M 为 64.319%、64.298%、64.213%，相对 B0 区间均跨零。前段两组各自从 K1 到 K2 净增 106 题次，S6H 反向改错与有效改对均少 73 题次。固定第 2 轮动量优于 Euler，固定第 3 轮动量均值落后，见同目录 epoch-check.md。保留为探索性候选，不能宣称确定的泛化收益。综合测试 146 项通过，见 s1pilot01/logs/all-tests-02.log。

卡 2 先完成 S6 任务，为缩短队列，将原拟卡 3 执行的 S4A 种子 44 调至卡 2，与卡 1 上的 S4A 种子 43 并行。卡 3 正收尾 S4U 种子 44。剩余重载在卡 2 执行。后续按全部三种子生成 S4J/U/A 与 11 路主预算对照。

```bash
python -B attention/momentum_report.py --run-id s601 --source-run decision01 --frozen-run frozen01 --seeds 42 43 44 --output-dir ../../.local/attention/s601/reports/dev42-44
python ../RecurStudy/run_on_card.py 1 attention/transfer_train.py --arm S4A --run-id transfer01 --seed 43 --micro-scale 1 --deterministic
python ../RecurStudy/run_on_card.py 2 attention/transfer_train.py --arm S4A --run-id transfer01 --seed 44 --micro-scale 1 --deterministic
```

### 15:11 UTC　本阶段收尾，33 次正式训练及全部独立重载完成

卡 1、2、3 的本批训练、评测和诊断进程都已退出。保留其他用户的进程。仅训练与开发集参与研究，未用测试集调参。分支 feat/attention-experiments，基底 5808b91acfdb5285c06c0ba8478841b84e5fc8b2。保留本地代码和未提交文档，未推送或合并。原 R 批次之外另建 s1pilot01、sprobe01、transfer01、s3probe01、s5cache01、s501、perms501、s601。短程测试与正式训练分开。各目录 logs 保留命令输出。所有 29 次 S 阶段训练和 4 次新增 E0/R3B 配对均为 801 次更新，另复用 5 个同期检查点。

S4A 三种子 K3 为 64.3619%，S4U 64.3192%，S4J 64.2125%。S4A 与 S4J 的净纠错分别 +57、+35，但浅层起点少 15，最终多 7 题次，区间跨零。新增两个种子合计少 7 题次。11 组主预算相对 B0 的准确率差区间均包含零。K3 纠错信号保留 S4A 与无条件对照。短循环效率信号保留 S6H 与同窗口 Euler。下一阶段未启动，优先锁定以上对照并在独立留出集核验，不再扩展开发集搜索。见[完整报告](attention/specialization_results.md)。

以下为生成命令。已存在的输出目录只读，重做时换新目录。下一次先运行最后一条 CPU 复核命令。代码、日志、配置和分数归档在 s1pilot01/repro/s-stage-handoff.tar.gz，清单 handoff.sha256 位于同目录。完整权重留在原地，压缩包不含模型权重和中文题库。

```bash
python -B attention/transfer_report.py --run-id transfer01 --arms S4J S4U S4A --seeds 42 43 44 --output-dir ../../.local/attention/transfer01/reports/s4dev42-44
python -B attention/keep_analysis.py --run-id transfer01 --arms S4J S4U S4A --seeds 42 43 44
python -B attention/specialization_overview.py --seeds 42 43 44
```

<a id="preservation-progress"></a>
## 12　T 阶段 · 2026-12-16 · 单遍能力保持

[预设研究方案](attention/baseline_preservation_plan.md) · [结论](attention/findings.md) · [复现](attention/runbook.md)

本节时间使用 UTC。进入时位于 feat/attention-experiments，HEAD 5808b91acfdb5285c06c0ba8478841b84e5fc8b2，保留 R、S 的 6 个已修改和 60 个未跟踪文件。改动前 S 阶段交接清单 475 项通过。只用已授权物理卡 1、2、3。02:25 卡 2 仍有其他进程，02:26 后多次采样空闲，卡 1、3 仍有进程。未干预他人任务。先写方案，再于 CPU 开展 T0。

### 02:30 UTC　T0 初步逐题核查、T3 冻结回放启动

独立从 dev.npz 对照 eval_index.csv，三种子 4,686 题次，S6H K1 对 B0 少 86、K2 对 K1 净增 106、最终多 20。其中 B0 原对题净增 66，原错题净增 40。详见 t0audit01/logs/independent-events.log。CPU 正式 T0 核验单独做配置、权重、原始分数重算。T3 小模型 CPU 测试 4 项通过，卡 2 t3replay01/B0/s42 比较 K2 Euler 和保留首轮三步长，日志 t3replay01/logs/first42.gpu2.{log,mem}，后者为每 3 秒整卡驱动占用。

```bash
python -B attention/baseline_audit.py --run-id t0audit01
python -B -m unittest -v attention.test_first_pass_replay
python -Bu ../RecurStudy/run_on_card.py 2 attention/first_pass_replay.py --source-run decision01 --seed 42 --run-id t3replay01
```

### 02:33 UTC　T0 三种子分解与特征完成，T3 三份冻结回放完成

t0audit01/reports/dev42-44/ 核验了 27 份权重和开发集分数。S6H 的实际浅层差 −86，净恢复 +66，原错题净新增 +40。S6E 同为深浅净增 106，拆为 +85 和 +21。t0features01/reports/dev42-44/ 包含事件 ID、分层置信区间及错误交并。三种子重复的 001 在 S6E 有 5 题、4 个题干，在 S6H 为 0。条件词及题型是文本代理。T3 已在卡 2 对种子 42、43、44 回放 B0、同算量 Euler、零步长旁路与三个系数。窗口输出、后缀输出和四项分数在旁路下逐值相同。0.10 比独立 B0 多 4、7、6 题，按方案补充 T3F。见 t3replay01/B0/s<seed>/。卡 2 正做 T1C、T1D 冒烟，接历史 S4J/A 的同权重单遍见证。

```bash
python -B attention/baseline_features.py --source-run t0audit01 --run-id t0features01
for s in 43 44; do python -B ../RecurStudy/run_on_card.py 2 attention/first_pass_replay.py --source-run decision01 --seed "$s" --run-id t3replay01; done
```

### 02:40 UTC　T1 匹配检验通过，短窗口进入正式训练

复用检查确认 transfer01 的 S4J、S4A 种子 42 对应 A、B。新输出 t101/T1{A,B}/s42/single.npz 和 witness.json，1,562 × 4 分数与各自 K1 逐值相等。T1C/D 在 t1smoke01 各跑 2 步通过，训练分配峰值 19.038 GiB，整卡样本最高 24,698 MiB，冒烟均不计分。02:35 起物理卡 2 执行 T1D，再接 C。训练每组 801 步。日志 t101/logs/T1Ds42train.gpu2.log，旁边 .mem 为每 3 秒整卡样本。卡 1、3 他人任务在跑，未共卡训练。CPU 初测 15 项通过，教师缓存训练集核查 t2teacher01/B0/s42/calibration.log。12,126 题有 84 个错误，其中 22 个错误置信度超过 99%。T2C 用原序分数及教师正确掩码。

```bash
python -Bu ../RecurStudy/run_on_card.py 2 attention/short_joint_witness.py --source-run transfer01 --seeds 42 --run-id t101
python -B attention/short_joint_report.py --run-id t101 --source-run transfer01 --seeds 42 --reuse-only
for arm in T1D T1C; do
  python -Bu ../RecurStudy/run_on_card.py 2 attention/short_joint.py --run-id t101 --arm "$arm" --seed 42 --micro-scale 1 --deterministic
  python -Bu ../RecurStudy/run_on_card.py 2 attention/short_joint.py --run-id t101 --arm "$arm" --seed 42 --micro-scale 1 --deterministic --eval
done
```

### 02:46 UTC　T 阶段 CPU 回归与第一个短窗口试验

首次全套 168 项中 1 项默认跳过，开启 ATTENTION_TEST_REAL=1 后 168 项均通过，含真实模型静态配置、分词和模板。见 t0audit01/logs/cpu-with-real.log。T1D 第 2 轮结束，当前在第 3 轮，待重载和 T1C 配对。已补充 T4C/P 的条件设计，是否执行由 T2 结果决定。

```bash
CUDA_VISIBLE_DEVICES="" ATTENTION_TEST_REAL=1 python -B -m unittest -v test_attention attention/test_*.py
```

### 02:54 UTC　种子 42 的 T1D 训练与重载完成

801 步用时 827.008 秒，选第 3 轮。t101/T1D/s42/dev.npz，K1、K2、K3 分别答对 1,013、1,031、1,022 题，B0 为 1,003。K3 主终点净增 19 题，超过 1 pp，值得与 T1C 同时核验新增种子。K2 是诊断，不能替代 K3。t101/logs/T1Ds42train.gpu2.mem 的整卡样本最高 22,961 MiB，框架训练分配峰值 19.422 GiB。02:50:36 启动 T1C，见 t101/logs/T1Cs42train.gpu2.log。下一步生成种子 42 的配对报告，检验交互。

### 03:07 UTC　T1 种子 42 四组配对完成，开始 T2 和 T3F 冒烟

t101/reports/dev42/report.md。K3 正确 A、B、C、D 为 993、1007、1020、1022，B0 为 1003。K3 短窗口效果 +27 / +15 题，保持效果 +14 / +2 题，交互 −12 题 [−3.209, +1.668] pp。暂不支持协同。A、B 的 43、44 同权重复算均已通过，见 t101/logs/reuse4344.log。下一步配对复验 C、D。卡 2 先按顺序执行 t2smoke01 的 T2A、T2B、T2C、T3F，正式单轮继续训练 t201，日志位于对应 logs/。不叠加保持损失，T2D 依赖是否有独立机制价值。

```bash
python -B attention/short_joint_report.py --run-id t101 --source-run transfer01 --seeds 42 --output-dir ../../.local/attention/t101/reports/dev42
python -Bu ../RecurStudy/run_on_card.py 2 attention/short_joint_witness.py --source-run transfer01 --seeds 43 44 --run-id t101
python -B attention/short_joint_report.py --run-id t101 --source-run transfer01 --seeds 43 44 --reuse-only
for arm in T2A T2B T2C T3F; do
  python -Bu ../RecurStudy/run_on_card.py 2 attention/preserve_train.py --arm "$arm" --seed 42 --deterministic --micro-scale 1 --smoke --run-id t2smoke01
done
```

### 03:29 UTC　T2A/B/C 和 T3F 正式单轮完成，触发 T4C/P

卡 2 上先完成四组 t2smoke01 冒烟，再用 t201 运行相同配置的 267 步正式训练。T3F 训练结束到评测之间，卡 2 有一段短时占用，调度检查阻止了第一次评测启动。恢复空闲后仅启动 --eval，未重训。t201/reports/dev42/report.md 已核验四份配置和重载分数。种子 42 的 T2A、T2B、T2C、T3F 主预算为 995、987、993、997 题。相对 B0 均下降。T2C 的教师正确掩码仍覆盖 99.31% 训练集。T3F 也比冻结 first10 低 10 题。不展开 T2D/E。按既定规则转入 T4C/P。卡 2 已开始 t101 的 T1D 种子 43、44 复验。卡 1 的 T1C 启动前查到其他任务刚升至 98% 利用率，暂缓。CPU 完整回归含新增 T4 测试，177 项全通过，日志 t0audit01/logs/cpu-regression.log。

```bash
for arm in T2A T2B T2C T3F; do
  python -Bu ../RecurStudy/run_on_card.py 2 attention/preserve_train.py --run-id t201 --arm "$arm" --seed 42 --deterministic --micro-scale 1
  python -Bu ../RecurStudy/run_on_card.py 2 attention/preserve_train.py --run-id t201 --arm "$arm" --seed 42 --deterministic --micro-scale 1 --eval
done
python -B attention/preserve_report.py --run-id t201 --source-run decision01 --cache-run s5cache01 --replay-run t3replay01 --arms T2A T2B T2C T3F --seeds 42
```

### 03:56 UTC　T1D 补种子完成，T4C 和 T4P 启动冒烟

t101/T1D/s{43,44} 第 3 轮分别答对 K1/K2/K3 1000/1002/1001、998/1020/1010 题。对同种子 B0 的 K3 差 +6、+14，三种子累计 +39，浅预算相对 B0 +17。未在这一步计算未配齐的交互。卡 1 仍在忙，卡 2 转入 t4smoke01，日志 t4smoke01/logs/T4Cs42smoke.gpu2.log。通过后同协议固定 267 步 t401，再补 T1C 的两份训练。

```bash
for seed in 43 44; do
  python -Bu ../RecurStudy/run_on_card.py 2 attention/short_joint.py --run-id t101 --arm T1D --seed "$seed" --deterministic --micro-scale 1
  python -Bu ../RecurStudy/run_on_card.py 2 attention/short_joint.py --run-id t101 --arm T1D --seed "$seed" --deterministic --micro-scale 1 --eval
done
```

### 04:08 UTC　T4C/P 重载与等价性核验完成，T1C 补种子

t401/reports/dev42/report.md。K1 与独立 B0、初始化 K2 与 B0 的 1,562 × 4 分数完全相同，重载后冻结权重逐张量一致。T4C 训练后换答 11、改对 6、改错 2，T4P 改对 4、改错 2。差 +2，配对区间跨零，不扩展。两组新增训练峰值均 3.298 GiB。卡 2 在 T4C 训练时出现其他进程，后续调度检查暂缓了 T4C 评测。在 T4P 的显存量级下核实余量后，用 nice -n 10 接续 T4P 训练与两组评测。K1 / K2 约 4.02 / 4.46 毫秒每题。禁止将这里的共卡时间与 B0 独占时间直接比较。
卡 3 的原任务稳定在 2,832 MiB，启动前驱动余量大于 28 GiB。04:05 启动 T1C 种子 43，日志 t101/logs/T1Cs43train.gpu3.{log,mem}，共卡部分采样剩余 6,548 MiB，其后原任务退出。等待卡 2 的 T1C 种子 44 与两组评测。178 项 CPU 测试通过，日志 t0audit01/logs/cpu-final.log。t101/reports/dev42-detail/ 在 dev42 基础上补充 K2 三位码诊断。

```bash
for arm in T4C T4P; do
  python -Bu ../RecurStudy/run_on_card.py 2 attention/residual_preserve.py --arm "$arm" --seed 42 --deterministic --micro-scale 1 --run-id t4smoke01 --smoke
  python -Bu ../RecurStudy/run_on_card.py 2 attention/residual_preserve.py --arm "$arm" --seed 42 --deterministic --micro-scale 1 --run-id t401
  python -Bu ../RecurStudy/run_on_card.py 2 attention/residual_preserve.py --arm "$arm" --seed 42 --deterministic --micro-scale 1 --run-id t401 --eval
done
python -B attention/residual_report.py --run-id t401 --source-run decision01 --seeds 42
nice -n 10 python -Bu ../RecurStudy/run_on_card.py 3 attention/short_joint.py --run-id t101 --arm T1C --seed 43 --deterministic --micro-scale 1
```

### 04:12 UTC　用户调整物理卡为 3、4

04:09 UTC 取消卡 2 等待队列，未在卡 2 启动 T1C 种子 44。种子 43 留在卡 3，种子 44 已在卡 4 开始，日志 t101/logs/T1Cs44train.gpu4.{log,mem}。后续只用 3、4，统一在卡 4 重载 T1C 的 43 和 44。旧卡 2 证据与测时保留，明确标注来源。补充同卡重测，以免把共卡或跨卡时间解释成结构差异。

```bash
python -Bu ../RecurStudy/run_on_card.py 4 attention/short_joint.py --arm T1C --seed 44 --deterministic --micro-scale 1 --run-id t101
```

### 04:29 UTC　T1 配对复验和统一计时完成，本轮结束

t101/T1C/s43 与 s44 由卡 3、4 训练，801 步，均选第 2 轮。卡 4 重载均通过，见 t101/logs/T1Cs{43,44}eval.gpu4.log。卡号校验保持历史 t101 六份 witness 的原脚本哈希和卡 2 检查，新的记录核对实际 GPU UUID。T1 配对三种子报告 t101/reports/dev42-44/report.md，新增种子单列 dev43-44。逐题八状态复查见 t101/logs/paired-crosscheck.log，各轮对照见 fixed-epochs.log。t3replay01、t201、t401 的旧报告经 CPU 重算与存档逐字节一致。运行 ATTENTION_TEST_REAL=1 的 188 项测试全部通过，见 t0audit01/logs/cpu-cards34.log。

T1C 对独立 B0 逐种子多 17、16、24 题，K1 起点 +23、K3 对 K1 净增 34，合计 +57。新增种子单列 +40，固定最后一轮三种子仍 +54。K3−B0 为 +1.216 pp [−0.192, +2.582]，主交互为 −0.534 pp [−1.961, +0.935]。T1D 对 T1C 首筛 +2，新增种子各 −10 题。T1C 的 K2 总计只比 K3 少 2 题次，仅为诊断。T2 的全参继续训练未保住起点。T4C 的 K1 数值保持成立，第二次调用的新增价值未确认。均不开展进一步组合。

种子 42 在空闲卡 3 统一重放 11 组的 24 个模型预算组合各两次，1,562 × 4 分数每次都与历史记录逐值相等。日志 t101/logs/timing42.gpu3.log，报告 ttime01/reports/dev42/report.md。以同卡结果比较，B0 每题 1.922 毫秒、T1C K2 为 2.152、K3 为 2.422、T1A K3 为 3.206。详见[完整报告](attention/baseline_preservation_results.md)。本阶段共 12 次正式训练、8 次冒烟，另有只读回放与复用核验，无本项目训练、评测或排队进程遗留，未推送、未合并。T 阶段本地交接包存放于 t0audit01/repro，不含检查点或原文题库，完整权重原位保留。

```bash
for seed in 43 44; do python -Bu ../RecurStudy/run_on_card.py 4 attention/short_joint.py --run-id t101 --arm T1C --seed "$seed" --deterministic --micro-scale 1 --eval; done
python -B attention/short_joint_report.py --run-id t101 --source-run transfer01 --seeds 42 43 44 --output-dir ../../.local/attention/t101/reports/dev42-44
python -B attention/short_joint_report.py --run-id t101 --source-run transfer01 --seeds 43 44 --output-dir ../../.local/attention/t101/reports/dev43-44
python -Bu ../RecurStudy/run_on_card.py 3 attention/preservation_timing.py --seed 42 --run-id ttime01
```

以上为已执行命令，原目录不重复写入。**下一步**固定独立 B0 与 T1C 的 K3 主终点，保留 T1A 和 K2 参照，优先在未参与历次筛选的新题干上独立确认。尚无独立确认结果，不开测试集搜索。接手时在仓库根目录先运行以下只读核验。

```bash
git status --short
git branch --show-current
sha256sum -c .local/attention/t0audit01/repro/handoff.sha256 --quiet
nvidia-smi -i 3,4
```

<a id="u-progress"></a>
## 13　U 阶段 · 2026-12-16 · 短循环复验与机制

[启动前研究计划](attention/short_loop_validation_plan.md) · [结论](attention/findings.md) · [复现](attention/runbook.md)

本节时间 UTC。基底 feat/attention-experiments 5808b91acfdb5285c06c0ba8478841b84e5fc8b2。开始时保留前期未提交的 91 个文件，核验上一轮 722 项 SHA-256。只用物理卡 3、4。

### 04:45 UTC　U0 协议锁定与双卡训练

ulock02/lock.json 的 SHA-256 为 074ea9b0808e149ec24c0550cc5480aff2c529b67638f44c0a9d291907775070。只读快照含 25 个归档文件、旧三种子六个训练单元的 30 个摘要，原始配置与实测模型、源码和数据一致。ulock01 保留首次文稿，训练前勘误为 T1C 微批上限 2350、B0 原实现按分批索引选 7600/5400/4200/3500，实际始终单遍。T1C 用 S4J，辅助项实际为零。勘误不改机器配置。U0 的卡 3 B0 45、卡 4 T1C 45 于 04:41 启动，日志 u001/logs/{B0s45train.gpu3,T1Cs45train.gpu4}.log。各自重载后互换跑 46。带探针的种子保留独立权重。已有 MTR、国考、C-Eval 和 LogiQA 测试记录见历史 README，正于 usource01 核实外部原始来源和排重证据。无测试集调参。

```bash
python -Bu ../RecurStudy/run_on_card.py 3 attention/decision_train.py --arm B0 --seed 45 --deterministic --micro-scale 1 --run-id u001
python -Bu ../RecurStudy/run_on_card.py 4 attention/short_joint.py --arm T1C --seed 45 --deterministic --micro-scale 1 --run-id u001
```

### 04:52 UTC　U0-B 复原原始来源，U0-A 运行中

在 usource01/rebuild 中独立复现 exam.py、national.py、RecurStudy/ceval.py、RecurStudy/mtr.py、LoopLab/split_extra.py，原仓库产物不覆盖。四份历史 manifest 逐字节一致，MTR-QA 逻辑剩余 4,570−1,024−3,072=474 题。下载自 DOI 10.57760/sciencedb.23774 的 V1 原始文件 SHA-256 7fc25ac440732a5fe9b849626f0fa0d98535312cc68806bcebf9f99aa355bf6b。筛选与单次评测规则写入 [U0-B 协议](attention/short_loop_holdout.md)，副本及 SHA-256 见 usource01/holdout.sha256。待额外排重后锁定。旧 MTR 划分的重建计数不同于全新独立题数。卡 3 B0 种子 45 完成，988/1562，耗时 276.672 秒，原序重载成功。种子 46 T1C 在 04:46 启动，已保存初始化状态。卡 4 继续种子 45 T1C 后接 B0 46。新版 CPU 测试首次全量通过 209 项，见 u001/logs/cpu-initial.log。

```bash
python -Bu ../RecurStudy/run_on_card.py 3 attention/gradient_capture.py --arm T1C --seed 46 --deterministic --micro-scale 1 --run-id u001
python -Bu ../RecurStudy/run_on_card.py 4 attention/decision_train.py --arm B0 --seed 46 --deterministic --micro-scale 1 --run-id u001
```

### 05:09 UTC　U0 与 U2-A/C/D 完成，U1 进入正式训练

B0 与 T1C 新增种子 45、46 训练与重载全部通过。种子 46 的 T1C 在训练退出瞬间利用率未回落，调度器推迟了评测，卡 3 空闲后仅补 --eval。原 3、新 2、全 5 个种子 K3−B0 分别 +57、+57、+114 题次，新增两种子 +1.825 pp [0.256, 3.393]，全五种子 +1.460 pp [0.321, 2.554]。t101 与 decision01 旧结果原位复用。开发集五种子的 +114 来自起点 +67 和自身额外纠错 +47。逐组数据与题号见 u001/reports/dev42-46/。固定批次的梯度与四个模型的 131 题表示比较在 ugrad01/T1C/s46/、u2observe01/observe/s42/。共同题目核验在 u001/logs/consensus-contrast.log。

unseen01/manifest.json 摘要 4e86482aec4124cb96ea41763038ab37e5e69a8be84140bf9d78731e221f3bcc。474 道排除 20 道，454 个题干，原题和答案不入库。卡 3 推理全部完成后，CPU 只对十组已保存预测同时计分一次。五种子 B0 929/2270，T1C K1 966、K2 1015、K3 1023，K3 对 B0 净增 94 题次，+4.141 pp [1.806, 6.432]。留出集已封存，后续不据此选模型。独立范围限本项目可追溯记录。

u1smoke01 中 B/C/D 均已通过，每组各两步。正式 u101 先跑卡 4 U1B、卡 3 U1C 后接 U1D。日志 u101/logs/<arm>s42train.gpu<card>.log、.mem。下一步核算 U1 的真实算量以及 U2-B、U3、U4 冻结回放。U5 仅用开发集分组交叉拟合。

```bash
python -B attention/validation_report.py --run-id u001 --output-dir ../../.local/attention/u001/reports/dev42-46
python -Bu ../RecurStudy/run_on_card.py 3 attention/gradient_probe.py --run-id ugrad01 --source-run u001 --seed 46
python -Bu ../RecurStudy/run_on_card.py 3 attention/loop_observe.py --seed 42 --run-id u2observe01
python -B attention/unseen_logic.py --prepare --run-id unseen01
for s in 42 43 44 45 46; do python -Bu ../RecurStudy/run_on_card.py 3 attention/unseen_logic.py --infer --run-id unseen01 --seed "$s"; done
python -B attention/unseen_logic.py --report --run-id unseen01
```

上列为已执行记录，禁止重复计分。

### 05:19 UTC　U1 同算量单遍、同更新固定 K3 完成，U3 启动

卡 4 单遍 U1B 完成 1,831 步，按 610、1,221、1,831 选轮。估算前反向算量比 U1E 多 0.0061%，答对 1,008，联合监督 U1E 多 12 题，+0.768 pp [−1.596, 3.143]。卡 3 U1C 同更新次数只用 U1E 的 56.25% 层 token，答对 1,001，U1E 多 19 题。两组区间均跨零。第一轮核对结果 u101/logs/check-U1BC.log。U1D 运行中。为区分预算采样方式与算量，确定继续执行预设 U1Cx 和 U1Dx 两个算量控制组，均限种子 42。

U3 预算冻结回放从卡 4 启动，依次 42、43、44，后接 U2-B 和 U4。U5 CPU 准备已完成，五折按题干分组，配额依次 32、31、31、31、31。低分差路由离线表现值得补测，额外时延列为事后诊断。223 个 CPU 与真实资源测试通过，见 u001/logs/cpu-final.log。日志见各 run/logs，含扩展命令的精确顺序见 [U 复现](attention/runbook.md#u-reproduction)。

```bash
python -B attention/budget_routing.py --prepare --run-id uroute01
for s in 42 43 44; do python -Bu ../RecurStudy/run_on_card.py 4 attention/loop_replay.py --suite budgets --run-id u3replay01 --seed "$s"; done
```

### 05:27 UTC　U1 第一轮与 U2–U5 回放完成，登记 U1B 复验

U1D 801 步选中末次，998 题，U1E 多答对 22 题。比较 u101/reports/dev42/report.md。U1Cx 卡 3、U1Dx 卡 4 冒烟已通过，分别训练 1,424、1,602 步，日志 u101/logs/U1Cxs42train.gpu3.log 和 U1Dxs42train.gpu4.log。卡 3 后续排入 U3S 冒烟、正式训练和 --eval。理由为 u3replay01/reports/dev42-44/ 中 K2 在 4,686 题次只少 2 个正确判断，实测比 K3 快约 11%。K4–6 外推均值不升。

u2replay01/reports/dev42/ 中跳过第二、三次更新的 logits 相同，保留原步长少走一步相对真正 K2 少答对 39 题。u4replay01/reports/dev42/ 中额外轮仅 Attention、仅 FFN 比 K3 少 202、130 题；不满足预设门槛，停止 U4 训练扩展。uroute01/reports/dev42-46/ 与 ugaptime01/timing/s42/ 报告显示低分差路由与固定 K2 耗时接近且校准变差，暂停 U5。计时与原始分数均在独立目录保留，未改用外部留出选路线。

**看到种子 42 后的扩展决定**　只补独立单遍的等算量组 U1B 43、44。该控制组直接检验主要替代解释。单种子上 U1E 多 12 题，区间跨零，NLL 差 0.627。配对复用 decision01/B0 与 t101/T1C 的 42–44，不重新选择配置。按原规则训练 1,831 步，微批上限 2,350，等进度选轮，新增两种子与全部三种子分列。主比较 U1E K3 − U1B K1，U1B − U1A 辅助，沿用题干重采样。两组新增训练无论方向都报告。仅为开发集归因分析，非独立数据确认。

```bash
python -Bu ../RecurStudy/run_on_card.py 4 attention/compute_train.py --arm U1B --seed 43 --deterministic --micro-scale 1 --run-id u101
python -Bu ../RecurStudy/run_on_card.py 3 attention/compute_train.py --arm U1B --seed 44 --deterministic --micro-scale 1 --run-id u101
```

上面两条计划在先前任务结束后运行，每次训练后同命令另加 --eval。

### 05:42 UTC　U1Cx、U1Dx 正式训练和重载通过

卡 3、4 分别训练固定 K3 的 1,424 步和随机预算的 1,602 步。两组均选中末次，开发集 998/1562，彼此换答 386 题，U1E 分别高 1.409 pp [−0.577, 3.442] 和 1.409 pp [−0.575, 3.400]。相对 U1E 估算算量分别多 0.0234%、0.0115%。同算量的随机组正好 801 次 K1、801 次 K3。日志与输出在 u101/ 下。U3S 冒烟通过，13:40 本地时间卡 3 启动 U3S，卡 4 已启动 U1B 43。卡 3 空闲后接 U1B 44。任务日志 u101/logs/U3Ss42train.gpu3.log、U1Bs43train.gpu4.log，评估同名 train 改 eval。

```bash
python -B attention/compute_report.py --run-id u101 --seed 42 --arms U1B U1C U1D U1Cx U1Dx > ../../.local/attention/u101/reports/matched42/report.md
```

成本复核脚本增加了可选种子参数，原种子 42 对照汇总已按字节核对一致。既有 T1C 种子 43、44 的第 3 轮只存汇总分数，固定终点不计算缺少逐题结果的区间。

### 05:55 UTC　U3S 评估完毕，已启动最后一组单遍等算量复验

种子 42 的 K1/K2 联合训练按 K2 选中第三轮。训练估算前反向 43.654 PFLOP，为 T1C 的 93.75%，更新 736.620 秒，峰值 18.789 GiB。K1、K2 答对 1,006、1,021 题。相对 T1C K3 多 1 题，相对同预算 T1C K2 少 4 题，两者区间均跨零。停止组合扩展，结果 u101/reports/all42/。U1B 44 在卡 3 运行，日志 u101/logs/U1Bs44train.gpu3.log，后接重载。新增三种子报告脚本后全套 226 项测试通过，见 u001/logs/cpu-replication.log。

```bash
python -B attention/compute_report.py --run-id u101 --seed 42 --arms U1B U1C U1D U1Cx U1Dx U3S > ../../.local/attention/u101/reports/all42/report.md
# 等 U1B 43 和 44 评测齐备后
python -B attention/compute_replication.py --run-id u101
```

### 06:11 UTC　U 阶段收尾 · 主要验证通过，机制归因仍有不确定性

等算量单遍 U1B 种子 43、44 分别 993、998 题，全部重载通过。新增两种子 T1C 多答对 40 题次，+1.280 pp [−0.384, 2.951]。三种子 U1B 接近原 B0，T1C 相对 U1B 多 52 题次，+1.110 pp [−0.341, 2.566]，估算训练算量比为 1.000184（U1B/T1C）。固定终点仍多 49 题次。计算明细 u101/reports/matched42-44/{report.md,summary.json}。全部 12 次新增正式训练与评测结束，历史 B0、T1C 六个配对单元复用。无运行中任务，14:09 北京时间卡 3、4 已释放。日志保留在各 run 的 logs/。未修改 main、未推送或合并。

从 dev.npz 重新对齐题号和标签并核对 18 组结果，重新校验全部新增正式检查点、锁定源码和原六组 30 个文件摘要，通过。留出集仅核对 manifest，无重复评分。详见 u001/logs/final-check.log、[研究决策与全表](attention/short_loop_validation_results.md)和[复现步骤](attention/runbook.md#u-reproduction)。有 226 项测试通过。分支匹配训练未过前置筛选条件，未执行 U4 训练或 U4-D。保留 K3 主预算与 K2 低成本候选，暂停额外架构和路由探索。

下一步优先在新的、排重的独立数据上同时锁定并比较 U1B 与 T1C。当前没有再次启用 unseen01 的计划。原中文测试集保持原评测边界。交接目录为仓库内 .local/attention/u001/repro/，含本地代码与结果快照，不含训练权重、题库文本或留出金标。只读校验命令如下。

```bash
# 仓库根目录
sha256sum --check .local/attention/u001/repro/archive.sha256
sha256sum --check --quiet .local/attention/u001/repro/handoff.sha256
(cd .local/attention/ulock02 && sha256sum --check --quiet manifest.sha256)
git diff --check
```

<a id="v3-progress"></a>
## 14　2026-12-16　V3 并行隐式推理位置

[预设方案](attention/latent_token_plan.md) · [结果与复现](attention/latent_token_results.md) · [研究结论](attention/findings.md)

### 06:36 UTC　分支、文献、嵌入与模板审计

分支 feat/attention-experiments，HEAD 5808b91acfdb5285c06c0ba8478841b84e5fc8b2。既有 118 项本地变更全部保留。u001/repro 的 1,024 个文件与压缩包摘要通过，未写入原目录。只授权物理卡 3、4。先读 Pause Tokens、CODI、Coconut、LOTUS、LoopFormer 的原文相关章节和可获取的作者实现，适配差异见方案。只用原训练和开发集。

首个边界假设已被否定。latent_audit01/inputs.log 显示 pos[:,5]+1 切分在训练集 8 题会拆开末字。改用每个样本实际长度减 9，并核验完整后缀，训练 12,126 和开发 1,562 全部通过。词嵌入总体标准差 0.029202167，隐式向量以此做 I1 初始化。已登记计划，正式训练尚未启动。下一步模型、冒烟和干预测试，按配对的原批划分复用历史 A 与 C。

```bash
# 仓库根目录
sha256sum --check --quiet .local/attention/u001/repro/handoff.sha256
export PATH="$PWD/.venv/bin:$PATH"
cd QwenLogic/LoopLab
export PYTHONPATH="../RecurStudy:..:../DepthStudy" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" python -Bu ../../.local/attention/latent_audit01/suffix.py
```

### 06:44 UTC　V3 验收通过并启动正式训练

本地模型、训练、报告和测试已实现，训练和评估合用 latent_token_train.py 的 --eval。原始 Qwen3-0.6B 28 层 596,049,920 参数，新增 8,192 个独立 FP32 参数。240 个测试通过。卡 3、4 真实两步冒烟成功，32 题严格重载后所有预算分数完全一致。恢复初值对 B、D 主预算 logits 最大影响各为 0.231、0.363，预测未换答。卡 3 运行真实预检，N=0 在 1,562 题逐值复现 B0、T1C 全预算。独立 Z 一步后各行 BF16 变化 165–203 个元素，恢复后严格等价。3 个不同长度样本拆批时 logits 最大差 0.135，答案相同。显式 mask 与原生路径有 0.206 的最大差，V3-H 必须使用同后端对照。

两组真实初始化哈希 cf0602f7968a26a29d70a5a6a200d6aefd3e96b1df8c92af3fad243625beff38。启动前锁定的 latent_audit01/protocol.sha256 本身摘要 9556595639582056c199d9b5c3a0fd780758d38f2bec714ede61707651e614e8。latent_preflight01/preflight/s42/summary.json 与 latent_smoke01/{V3B,V3D}/s42/train.json 是验收记录。两组正式训练已启动，日志 latent_token01/logs/V3Bs42train.gpu3.log 和 V3Ds42train.gpu4.log，各卡同名 .mem 为整卡采样。训练结束后同命令追加 --eval。下一步安排 D2 同初始冻结对照与 H 诊断。

```bash
ATTENTION_TEST_REAL=1 CUDA_VISIBLE_DEVICES="" python -B -m unittest -v test_attention attention/test_*.py
python -Bu ../RecurStudy/run_on_card.py 3 attention/latent_preflight.py --run-id latent_preflight01
# 下列命令各组先用 --smoke 和 latent_smoke01，再用正式编号
python -Bu ../RecurStudy/run_on_card.py 3 attention/latent_token_train.py --arm V3B --seed 42 --micro-scale 1 --deterministic --run-id latent_token01
python -Bu ../RecurStudy/run_on_card.py 4 attention/latent_token_train.py --arm V3D --seed 42 --micro-scale 1 --deterministic --run-id latent_token01
```

### 06:50 UTC　V3-B 正式运行结束，V3-D2 启动

卡 3 种子 42 的 B 在三轮分别答对 915、983、979 题，选择第二轮。主分 62.932%，相比 A 127 题改对、147 题改错，净 −20，−1.280 pp [−3.397, 0.832]。NLL 1.278、Brier 0.571，优于 A 选中的第三轮，存在选轮差异。恢复向量初值后 3 题换答，净少 2 题。各行向量相对初值位移 0.259%–0.512%，BF16 元素变化比例 53.0%–71.0%。未触发单遍多种子。结果 latent_token01/reports/single42/，B 训练 289.010 秒，峰值 23.532 GiB。

卡 3 转 V3D2，冒烟通过，训练日志 latent_token01/logs/V3D2s42train.gpu3.log。卡 4 V3D 尚在训练。D 完成后安排逐项干预和原生观测。将小幅学习率修正限定在以下情形。若 D 的每行位移均不足 1%，恢复初值换答小于开发集的 1%，同时 D 对 C 和冻结控制都没有 0.5 pp 净增，则可单独尝试一次 Z 使用 5× 峰值学习率，原主干不变。不得按开发集做多倍率搜索。这是看到 B 后提出的探索判据。

```bash
python -B attention/latent_token_report.py --run-id latent_token01 --tag single42 --arms V3B --seeds 42
python -Bu ../RecurStudy/run_on_card.py 3 attention/latent_token_train.py --arm V3D2 --seed 42 --micro-scale 1 --deterministic --run-id latent_token01
```

### 06:59 UTC　V3-D 主体训练、评估与 V3-H 表征观测完成

V3D 训练三轮 934、982、1016，按 K3 选择第三轮。K1/K2/K3 分别答对 1004/1025/1016，对 C 分别 +2/0/−4。主比较 −0.256 pp [−2.111, 1.665]，相对 C 改对 114，改错 118。交互项 +1.024 pp [−1.731, 3.839]，单遍实验下降更大。D 与 C 的全预算均错各 455 题，脱离 103 又陷入 103。没有达到多种子门槛。见 latent_token01/reports/base42/。K3 恢复初值 1,562 题均未换答，BF16 各行改变 46.8%–65.9%，相对位移 0.208%–0.414%。

卡 4 先完成 latent_observe01，后进入 latent_intervene01，完整干预日志 latent_intervene01/logs/intervene42.gpu4.log。131 道固定题的第三轮有效秩 6.93/8，状态仍含跨题差异，未见严重坍缩。卡 3 继续 D2。后续同卡计时及相同长度控制组，学习率判据等 D2 才能判断。

```bash
python -B attention/latent_token_report.py --run-id latent_token01 --tag base42 --arms V3B V3D --seeds 42
python -Bu ../RecurStudy/run_on_card.py 4 attention/latent_token_diagnostics.py --suite observe --source-run latent_token01 --seed 42 --run-id latent_observe01
python -B attention/latent_token_diagnostics.py --report --suite observe --run-id latent_observe01
python -Bu ../RecurStudy/run_on_card.py 4 attention/latent_token_diagnostics.py --suite intervene --source-run latent_token01 --seed 42 --run-id latent_intervene01
```

### 07:05 UTC　D2 与干预、重复计时完成，触发一次学习率诊断

D2 以与 D 完全相同的八行随机向量冻结参与主干训练。K1/K2/K3 为 998、1014、1021 题。D@3−D2@3 改对 91、改错 96，净 −5，−0.320 pp [−2.040, 1.351]。主比较、同初值控制和输入替换均未支持可学习增量。符合此前位移、换答和收益判据，已决定仅进行一次 5× 向量学习率干预。该补充使用独立入口，原训练文件与主干超参数保持原状。251 个测试通过，见 latent_audit01/tests-with-diagnostics.log。

V3-H 全部实验结束。屏蔽整个模板后缀读取新增位置时仅 10 道题换答，另行置零复算分数完全不变。每层遮罩均实际送达 SDPA。四轮同卡 32 次重载预测全部逐值复现，D@3 均值 2.437 毫秒/题，比 C 多 3.14%。报告分别位于 latent_intervene01、latent_observe01、latent_time01 的 reports/dev42/ 和 latent_token01/reports/frozen42/。卡 4 启动 V3D1 固定句点，卡 3 启动 V3D4 共享向量，各自冒烟通过，日志 latent_token01/logs/V3D1s42train.gpu4.log 与 V3D4s42train.gpu3.log。随后卡 4 进行学习率干预。暂不启动额外长度或局部双向计算。

```bash
python -B attention/latent_token_diagnostics.py --report --suite intervene --run-id latent_intervene01
python -Bu ../RecurStudy/run_on_card.py 4 attention/latent_token_timing.py --source-run latent_token01 --run-id latent_time01
python -B attention/latent_token_report.py --run-id latent_token01 --tag frozen42 --arms V3B V3D V3D2 --seeds 42
python -Bu ../RecurStudy/run_on_card.py 4 attention/latent_token_train.py --arm V3D1 --seed 42 --micro-scale 1 --deterministic --run-id latent_token01
python -Bu ../RecurStudy/run_on_card.py 3 attention/latent_token_train.py --arm V3D4 --seed 42 --micro-scale 1 --deterministic --run-id latent_token01
```

### 07:20 UTC　同长度对照完成，限制额外试验规模

主报告 latent_token01/reports/controls42/。D1 冻结句点选第二轮 1000 题，D4 单行共享选第三轮 1007 题。D 优于 D1 和 D4 各 16、9 题，两个区间均跨零，且不优于 D2 和 C。主比较不扩种。已完成 252 个测试，详见 latent_audit01/tests-lr-report.log。单独学习率实验通过两步冒烟，卡 4 日志 latent_lr5_01/logs/V3Ds42train.gpu4.log。

**长度试验取舍**　D 在 K2 与 C 持平且概率指标略好，K3 增时约 3.14%。额外位置整组屏蔽影响很小。只允许卡 3 在相同 LR 下做一次分别训练的 E4，检验位置减半能否以更小开销保留或改善 K2 的表现。保持 K3 为主预算，以 D 的前四行初始化。仍按对 C@3 多 8 题的主门槛，不因 K2 事后上升替换。若不能改善则不做 N16、双向与局部更新，不把长度和新学习率组合。

```bash
python -B attention/latent_token_report.py --run-id latent_token01 --tag controls42 --arms V3B V3D V3D1 V3D2 V3D4 --seeds 42
python -Bu ../RecurStudy/run_on_card.py 4 attention/latent_lr_probe.py --arm V3D --seed 42 --micro-scale 1 --deterministic --run-id latent_lr5_01
python -Bu ../RecurStudy/run_on_card.py 3 attention/latent_token_train.py --arm V3E4 --seed 42 --micro-scale 1 --deterministic --run-id latent_token01
```

### 07:42 UTC　V3-E4 和学习率诊断结束，停止扩展

卡 3 的 E4 在 seed 42 三预算分别答对 996、1010、1004 题。K3 相比 C 改对 94、改错 110，净 −16。卡 4 的 D 独立向量 5× 学习率探针答对 1003、1026、1015 题。K3 对 C 改对 111、改错 116，净 −5。主干维持 1e−5，向量升至 5e−5，801 步逐步核对。八行相对位移达到 1.834%–3.097%，BF16 元素变化率 89.06%–94.04%。恢复初值改变 5 道预测。增加更新幅度后仍未超过主对照。两个补充任务的评测时段出现其他用户负载，保留原始日志，不拿这两次计时推断加速。详见 latent_token01/logs/V3E4s42eval.gpu3.{log,mem} 和 latent_lr5_01/logs/V3Ds42eval.gpu4.{log,mem}。

七次正式训练共 5,607 步，训练合计 5,058.80 卡秒。最终完整结果见 [V3 报告](attention/latent_token_results.md)、latent_token01/reports/size42/ 与 latent_lr5_01/reports/dev42/。252 项测试通过，latent_audit01/tests-lr-report.log。独立 CPU 脚本核对协议清单、7 组模型文件、初值、更新与题号，重算逐题分数对应的正确数，全部通过，见 latent_audit01/final-check.log。以下为已运行的历史命令，训练和报告编号勿覆盖。

```bash
python -Bu ../RecurStudy/run_on_card.py 3 attention/latent_token_train.py --arm V3E4 --seed 42 --micro-scale 1 --deterministic --run-id latent_token01 --eval
python -Bu ../RecurStudy/run_on_card.py 4 attention/latent_lr_probe.py --arm V3D --seed 42 --micro-scale 1 --deterministic --run-id latent_lr5_01 --eval
python -B attention/latent_token_report.py --run-id latent_token01 --tag size42 --arms V3B V3D V3D1 V3D2 V3D4 V3E4 --seeds 42
python -B attention/latent_lr_report.py
CUDA_VISIBLE_DEVICES="" python -B ../../.local/attention/latent_audit01/recheck.py
```

**交接和下一步**　卡 3、4 上本阶段任务均已结束，无待跑队列。保留 T1-C 为主候选。只用种子 42 的旧开发集筛选，未开封独立题或使用测试集。新方案均未达到 K3 相对 C 净增 8 题的条件。暂停扩种、N16、F/G 和学习率搜索。若再次立项，优先验证如何使答案端真正使用位置中的信息。按[复现命令](attention/runbook.md#v3-reproduce)校验 .local/attention/latent_token01/repro/v3-stage-handoff.tar.gz、handoff.sha256 与 latent_audit01/protocol.sha256。工作区保留原有未提交改动，未推送、合并。

<a id="v4-progress"></a>
## 15. V4 · 隐空间信息的利用

2026-12-16，在启动实验前登记[方案](attention/latent_utilization_plan.md)，另见[实验报告](attention/latent_utilization_results.md)。分支 feat/attention-experiments，5808b91acfdb5285c06c0ba8478841b84e5fc8b2。原工作区有 134 项未提交，开工前按 latent_token01/repro/handoff.sha256 核对 1,194 个历史文件全部通过。保留全部成果。使用仓库 .venv，Python 3.12.9、torch 2.8.0+cu128、CUDA 12.8、transformers 5.16.1、numpy 2.2.6；只允许物理卡 3、4，先冻结提取与交换。卡上有其他进程，将低显存诊断与大显存训练分开调度。

### 07:57 UTC　原始单元与数据核对

在 LoopLab 执行 CUDA_VISIBLE_DEVICES="" python -B ../../.local/attention/latent_util_audit01/inputs.py。基座、中文数据清单、五套权重与 dev 逐题分数摘要一致，见 latent_util_audit01/inputs.log。确认训练题号 13276 出现两次，对应不同题和标签，必须按行号保留。原始 train、dev 题干无交叉。V4-0 拟用 latent_utilization01，V4-0B 用 latent_swap01。所有诊断为 seed 42。仅在正式主预算高于匹配 T1-C 时才考虑扩种，优先 +8 题；不因单独机制指标、次预算优势或历史五种子均值启动新种子。

### 08:07 UTC　五个冻结模型和 V4-0B 完成，进入辅助监督

原生 dev 各预算分数逐值复现。latent_utilization01/{D,C,B,D2,LR5}/s42/ 保存 BF16 特征，probe/ 保存划分、选择、每题分数与报告。C、B 卡 3，D、D2、LR5 卡 4。各自执行 python -Bu ../RecurStudy/run_on_card.py <卡> attention/latent_features.py --arm <组> --run-id latent_utilization01 和 CPU python -B attention/latent_probe.py --arm <组> --run-id latent_utilization01 --threads 8，最后 --arm ALL；合并在 reports/probe42/。D 的联合探针相对末位 +1，对答案加文本 −1，暂停 2C。第三轮隐式均值仅 449 题，后置层后 764 题。事后核对 64 次训练标签重排，见 latent_util_audit01/negative.py 和 negative.json。

卡 3 使用 attention/latent_swap.py --run-id latent_swap01，两次原生前向，72 种交换通过输入、末层后和自换校验。CPU 在同一入口追加 --report 及执行 attention/latent_swap_subset.py --run-id latent_swap01。1,562 题异标签直接交换三个出口翻转 5/8/6，均没有新换成供体标签的题，见 reports/dev42/ 及等长子集 reports/dev42_equal/。冻结证据不支持融合，仍需端到端检验直接标签监督。

V41A/T 都先跑 2 步并重载 32 题，含辅助头均逐值一致。卡上其他任务约占 10.5 GiB，原联合训练峰值余量不足，两组统一启用 --checkpoint，每两层非重入重算，保留原批划分。烟测峰值 10.467 / 10.457 GiB。V41T 的头与 A 相同，取后缀前最后 8 个普通文本位置平均；0.1 CE 只加在 K3 最后一步出口。两组都保留 K1/K3 原主损失。配对头相同初始化，训练与评测源码已锁定。下一步在卡 4 跑 V41A、卡 3 跑 V41T。命令为 python -Bu ../RecurStudy/run_on_card.py <卡> attention/latent_util_train.py --run-id latent_util_train01 --arm <组> --seed 42 --micro-scale 1 --deterministic --checkpoint，训练后单独追加 --eval。冒烟用 latent_util_smoke01 和 --smoke。见各编号 logs/，代码清单在 latent_util_audit01/*.sha256。

### 08:22 UTC　授权改为物理卡 4、5、6、7，每卡至多一个 GPU 任务

V4-0 和 0B 已结束。用户随后将 GPU 切换为 4–7。停止本项目在卡 3 的 V41T 和待跑的卡 3 复核，不影响他人任务。卡 3 的 V41T 最后打印第 320 步，保存第一轮权重及配置于 latent_util_train01/V41T/s42-partial-gpu3/，日志 V41Ts42train.gpu3.log。中断任务未保存优化器状态，保留原权重，不参与统计。改用卡 5 同初值从第 1 步重跑 V41T，独立迁卡冒烟 latent_util_switch01 与卡 3 的两步、主辅重载和位移逐值一致。卡 4 继续原 V41A。卡 6、7 分别启动 V42A、V42T，八个隐式或最后八个普通文本位置经平均、原 RMSNorm 与等参数 FP32 四类线性头读出。两组真机冒烟均通过，已正式训练。每组仅 seed 42。四卡有其他任务共用，各组训练峰值和耗时单列，不能将混用下的时延差异解释成结构优劣。

换卡命令为 python -Bu ../RecurStudy/run_on_card.py <4–7> attention/latent_util_dispatch.py --arm <组> --seed 42 --micro-scale 1 --deterministic --checkpoint --run-id latent_util_train01。冒烟单独使用 latent_util_smoke01 或迁卡复核的 latent_util_switch01 并带 --smoke。重载另外带 --eval。新入口逐次核对物理 UUID，训练、优化器、模型源保持原摘要。入口记录 dispatch_{smoke,train,eval}.json。报告核验扩到本机历史卡 3 与当前 4–7 的 UUID；旧 aux.sha256 中报告源码摘要在切卡前生成，当前使用 aux_current.sha256。此前 285 项 CPU 测试通过。各组日志 latent_util_train01/logs/<组>s42{train,eval}.gpu<卡号>.{log,mem}。下一步用卡 4 复核 V41A 和 V3D，等直接读出 A 与文本对照结果后核对配对差。

### 08:40 UTC　V41A 主训练与机制诊断完成，未触发扩种

卡 4 V41A 训练 801 步后按 K3 选择第三轮。1,019 / 1,022 / 1,020，K3 相对 T1-C 改对改错均 112，净 0。见 latent_util_train01/reports/first42/。V41A、V3D 先后在卡 4 执行 attention/latent_util_mechanism.py --arm <组> --run-id latent_mechanism01，CPU 依次 --probe、--report。末层隐式均值探针增 158 题，但第三轮出口只增 3，末层答案+隐式对答案单独使用净 0。屏蔽后缀换答 45，净减 5 题。结果见 latent_mechanism01/reports/dev42/。追加同供体交换与末八行文本机制复核，仅用现有权重。首个 V41T 候选与换卡前 315 个状态张量和检查点 SHA 均一致，见 latent_util_audit01/epoch1-transfer.log。切卡后完整 288 个测试通过，见 tests-v4-dispatch.log。

V42A、V42T 第二轮分别答对 972、884，尚未选轮。卡 4 在机制诊断后启动 V42B，卡 6 待 V42A 正式重载完成后安排 V42U。两者都保留原 LM 头，分别取最后一行隐式位置及后缀前的最后一行普通文本，同 K1/K3 联合监督、同种子。日志仍在 latent_util_train01/logs/。

### 08:50 UTC　V41T 和 V42A/T 正式结果

卡 5 的 V41T K3 为 999，卡 6 的 V42A 为 995，卡 7 的 V42T 为 891。运行 attention/latent_util_report.py --run-id latent_util_train01 --arms V41A V41T --tag aux42，另用 --arms V42A V42T --tag mean42。辅助监督相对各自对照的增益差为 +25 题 [−0.896, +4.049] pp。V42A 相对 V42T 多 104，较 T1-C 少 25。没有主预算提升，未扩大训练种子。历史复核使用 attention/latent_error_overlap.py --run-id latent_util_train01 --arms V41A V41T V42A V42T --tag first_overlap42，仅取已有五种子的 T1-C 错题重叠作背景。

卡 7 冻结回放 attention/latent_aux_swap.py --run-id latent_aux_swap01 后 CPU 追加 --report。复用同一供体，V41A 直接异标签交换的换答数 27/32/39，V3D 为 5/8/6；第三轮转向供体标签 7 题、转离 10 题。卡 5 对 V41T 与 T1-C 另做末八行文本对照。V42B/U 分别在卡 4、6 训练，沿用同一 seed。V4-3/4 先做小规模冻结路径诊断，检验强制后缀仅读八行能否保留现有判断，不从冻结分布外结果直接得出匹配训练结论。

### 08:58 UTC　追加等宽文本探针与强制瓶颈冻结检查

卡 5 用 attention/latent_text_probe.py --run-id latent_text_probe01 分别 --arm V41T 与 --arm C，CPU --report。末八行文本探针净增 11，隐式行净增 158，两者差 +147。卡 5 V3D 和卡 7 V41A 使用 attention/latent_bottleneck_replay.py --arm <组> --run-id latent_route01，CPU 追加 --report。见各自 reports/dev42/ 和 logs/。冻结权重屏蔽整段后缀直读题面时，两组严格瓶颈分别 380、429 题，均仅选择 A、D。只在第 10–27 层读隐式位置时为 391、636 题。固定首批替换题面，双路径阻断全程逐值不变，保留隐式路径从第二层起出现变化。此为冻结扰动，未做 V4-3/4 匹配训练。

下一步固定 18 次可见调用，保留原文直读，检查早晚差异能否在更接近正常推理的路径中复现。计划卡 5、7 继续冻结复核。卡 4、6 的 V42B/U 仍在训练。六组正式重载后在卡 7 顺序交错测 K3，与同卡历史 T1C 及 V3D 比较。

### 09:03 UTC　保留原文的早晚对照完成

卡 5 V3D、卡 7 V41A 使用 attention/latent_route_control.py --run-id latent_rctrl01 --arm <组>，CPU --report。两组各核对 5,184 次真实 SDPA 掩码，显式因果及完全关闭后缀读隐式两对照逐值复现。V41A 在仅保留隐式路径时晚读比早读多 207 题，恢复原文直读后少 2 题 [−0.896, +0.639] pp，V3D 为 0 题。两路径切换改变预测选项分布，冻结回放结果不能支持新增延后读取训练或宣称逻辑分工。

V42B 第二轮 K3 为 1,021 题，较 T1-C 多 1。等第三轮、正式重载和文本匹配对照，按事前小幅正值复核规则，不由中途分数触发复验。新检查将以 attention/latent_last_route.py --run-id latent_readpath01 在卡 5 复核最后一行对前七行的依赖。CPU 全套此前 299 项通过，新检查加入后重跑。

### 09:06 UTC　V4-2B 正式结果与扩种前复核条件

卡 4 第二轮入选 1,021，第三轮 1,019。CPU attention/latent_util_report.py --run-id latent_util_train01 --arms V42B --tag last42。原生 K3 对 T1-C 改对 142、改错 141，+0.064 pp [−2.046, +2.121]。K2 为 1,030，只作旁证。卡 5 的 attention/latent_last_route.py --run-id latent_readpath01 冻结回放，CPU --report。统一 MATH 因果 1,020，禁读 R1–7 为 883，仅后置层禁读 882，仅前段禁读 1,020。首批双阻断对改题面逐值不变，禁读前七行时将这七行置零也逐值不变。全套 306 项 CPU 测试通过，见 latent_util_audit01/tests-v4-controls.log。卡 6 对照 V42U 尚未完成。

V4-2B 虽仅多 1 题，但阻断效应较大。用卡 4 或 5 再做一次原生路径的同供体交换，检查是否携带方向性、本题特异的信息。此项是已看屏蔽结果后的探索性复核。补种必须先有主预算正提升。对这项不足 8 题的微小正值，仅当 V42B 同时优于 V42U，且保持路径和长度不动时，前七行的异标签置换会使准确率下降、并有明确指向供体真值的效应，才按独立机制价值考虑三种子。以配对区间和等长、范数匹配、同标签检查判断方向。若只有遮挡效应或仅次预算较好则不补种。

### 09:13 UTC　仅对 V4-2B 扩至三种子，锁定复验问题

卡 6 V42U 1,006 题。V42B 对 V42U 多 15 题，对 T1-C 多 1 题，均为微弱点估计，配对区间含零。卡 4 attention/latent_last_swap.py --run-id latent_lswap01 加 CPU --report。前七行在第 19 层后（零基 after18）换入异标签题，原生 1,021 降至 810、421 题换答、转向供体真值 178、转离 31。净转入率区间 [7.682, 11.211] pp。范数匹配、等长子集方向相同。同标签供体仅少 19 题。置换保持原生后端，减轻了掩码改变选项偏置的疑虑。主任务正值且有独立机制信号，满足前述小幅正值复核条件。只补跑 V42B，其他五个新组均无提升。卡 7 的八组同卡 K3 计时启动。

先在卡 4 与 6 分别对 43、44 进行真机冒烟，再从基座执行同样的 801 步训练和独立重载。入口 attention/latent_util_repeat.py --arm V42B --seed <43或44> --deterministic --micro-scale 1 --checkpoint，独立批次 latent_repeat_smoke01 加 --smoke，正式 latent_repeat01 及追加 --eval，日志在各自 logs/。主比较固定 V42B K3 减配对 t101/T1C K3。另报新两种子和含探索种子三种子结果。复用相同的冻结供体表，锁定主要机制为 after18 交换 R1–7，异标签转向供体真值净率和准确率变化。用同标签、范数匹配和严格等长作敏感性检查。不得在新种子另选层，其他预算不用于选型。这里检验随机性，同一开发集仍有选型偏差。

### 09:18 UTC　新增复验训练已启动，种子 42 全量数据归档核验通过

V42B 43、44 分别在物理 4 和 6 上跑完两步、重载和梯度冒烟，再以同卡启动 latent_repeat01 训练。卡 4 与其他任务共享，监测余量，保留统一微批。原六组主结果、错题和审计在 latent_util_train01/reports/{full42,overlap42}/ 和 latent_util_audit01/final-readback.log。六组 4,806 次更新，8,780.291 秒，计入激活重算约 379.934 PFLOP。卡 7 attention/latent_util_timing.py --run-id latent_util_time01 --source-run latent_util_train01 --arms V41A V41T V42A V42T V42B V42U 已结束，八组四轮复现全分数，V42B/T1C 中位比 1.02853。此前 312 项 CPU 测试通过。另用 byletter.py 验证屏蔽偏置。后续在同题干重采样之外复核供体信号是否超过向其他错误答案的偏移。

### 09:24 UTC　两个复验种子完成第一轮，锁定指标后等待完整选轮

V42B 43 / 44 第一轮各 954、942 题。复验配置相对 42 只变更 run_id、seed、initialization、environment。完整 CPU 322 项通过，日志 latent_util_audit01/tests-v4-replication.log。卡 4/6 正在训练，后续各自独立重载。卡 5/7 分别在 43/44 评测结束后使用 attention/latent_repeat_swap.py --run-id latent_rswap01 --seed <种子> 重放。CPU 使用 attention/latent_repeat_report.py --run-id latent_repeat01 和 attention/latent_repeat_swap.py --run-id latent_rswap01 --report。检查供体方向是否只是一般错误率上升，使用 attention/latent_swap_specificity.py --run-id latent_specific01 --seeds 42 43 44，筛选阶段 --seeds 42 的结果已在 latent_specific01/reports/dev42/。

### 09:45 UTC　V4 闭环，所有训练、评测和干预结束

物理卡 4 的 43、卡 6 的 44 均完成 801 步和独立重载。新种子全部选中第二轮，分别 981 和 999 题，对应 T1-C 为 1,011 和 1,020。新两种子改对 258、改错 309，−1.633 pp [−3.171, −0.096]。三种子合计改对 400、改错 450，−1.067 pp [−2.361, +0.192]。主报告 latent_repeat01/reports/paired/，训练和评测日志 latent_repeat01/logs/。新两种子在 K1 时已少 26 题次，K3 再扩大 25 题次。种子 42 的概率质量优势也没有在两个新种子上维持。所有训练计时合计 11,686.963 秒、6,408 次更新，约 509.05 PFLOP，另有中断和诊断成本。

卡 5/7 完成 43/44 前七行交换，输出 latent_rswap01/reports/dev42-44/ 及 latent_specific01/reports/dev42-44/。预先锁定零基 after18，新增两种子平均净转向供体真值 +7.779 pp [6.314, 9.227]，准确率变化 −11.492 pp。按其余错误选项和长度复核仍有供体方向性。第三轮出口未复现类似强度的定向传递。只把该观察解释为传递题目相关信息。

在 LoopLab 的 CPU 环境可用 python -B ../../.local/attention/latent_util_audit01/verify_repeat.py 复核。独立回读见 readback-repeat.log，各预算逐项匹配，paired_cases.py 已导出 paired-dev-cases.csv，43/44 共同改对 19、共同改错 37 题。正式结果和归档校验命令见 attention/runbook.md。代码、日志、文档和分数归档目标 latent_util_train01/repro/v4-stage-handoff.tar.gz，排除模型、训练题库、隐藏状态缓存和封存数据。V4-0/0B 登记方案保持最初 SHA，后续卡号与决策以本节为准。Git 分支 feat/attention-experiments，基线 5808b91，原工作区改动保留，未推送、未合并。

四张卡本项目均无在跑任务。不补五种子，不继续扩大通用位置，保留 T1-C。V4-3/4 仅冻结干预，尚未训练，5–7 尚未开展。下一步优先按上述清单检查错误模式，另立数据与教师监督研究计划。本轮不新增数据或教师，未使用测试集或封存数据调参。

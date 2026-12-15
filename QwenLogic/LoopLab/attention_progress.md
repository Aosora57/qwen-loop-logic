# 注意力实验进度与交接记录

**更新时间**　2026-12-15（UTC）  
**当前分支**　`feat/attention-experiments`（已推送至 `origin/feat/attention-experiments`，未合并 main）  
**方案文档**　[attention_experiment_plan.md](attention_experiment_plan.md)（从原项目 `D:\NLP` 复制到本仓库）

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

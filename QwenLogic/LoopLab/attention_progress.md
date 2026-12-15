# 注意力实验进度与交接记录

**Linux 最新进度见[第 11 节](#linux-progress)**　按最新指示使用物理 GPU 2、3、4、5，最多四个并发进程，正式 dev 计时统一卡 2。第 1–10 节是 Windows 迁移前的历史记录，勿重复启动同名批次。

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

**最新状态**　gatepilot01 的 11 次正式训练、独立 dev 评测、4 次同权重干预和两份报告均已完成。E6 止于种子 42，B0、E5、E7 已复验种子 42、43、44。保留 B0，无在途任务。[研究结论](attention/findings.md)汇总结果和限制，详细运行记录见第 11 节末尾。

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

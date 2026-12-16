# Linux 上运行循环注意力实验

当前 [V4 阶段](latent_utilization_plan.md)使用物理卡 4、5、6、7。切卡前冻结诊断的历史卡号为 3、4。[V3 阶段](#v3-reproduce)保留原始隐式位置对照。[U 阶段复现](#u-reproduction)保留原协议。[T 阶段复现](#t-reproduction)在下方。历史批次见 [R 阶段复现](decision_plan.md#复现入口)和下方门控与阶段 A 说明，旧示例卡号不代表本轮分配。

从仓库根目录执行。脚本使用仓库的 `.venv/bin/python`（Python 3.11+），需要已安装 CUDA 版 PyTorch 和匹配的 Transformers，备齐 `QwenLogic/model/` 和 `QwenLogic/data/{train,dev,test}_zh.txt`。环境与配对设置见[交接记录第 11 节](../attention_progress.md)。

<a id="v4-reproduce"></a>
## V4 隐空间信息的利用

[方案](latent_utilization_plan.md) · [实验结果](latent_utilization_results.md) · [按阶段日志](../attention_progress.md#v4-progress)

历史编号只读。以下提供可另起批次的命令，数据源固定为 t101/T1C、latent_token01/{V3B,V3D,V3D2}、latent_lr5_01/V3D 的 s42，并需要 ulock02、u001、decision01 及其清单。若只复核本次结果，直接读取原始 reports 与 s42/probe，避免重复启动。每张物理卡同一时刻至多一个本项目 GPU 进程。历史冻结提取、交换和机制脚本保留原 3、4 校验，换卡后仅在交集卡 4 上复现。新训练入口 latent_util_dispatch.py 按物理 UUID 核验 4–7，另存调度记录。原 V41A 在切卡前从 latent_util_train.py 启动并留在卡 4。先用 nvidia-smi 检查其他任务与显存。记录日志时同时采集设备占用，模型峰值采用各脚本内单进程测量。

```bash
# 仓库根目录；以下各段共用一个 Bash 会话
set -euo pipefail
set -C
export PATH="$PWD/.venv/bin:$PATH"
cd QwenLogic/LoopLab
export PYTHONPATH="../RecurStudy:..:../DepthStudy"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
batch="util-$(date -u +%Y%m%dT%H%M%SZ)"
feat="$batch-features"
swap="$batch-swap"
tr="$batch-training"
smoke="$batch-smoke"
mech="$batch-mechanism"
util_cpu() { CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python -B "$@"; }
util_card() {
  case "$1" in 4|5|6|7) ;; *) return 2 ;; esac
  python -Bu ../RecurStudy/run_on_card.py "$@"
}
ATTENTION_TEST_REAL=1 CUDA_VISIBLE_DEVICES="" python -B -m unittest -v test_attention attention/test_*.py
```

### 冻结特征、探针和交换

本次 feat 为 latent_utilization01，swap 为 latent_swap01。特征按原行保存，两行题号重复仍分开处理。卡 3 原在跑的 V41T 仅保留第一轮检查点，不计入结果。卡 5 从头重跑。训练集内部选择正则后全训练集重拟合，一次性读取 dev 评分。单臂输出在各自的 s42/probe/，跨臂汇总在 reports/probe42/。V4-0B 的原始分数和供体索引在 V3D/s42/scores.npz，完整和三类供体均等长的分析分别在 reports/dev42 和 reports/dev42_equal。

```bash
for arm in D D2 LR5; do
  util_card 4 attention/latent_features.py --arm "$arm" --run-id "$feat"
done
for arm in C B; do
  util_card 4 attention/latent_features.py --arm "$arm" --run-id "$feat"
done
for arm in D C B D2 LR5 ALL; do
  util_cpu attention/latent_probe.py --arm "$arm" --run-id "$feat" --threads 8
done
util_card 4 attention/latent_swap.py --run-id "$swap"
util_cpu attention/latent_swap.py --report --run-id "$swap"
util_cpu attention/latent_swap_subset.py --run-id "$swap"
```

### 辅助监督、训练对照和机制复核

本次 tr 为 latent_util_train01，smoke 为 latent_util_smoke01，mech 为 latent_mechanism01。新训练统一在两个 Transformer 层组成的段上使用非重入激活检查点，训练时每段前向再执行一次。保留原批次和微批。评测带相同配置标志，推理没有重算。先检查冒烟的重载、梯度和实际位移，再开始正式训练。新种子必须先满足 seed 42 的主任务提升条件，当前筛选脚本限定种子 42。

```bash
util_fit() {
  local gpu="$1" arm="$2" rid="$3"
  shift 3
  util_card "$gpu" attention/latent_util_dispatch.py --arm "$arm" --run-id "$rid" \
    --seed 42 --micro-scale 1 --deterministic --checkpoint "$@"
}
util_fit 4 V41A "$smoke" --smoke
util_fit 5 V41T "$smoke" --smoke
util_fit 4 V41A "$tr"
util_fit 5 V41T "$tr"
util_fit 4 V41A "$tr" --eval
util_fit 5 V41T "$tr" --eval
util_cpu attention/latent_util_report.py --run-id "$tr" --arms V41A V41T --tag aux42
mechanism=(attention/latent_util_mechanism.py --run-id "$mech" --source-run "$tr" --probe-run "$feat")
util_card 4 "${mechanism[@]}" --arm V3D
util_card 4 "${mechanism[@]}" --arm V41A
util_cpu "${mechanism[@]}" --probe --threads 8
util_cpu "${mechanism[@]}" --report
```

### V4-2 直接读出与复核

T 为普通文本连续八行均值，U 为最后一行普通文本。正式计算中 V42B 在卡 4、V42U 在卡 6，V42A 在卡 6、V42T 在卡 7。这些脚本会拒绝覆盖结果。先检查每对冒烟，再运行完整训练和独立重载。没有隐式位置的文本对照不改变输入表。

```bash
for pair in '6 V42A' '7 V42T' '4 V42B' '6 V42U'; do
  read -r gpu arm <<< "$pair"
  util_fit "$gpu" "$arm" "$smoke" --smoke
  util_fit "$gpu" "$arm" "$tr"
  util_fit "$gpu" "$arm" "$tr" --eval
done
all_v4=(V41A V41T V42A V42T V42B V42U)
util_cpu attention/latent_util_report.py --run-id "$tr" --arms "${all_v4[@]}" --tag full42
util_cpu attention/latent_error_overlap.py --run-id "$tr" --arms "${all_v4[@]}" --tag overlap42
```

### 在本次归档上追加的冻结诊断

下列补充复核引用原批次 latent_utilization01、latent_swap01、latent_util_train01 和 latent_mechanism01。复算前先确认四套源数据齐备。产物分别位于 latent_aux_swap01、latent_text_probe01 的 reports/dev42/，下方给出新输出编号。标签用于诊断分组，机制干预成绩不能用于模型选型。

```bash
util_card 7 attention/latent_aux_swap.py --run-id "$batch-auxswap"
util_cpu attention/latent_aux_swap.py --run-id "$batch-auxswap" --report
util_card 5 attention/latent_text_probe.py --run-id "$batch-text" --arm V41T
util_card 5 attention/latent_text_probe.py --run-id "$batch-text" --arm C
util_cpu attention/latent_text_probe.py --run-id "$batch-text" --report
```

### 检验信息通路与耗时

先保留 V4-1A、V3-D 的原生分数、MATH 全开与全闭对照以及 V4-2B 正式权重。下列冻结脚本按正式批次校验已有来源的摘要。保留原文的时段对照还会读取原始 latent_route01。V4-3/4 这里只涉及回放，未训练瓶颈模型。实际输出目录依次为 latent_route01、latent_rctrl01、latent_readpath01、latent_lswap01 和 latent_util_time01，报告在各自的 reports/dev42/。同卡计时需要前述六组完成评测。

```bash
for pair in '5 V3D' '7 V41A'; do
  read -r gpu arm <<< "$pair"
  util_card "$gpu" attention/latent_bottleneck_replay.py --arm "$arm" --run-id "$batch-cut"
  util_card "$gpu" attention/latent_route_control.py --arm "$arm" --run-id "$batch-keep"
done
util_cpu attention/latent_bottleneck_replay.py --run-id "$batch-cut" --report
util_cpu attention/latent_route_control.py --run-id "$batch-keep" --report
util_card 5 attention/latent_last_route.py --run-id "$batch-last"
util_cpu attention/latent_last_route.py --run-id "$batch-last" --report
util_card 4 attention/latent_last_swap.py --run-id "$batch-lswap"
util_cpu attention/latent_last_swap.py --run-id "$batch-lswap" --report
util_card 7 attention/latent_util_timing.py --source-run latent_util_train01 --run-id "$batch-time" \
  --arms V41A V41T V42A V42T V42B V42U
```

### 仅 V4-2B 的同种子复验

筛选批次只训练种子 42。对 T1-C 主指标净增 1 题，在原生路径中交换前七行的定向效应也通过复核。其余五组没有补种。复验入口以原始筛选批次为依据，只支持 43 和 44，入口本身不会排队。复验历史编号为 latent_repeat_smoke01 和 latent_repeat01。以下使用新编号重现。并行时分别在同一设置的两个会话中执行循环体、使用相同的批次名，每张卡单独负责一个种子。

```bash
for pair in '4 43' '6 44'; do
  read -r gpu seed <<< "$pair"
  rep=(attention/latent_util_repeat.py --arm V42B --seed "$seed" --micro-scale 1 --deterministic --checkpoint)
  util_card "$gpu" "${rep[@]}" --run-id "$batch-rsmoke" --smoke
  util_card "$gpu" "${rep[@]}" --run-id "$batch-repeat"
  util_card "$gpu" "${rep[@]}" --run-id "$batch-repeat" --eval
done
util_cpu attention/latent_repeat_report.py --run-id "$batch-repeat"
```

事后冻结分析从正式 latent_repeat01 读取两个复验检查点，并沿用 latent_lswap01 已锁定的第一组。三者都按 s42 的供体表统计。只有零基 after18 为复验主比较。以下命令不涉及任何训练。

```bash
util_card 5 attention/latent_repeat_swap.py --run-id "$batch-rswap" --seed 43
util_card 7 attention/latent_repeat_swap.py --run-id "$batch-rswap" --seed 44
util_cpu attention/latent_repeat_swap.py --run-id "$batch-rswap" --report
# 仅对原批次 latent_lswap01 和 latent_rswap01 的存档进行以下核查
util_cpu attention/latent_swap_specificity.py --run-id "$batch-specific" --seeds 42
util_cpu attention/latent_swap_specificity.py --run-id "$batch-specific" --seeds 42 43 44
```

### 核对本机 V4 存档

从仓库根目录执行下列只读命令。压缩包保留代码、文档、配置、报告、逐题分数和运行日志。基座、微调检查点、隐藏状态缓存、原始题库、封存数据不在包内。重新运行涉及这些输入的脚本需在本机原始环境，或另行恢复原始数据与对应哈希的权重。V4-0 和 0B 初始方案按运行前的 SHA 保存，授权卡号变更及决策补记见运行记录。

```bash
src=.local/attention/latent_util_train01/repro
sha256sum --check "$src/archive.sha256"
sha256sum --check --quiet "$src/handoff.sha256"
```

<a id="v3-reproduce"></a>
## V3 隐式推理位置

[设计与验证假设](latent_token_plan.md) · [实验报告](latent_token_results.md) · [现场进度](../attention_progress.md#v3-progress)

历史产物只读。下方采用新的时间编号复现，原批次使用 latent_preflight01、latent_smoke01、latent_token01、latent_intervene01、latent_observe01。训练、重载及干预要使用同一份源文件。复现依赖 ulock02、decision01/B0、t101/T1C 和对应 checkpoint、eval_index.csv、原始模型和中文数据。V3 不调用外挂 latent.py 或独立留出。上机前核实显存与其他用户任务，仅在空闲的授权卡启动，每卡一个任务。

```bash
# 仓库根目录，使用同一 Bash 会话
set -euo pipefail
set -C
export PATH="$PWD/.venv/bin:$PATH"
cd QwenLogic/LoopLab
export PYTHONPATH="../RecurStudy:..:../DepthStudy"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
out=../../.local/attention
v3="latent-$(date -u +%Y%m%dT%H%M%SZ)"
latent_cpu() { CUDA_VISIBLE_DEVICES="" python -B "$@"; }
latent_card() {
  case "$1" in 3|4) ;; *) return 2 ;; esac
  python -Bu ../RecurStudy/run_on_card.py "$@"
}
latent_train() {
  local gpu="$1" arm="$2" seed="$3" run="$4"
  shift 4
  latent_card "$gpu" attention/latent_token_train.py --arm "$arm" --seed "$seed" --run-id "$run" --deterministic --micro-scale 1 "$@"
}
latent_fit_eval() {
  latent_train "$1" "$2" "$3" "$v3"
  latent_train "$1" "$2" "$3" "$v3" --eval
}
ATTENTION_TEST_REAL=1 latent_cpu -m unittest -v test_attention attention/test_*.py
latent_card 3 attention/latent_preflight.py --run-id "$v3-check"
latent_train 3 V3B 42 "$v3-smoke" --smoke
latent_train 4 V3D 42 "$v3-smoke" --smoke
# 验收和两个冒烟均通过后，以下训练可在不同卡上并行
latent_fit_eval 3 V3B 42
latent_fit_eval 4 V3D 42
latent_cpu attention/latent_token_report.py --run-id "$v3" --tag base42 --arms V3B V3D --seeds 42
```

报告以历史权重和逐题分数直接对齐 A、C。主实验文件在对应编号的 <arm>/s42/ 下，包括原始候选、配置、逐步训练记录、最优权重、初值替换探针和开发集分数。报告在 reports/<tag>/，拒绝重写。冒烟必须独立编号。遇到评估中断，先检查 train.json 和各摘要，已经完成的训练只追加 --eval。

### V3-H 原权重干预与表征

```bash
for suite in observe intervene; do
  latent_card 4 attention/latent_token_diagnostics.py --source-run "$v3" --run-id "$v3-$suite" --suite "$suite" --seed 42
  latent_cpu attention/latent_token_diagnostics.py --source-run "$v3" --run-id "$v3-$suite" --suite "$suite" --seed 42 --report
done
```

两个任务分别输出 V3D/s42/scores.npz 与 reports/dev42/。重建注意力时保留原生 SDPA 前向。屏蔽连边的显式数学后端另设同后端因果对照。日志保存在原始各 run 的 logs/，整卡采样 .mem 和框架内峰值不能混用。

### 同卡时间与同长度控制

```bash
latent_card 4 attention/latent_token_timing.py --source-run "$v3" --run-id "$v3-time"
latent_control() {
  latent_train "$1" "$2" 42 "$v3-smoke" --smoke
  latent_fit_eval "$1" "$2" 42
}
latent_control 3 V3D2
latent_control 4 V3D1
latent_control 3 V3D4
latent_cpu attention/latent_token_report.py --run-id "$v3" --tag controls42 --arms V3B V3D V3D1 V3D2 V3D4 --seeds 42
```

D3 即 D。追加单遍和同初始控制时分别使用 --tag single42 --arms V3B 与 --tag frozen42 --arms V3B V3D V3D2。额外位置已计入训练层 token 与因果注意力成本。重复计时单独读取 reports/dev42/report.md。

### V3-E4 和一次 5× 学习率干预

E4 仍使用 1×。5× 探针校验原组的优化步、微批、初始化、损失和梯度，只修改向量参数组。下列为实际运行记录。独立学习率入口校验固定的 1× 批次 latent_token01、latent_smoke01，输出也使用专属编号。在当前已完成的仓库中直接查看已有结果，勿重复执行同名命令。重做该探针需要在隔离副本保留相同相对路径及原始 1× 输入和源码。

```bash
# 新编号可以复现 E4
latent_control 3 V3E4
latent_cpu attention/latent_token_report.py --run-id "$v3" --tag size42 --arms V3B V3D V3D1 V3D2 V3D4 V3E4 --seeds 42
# 5× 探针的原批次
probe=(attention/latent_lr_probe.py --arm V3D --seed 42 --micro-scale 1 --deterministic)
latent_card 4 "${probe[@]}" --run-id latent_lr5smoke01 --smoke
latent_card 4 "${probe[@]}" --run-id latent_lr5_01
latent_card 4 "${probe[@]}" --run-id latent_lr5_01 --eval
latent_cpu attention/latent_lr_report.py
```

### V3 本地校验和交接

下列命令只读，不需要 GPU。从上述 LoopLab 目录执行。recheck.py 在有原始权重的本机检查七组配置、初值、三轮训练摘要、正式权重和开发集逐题预测。后面的清单命令在仓库根目录执行，交接清单针对归档时刻，之后修改文档也会出现差异。

```bash
latent_cpu ../../.local/attention/latent_audit01/recheck.py
(
  cd ../..
  sha256sum --check --quiet .local/attention/latent_audit01/protocol.sha256
  sha256sum --check .local/attention/latent_token01/repro/archive.sha256
  sha256sum --check --quiet .local/attention/latent_token01/repro/handoff.sha256
)
```

归档位于 .local/attention/latent_token01/repro/v3-stage-handoff.tar.gz。以 base-commit.txt 对应代码为基础，在独立副本中恢复交接文件。包含未提交的实现、文档、各版本报告、逐题预测、日志、环境记录和校验清单。训练权重、原始数据、基座和独立封存题留在本机，需分别准备，切勿解包覆盖当前工作区。

<a id="u-reproduction"></a>
## 前段四层短循环验证

[固定配置](short_loop_validation_plan.md) · [留出集协议](short_loop_holdout.md) · [报告](short_loop_validation_results.md) · [记录](../attention_progress.md#u-progress)

**先核验，避免覆盖。** 下列编号是 2026-12-16 实际批次，命令按阶段整理。已完成的目录只读。训练复现应在隔离的空输出目录中保留相同相对路径和依赖，或用新编号另立协议并更新相应校验。分析脚本会核对批次、历史文件和源代码的摘要。只改命令行的 run_id 无法复制带时间戳的封存清单。原始输入、训练权重与本地交接包分开保存。

```bash
# 仓库根目录
set -euo pipefail
set -C
git status --short
git branch --show-current
git rev-parse HEAD
export PATH="$PWD/.venv/bin:$PATH"
cd QwenLogic/LoopLab
export PYTHONPATH="../RecurStudy:..:../DepthStudy"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
out=../../.local/attention
validation_cpu() { CUDA_VISIBLE_DEVICES="" python -B "$@"; }
validation_card() {
  case "$1" in 3|4) ;; *) return 2 ;; esac
  python -Bu ../RecurStudy/run_on_card.py "$@"
}
(cd "$out/ulock02" && sha256sum --check --quiet manifest.sha256 && sha256sum lock.json manifest.sha256)
ATTENTION_TEST_REAL=1 validation_cpu -m unittest -v test_attention attention/test_*.py
```

### U0-A 与 U2 的原始命令

使用 decision01/B0、t101/T1C 种子 42–44 的原始训练、评测和权重。锁定版本见 ulock02/source、lock.json、manifest.sha256，freeze.py 仅供审计。新增种子按下表交叉分配。物理卡逐卡查占用，单卡串行。没有排队的卡可以与另一张卡并行。每次调用将标准输出和错误写入对应 run 的 logs/，.mem 为约三秒间隔的整卡采样，训练程序内另有峰值统计。所有测试和诊断均不更新已训练的模型。

```bash
validation_pair() {
  local card="$1" arm="$2" seed="$3" trainer="$4" reader="$5"
  local args=(--arm "$arm" --seed "$seed" --deterministic --micro-scale 1 --run-id u001)
  validation_card "$card" "attention/$trainer.py" "${args[@]}"
  validation_card "$card" "attention/$reader.py" "${args[@]}" --eval
}
validation_pair 3 B0 45 decision_train decision_train
validation_pair 4 T1C 45 short_joint short_joint
validation_pair 3 T1C 46 gradient_capture short_joint
validation_pair 4 B0 46 decision_train decision_train
validation_cpu attention/validation_report.py --run-id u001 --output-dir "$out/u001/reports/dev42-46"
validation_card 3 attention/loop_observe.py --seed 42 --run-id u2observe01
validation_card 3 attention/gradient_probe.py --run-id ugrad01 --source-run u001 --seed 46
```

验证报告、三模型分组及逐题表在 u001/reports/dev42-46/。表示比较还需要 decision01/E0、s601/S6H 的同种子权重，结果在 u2observe01/observe/s42/。梯度诊断依赖 T1C 种子 46 的 0、400、801 步，见 ugrad01/T1C/s46/。

### U0-B 来源复原与一次性评测记录

源文件由 [Science Data Bank 的 MTR-QA V1](https://doi.org/10.57760/sciencedb.23774) 提供。下载文件 ID 为 8a194d96d8a00f477c97b797b96cefe6。保留署名及 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 条款。原件、过滤后题文、标签均仅在本机存放。以下仅记录首次流程。立项后复核只需检查摘要和已有报告，严禁用于重新选型或再次揭盲。

```bash
(cd "$out/usource01" && sha256sum --check holdout.sha256)
sha256sum "$out/unseen01/manifest.json"
# 下列为历史记录，仅在没有已有记录的来源复原目录中执行
p="$out/usource01/rebuild"
test ! -e "$p"
mkdir -p "$p/RecurStudy/external" "$p/data" "$p/results" "$p/LoopLab"
cp ../{corpus,exam,national}.py "$p/"
cp ../RecurStudy/{mtr,ceval}.py "$p/RecurStudy/"
cp split_extra.py "$p/LoopLab/"
for f in ../data/*zh.txt; do ln -s "$(realpath "$f")" "$p/data/"; done
(
  cd "$p"
  export PYTHONPATH=.
  validation_cpu exam.py
  validation_cpu national.py
  validation_cpu RecurStudy/ceval.py
  validation_cpu RecurStudy/mtr.py ../raw/MTR-QA.json
  validation_cpu LoopLab/split_extra.py ../raw/MTR-QA.json
)
for f in national_manifest.json RecurStudy/external/ceval_manifest.json RecurStudy/external/mtr_manifest.json LoopLab/data/source.json; do
  cmp "$p/$f" "../$f"
done
validation_cpu attention/unseen_logic.py --prepare --run-id unseen01
for s in 42 43 44 45 46; do
  validation_card 3 attention/unseen_logic.py --infer --run-id unseen01 --seed "$s"
done
validation_cpu attention/unseen_logic.py --report --run-id unseen01
```

原始清单的去重规则和摘要见留出集协议及进度。筛选排除明细在 unseen01/excluded.json，十组权重统一评分后封存于 unseen01/reports/unseen/。其余 U 阶段实验均只用 train、dev。

### U1 同步数与近似同计算量

沿用开头 shell 环境。相同 seed 42，各两步冒烟与正式结果完全分开。单卡依次训练、重载评估。U1A 和 U1E 读取已有的 B0、T1C。U1B、U1Cx、U1Dx 按各自总步数重算预热余弦日程，并按总步数的 1/3、2/3 与终点选轮。日志在 u1smoke01/logs 与 u101/logs。

```bash
validation_control() {
  local card="$1" arm="$2"
  local args=(attention/compute_train.py --arm "$arm" --seed 42 --micro-scale 1 --deterministic)
  validation_card "$card" "${args[@]}" --smoke --run-id u1smoke01
  validation_card "$card" "${args[@]}" --run-id u101
  validation_card "$card" "${args[@]}" --eval --run-id u101
}
validation_control 4 U1B
validation_control 3 U1C
validation_control 3 U1D
mkdir -p "$out/u101/reports/dev42"
validation_cpu attention/compute_report.py --run-id u101 --seed 42 --arms U1B U1C U1D > "$out/u101/reports/dev42/report.md"
```

### U2-B、U3、U4 冻结回放

每套回放先对照 t101 归档的 K1、K2、K3 分数，再汇总。所有 K 都从原始输入独立执行，不继承其他预算的状态。每套结果在相应 run 的 T1C/s<种子>/ 与 reports/dev42/ 或 reports/dev42-44/。

```bash
for s in 42 43 44; do
  validation_card 4 attention/loop_replay.py --run-id u3replay01 --suite budgets --seed "$s"
done
validation_card 4 attention/loop_replay.py --run-id u2replay01 --suite interventions --seed 42
validation_card 4 attention/loop_replay.py --run-id u4replay01 --suite split --seed 42
validation_cpu attention/loop_replay.py --report --run-id u3replay01 --suite budgets --seeds 42 43 44
validation_cpu attention/loop_replay.py --report --run-id u2replay01 --suite interventions --seeds 42
validation_cpu attention/loop_replay.py --report --run-id u4replay01 --suite split --seeds 42
```

### U1 的算量扩展、U3 的 K1/K2 试验

沿用上面的 validation_control。U1Cx 和 U1Dx 补足训练算量，U3S 只在满足 K2 成本和精度门槛后执行。各组都只筛种子 42。U4 的两个分支均未满足门槛，未运行分支训练。

```bash
validation_control 3 U1Cx
validation_control 4 U1Dx
validation_control 3 U3S
mkdir -p "$out/u101/reports/all42"
validation_cpu attention/compute_report.py --run-id u101 --seed 42 --arms U1B U1C U1D U1Cx U1Dx U3S > "$out/u101/reports/all42/report.md"
```

### U5 预算选择诊断

U0-B 揭盲之后才开展。采用五折开发集内部交叉拟合，未将外部留出输入路由。先在 CPU 固定折号、特征和选题配额，再在同卡完整重算 K1 和选中题的 K3。

```bash
validation_cpu attention/budget_routing.py --prepare --run-id uroute01
validation_card 4 attention/budget_routing.py --time --seed 42 --run-id uroute01
validation_cpu attention/budget_routing.py --report --run-id uroute01
validation_card 4 attention/gap_timing.py --source-run uroute01 --seed 42 --run-id ugaptime01
validation_cpu - <<'PY'
from attention import budget_routing as b
_, _, y, groups, z = b.dev(b.reference())
_, inputs, data = b.prepared(b.ROOT / 'uroute01')
_, scores = b.analyze(z, y, groups, inputs, data)
s = {k:b.rank.stack([scores[j][k] for j in b.SEEDS]) for k in scores[42]}
for k in ('K1','K2','K3'):
    print('gap minus', k, b.audit.base.paired(s[k],s['gap'],groups))
PY
```

逐题选择、分组和计时明细在 uroute01/reports/dev42-46/ 与 ugaptime01/timing/s42/。低分差对照计时和补充区间属于事后诊断。重放配额只用于批量分析。

### U1B 等算量单遍复验

在种子 42 结果后登记，仅为开发集探索性归因。保留原种子 42，新增 43、44 两个等算量单遍训练，训练和评测沿用同一配置。三种子报告核对各步算量、选轮、历史文件和终点敏感性。

```bash
validation_single_pass() {
  local card="$1" seed="$2"
  local args=(attention/compute_train.py --arm U1B --seed "$seed" --deterministic --micro-scale 1 --run-id u101)
  validation_card "$card" "${args[@]}"
  validation_card "$card" "${args[@]}" --eval
}
validation_single_pass 4 43
validation_single_pass 3 44
validation_cpu attention/compute_replication.py --run-id u101
```

完整结果路径 u101/reports/matched42-44/。种子 42 还有一份仅扩展算量控制的中间报告 u101/reports/matched42/report.md，来自 compute_report.py 的 --arms U1B U1C U1D U1Cx U1Dx。保留全部中间检查结果，不合并历史 runs。

<a id="t-reproduction"></a>
## 单遍能力保持与循环增量

[预设方案](baseline_preservation_plan.md) · [逐题报告](baseline_preservation_results.md) · [现场记录与实际编号](../attention_progress.md#preservation-progress)

2026-12-16 04:09 UTC 起，用户指定后续只用物理卡 3、4。原始 t101 有卡 2、3、4 记录，历史计时按实测卡号阅读。以下命令用于在当前分配内复现。

从仓库根目录打开 Bash。T0 需要同时保留 decision01、transfer01 和 s601 下的权重、配置、训练记录及 dev.npz。T3 还会校验 frozen01 的同窗口 Euler，T2C 使用 s5cache01 对应 B0 的原序教师分数。新服务器先按 R、S 章节准备这些只读输入。以下各块按顺序在同一 shell 内执行，出现失败先保留现场，不要将已完成训练再次送进相同目录。

```bash
set -eo pipefail
set -C
export PATH="$PWD/.venv/bin:$PATH"
cd QwenLogic/LoopLab
export PYTHONPATH="../RecurStudy:..:../DepthStudy"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
out=../../.local/attention
batch="preserve-$(date -u +%Y%m%dT%H%M%SZ)"
preserve_cpu() { CUDA_VISIBLE_DEVICES="" python -B "$@"; }
preserve_card() { python -Bu ../RecurStudy/run_on_card.py "$@"; }
mkdir -p "$out/$batch/logs"
ATTENTION_TEST_REAL=1 preserve_cpu -m unittest -v test_attention attention/test_*.py
preserve_cpu attention/baseline_audit.py --run-id "$batch-t0"
preserve_cpu attention/baseline_features.py --source-run "$batch-t0" --run-id "$batch-features"
```

T0 的 report.md、summary.json 和逐题表位于各自 reports/dev42-44/。T0-C 另有按题号的事件、交并、分层和题型代理。GPU 开始前核实整卡可用显存和其他任务。以下示例串行使用物理卡 4，实际各组启动时间见日志。所有同批对照统一微批系数 1。冒烟独立编号，重载后只核对结果，不入统计。评测统一使用物理卡 4。

```bash
nvidia-smi -i 3,4
for seed in 42 43 44; do
  preserve_card 4 attention/first_pass_replay.py --run-id "$batch-t3" --source-run decision01 --seed "$seed" > "$out/$batch/logs/t3-$seed.log" 2>&1
done
preserve_cpu attention/first_pass_report.py --run-id "$batch-t3" --source-run decision01 > "$out/$batch/logs/t3.md"

preserve_matched() {
  local script="$1" run="$2" arm="$3" seed="${4:-42}"
  local args=("attention/$script.py" --arm "$arm" --seed "$seed" --deterministic --micro-scale 1)
  local prefix="$out/$batch/logs/$arm-$seed"
  preserve_card 4 "${args[@]}" --smoke --run-id "$run-smoke" > "$prefix-smoke.log" 2>&1
  preserve_card 4 "${args[@]}" --run-id "$run" > "$prefix-train.log" 2>&1
  preserve_card 4 "${args[@]}" --run-id "$run" --eval > "$prefix-dev.log" 2>&1
}
preserve_card 4 attention/short_joint_witness.py --source-run transfer01 --seeds 42 --run-id "$batch-t1"
preserve_cpu attention/short_joint_report.py --run-id "$batch-t1" --source-run transfer01 --seeds 42 --reuse-only
for arm in T1D T1C; do preserve_matched short_joint "$batch-t1" "$arm"; done
preserve_cpu attention/short_joint_report.py --run-id "$batch-t1" --source-run transfer01 --seeds 42 --output-dir "$out/$batch-t1/reports/dev42"
```

A、B 复用 S4J、S4A。T1 必须按 K1/K3 联合监督。短窗口训练复用旧训练器，逐轮临时打印的 76 层估计由训练结束时校正，成本取 train.json 中的 64 层记录。S6 的 K2 权重不能用于补齐此表。

```bash
for arm in T2A T2B T2C T3F; do preserve_matched preserve_train "$batch-t2" "$arm"; done
preserve_cpu attention/preserve_report.py --run-id "$batch-t2" --source-run decision01 --cache-run s5cache01 --replay-run "$batch-t3" --arms T2A T2B T2C T3F --seeds 42 > "$out/$batch/logs/t2.md"
```

继续训练从同种子的 B0 最佳权重初始化，优化器与调度器重置。固定终点单轮，T2A 只走单遍，T2B/C、T3F 分别运行 K1、K2 两个独立前向。T2C 校验原序缓存与训练集标签行序。T3F 的第一步完整。若实验决策包括 T2D，也用相同的 preserve_matched 并将 T2D 加入报告列表。切换种子须同步核验对应的 B0、冻结回放、教师缓存及两组长窗口见证。所有复现批次与历史开发集结果分开记录。

本轮 C、D 追加种子 43、44，重做时在上面的首筛之后执行。保存新增种子和总体两份报告。核实所有实际训练步骤和选择的权重后再解释差异。

```bash
preserve_card 4 attention/short_joint_witness.py --source-run transfer01 --seeds 43 44 --run-id "$batch-t1"
preserve_cpu attention/short_joint_report.py --run-id "$batch-t1" --source-run transfer01 --seeds 43 44 --reuse-only
for seed in 43 44; do
  for arm in T1D T1C; do
    args=(attention/short_joint.py --arm "$arm" --seed "$seed" --deterministic --micro-scale 1 --run-id "$batch-t1")
    preserve_card 4 "${args[@]}" > "$out/$batch/logs/$arm-$seed-train.log" 2>&1
    preserve_card 4 "${args[@]}" --eval > "$out/$batch/logs/$arm-$seed-dev.log" 2>&1
  done
done
preserve_cpu attention/short_joint_report.py --run-id "$batch-t1" --source-run transfer01 --seeds 43 44 --output-dir "$out/$batch-t1/reports/dev43-44"
preserve_cpu attention/short_joint_report.py --run-id "$batch-t1" --source-run transfer01 --seeds 42 43 44 --output-dir "$out/$batch-t1/reports/dev42-44"
```

T2 的 K1 下降触发下列冻结主干对照。T4C/P 的 K2 都执行第二次四层调用，P 只向残差投影输入首轮差值。完整重载后逐张量核查冻结权重，并要求 K1 与独立 B0 分数逐值一致。

```bash
for arm in T4C T4P; do preserve_matched residual_preserve "$batch-t4" "$arm"; done
preserve_cpu attention/residual_report.py --run-id "$batch-t4" --source-run decision01 --seeds 42 > "$out/$batch/logs/t4.md"
```

**统一计时。** 下列命令针对已有正式 run_id 清单 decision01、transfer01、t101、t201、t401 的种子 42。独立于上文重新训练的批次。选空闲物理卡 3 或 4，一张卡测完，输出目录不能预建。遍历 11 个检查点的 24 个模型与预算组合，分别按预算正序和逆序测量，逐一与原始分数核对，如有不一致停止汇总。校验通过才创建结果目录。外部日志单独放到本次复现的 logs 下。

```bash
preserve_card 3 attention/preservation_timing.py --seed 42 --run-id "$batch-time" > "$out/$batch/logs/replay-time.log" 2>&1
```

## 轮次分工与条件式纠错

以下命令在新目录复现，执行前先看[进度末尾](../attention_progress.md#linux-progress)和卡上已有任务。冒烟只用来检查短程训练和重载。每卡同时一个实验，按下列串行命令执行也可复现。正式计时统一卡 2。命令使用已核实的同期 `decision01` 权重和评测，跨服务器须将对应的配置、权重、训练记录和逐题分数一同迁移或按同一协议重训。勿重用已有输出目录。

```bash
set -eo pipefail
export PATH="$PWD/.venv/bin:$PATH"
cd QwenLogic/LoopLab
export PYTHONPATH="../RecurStudy:..:../DepthStudy"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
out=../../.local/attention
batch="spec-$(date -u +%Y%m%dT%H%M%SZ)"
experiment_card() { python -Bu ../RecurStudy/run_on_card.py "$@"; }
run_matched() {
  local gpu=$1 script=$2 arm=$3 run=$4 seed=${5:-42}
  local args=("attention/$script.py" --arm "$arm" --seed "$seed" --deterministic --micro-scale 1)
  mkdir -p "$out/$run/logs"
  ( set -C
    experiment_card "$gpu" "${args[@]}" --smoke --run-id "$run-smoke" > "$out/$run/logs/$arm-$seed-smoke.log" 2>&1
    experiment_card "$gpu" "${args[@]}" --run-id "$run" > "$out/$run/logs/$arm-$seed-train.log" 2>&1
    experiment_card 2 "${args[@]}" --eval --run-id "$run" > "$out/$run/logs/$arm-$seed-dev.log" 2>&1
  )
}
for arm in S1A S1S; do
  run_matched 1 specialize_train "$arm" "$batch-s1"
  experiment_card 1 attention/specialize_probe.py --run-id "$batch-s2" --source-run "$batch-s1" --arm "$arm" --seed 42
done
python -B attention/specialize_report.py --run-id "$batch-s1" --source-run decision01 --seeds 42 --output-dir "$out/$batch-s1/reports/dev42"
python -B attention/specialize_effect.py --run-id "$batch-s1" --tag dev42
for arm in S3J S3C S4J S4U S4A S4B S4C; do
  run_matched 3 transfer_train "$arm" "$batch-transfer"
done
python -B attention/transfer_report.py --run-id "$batch-transfer" --arms S3J S3C --seeds 42 --output-dir "$out/$batch-transfer/reports/s3dev42"
experiment_card 2 attention/transfer_probe.py --run-id "$batch-probe" --source-run "$batch-transfer" --seed 42
python -B attention/transfer_report.py --run-id "$batch-transfer" --arms S4J S4U S4A S4B S4C --seeds 42 --output-dir "$out/$batch-transfer/reports/s4dev42"
python -B attention/keep_analysis.py --run-id "$batch-transfer" --seeds 42
```

若复验 S1，种子 42 沿用首筛权重，继续在同一运行编号下加 **43、44** 的专属与共享两组。先确认相应种子目录尚不存在。三种子同批报告另存，避免改写首筛。

```bash
for seed in 43 44; do
  for arm in S1A S1S; do
    run_matched 1 specialize_train "$arm" "$batch-s1" "$seed"
  done
done
python -B attention/specialize_report.py --run-id "$batch-s1" --source-run decision01 --seeds 42 43 44 --output-dir "$out/$batch-s1/reports/dev42-44"
python -B attention/specialize_effect.py --run-id "$batch-s1" --tag dev42-44
```

### 树形蒸馏和动量循环

沿用上面的环境和函数。S5 教师来自 `decision01/B0`，学生普通监督对照来自 `decision01/R2C`。四序比较另需 `permdecision01`。S6 启动会逐值核验 `frozen01/B0/s42`，再从原始基座训练。

```bash
experiment_card 2 attention/tree_distill.py --cache --source-run decision01 --run-id "$batch-cache" --seed 42
student=(attention/tree_distill.py --cache-run "$batch-cache" --arm S5 --seed 42 --micro-scale 1 --deterministic)
experiment_card 2 "${student[@]}" --run-id "$batch-s5-smoke" --smoke
experiment_card 2 "${student[@]}" --run-id "$batch-s5"
experiment_card 2 "${student[@]}" --run-id "$batch-s5" --eval
experiment_card 2 "${student[@]}" --run-id "$batch-perm" --source-run "$batch-s5" --permute
python -B attention/tree_distill_report.py --run-id "$batch-s5" --perm-run "$batch-perm" --cache-run "$batch-cache" --seed 42
for arm in S6E S6H S6M; do
  run_matched 3 momentum_train "$arm" "$batch-s6"
done
python -B attention/momentum_report.py --run-id "$batch-s6" --source-run decision01 --frozen-run frozen01 --seeds 42 --output-dir "$out/$batch-s6/reports/dev42"
```

### S4、S6 的配对复验和统一汇总

下列命令沿用上方 `batch` 和 `run_matched`，按新的批次名重现。每组已经做过种子 42 冒烟，实际复验只需正式训练与重载。示例函数在新批次为 43、44 保留额外冒烟检查，各次短程输出均排除在报告外。

```bash
for seed in 43 44; do
  for arm in S4J S4U S4A; do
    run_matched 1 transfer_train "$arm" "$batch-transfer" "$seed"
  done
  for arm in S6E S6H S6M; do
    run_matched 2 momentum_train "$arm" "$batch-s6" "$seed"
  done
done
python -B attention/transfer_report.py --run-id "$batch-transfer" --arms S4J S4U S4A --seeds 42 43 44 --output-dir "$out/$batch-transfer/reports/s4dev42-44"
python -B attention/keep_analysis.py --run-id "$batch-transfer" --arms S4J S4U S4A --seeds 42 43 44
python -B attention/momentum_report.py --run-id "$batch-s6" --source-run decision01 --frozen-run frozen01 --seeds 42 43 44 --output-dir "$out/$batch-s6/reports/dev42-44"
```

原始运行编号为 `s1pilot01`、`transfer01`、`s601` 和同期 `decision01`、`frozen01`。原始编号下可用 `python -B attention/specialization_overview.py --seeds 42 43 44` 复核 11 条路线。该表按预定预算与 B0 及自身 K1 比较，不能代替各自的机制对照。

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

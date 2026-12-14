# 中文行测循环推理项目｜组员上手指南

**项目仓库**　[ahzyang/qwen-loop-logic](https://github.com/ahzyang/qwen-loop-logic)　·　**模型**　Qwen3-0.6B　·　**实验快照**　2026 年 12 月 14 日

**让千问重复计算中间十层，能多答对几道题？** 我们用同一批中文选择题做对照，模型直接读题干、问句和四个选项。

- 只想了解进展，先读第 1 节和第 3 节的两道例题。
- 想在自己电脑上核对数据，按第 2、3 节操作。基础复核只需 Python 3.10 或更高版本，无需显卡、模型权重或服务器账号。
- 想一起改代码或提交分析，选择 Git 克隆，按第 4、5 节操作。

## 1. 先看懂我们在比什么

打开[项目首页](https://github.com/ahzyang/qwen-loop-logic)查看九种架构的对照表。最新实验在 [LoopLab](https://github.com/ahzyang/qwen-loop-logic/tree/main/QwenLogic/LoopLab)，比较的核心是**独立训练的单遍模型**和**共享权重的循环模型**。

循环模型先运行第 1–9 层，再把第 10–19 层重复运行 K 遍，最后通过第 20–28 层给四个选项打分。为了避免每轮变化过大，三步方案每次只采纳计算所得改变量的三分之一。实现见 [inner.py 的 run_budget](https://github.com/ahzyang/qwen-loop-logic/blob/main/QwenLogic/LoopLab/inner.py#L12-L23)。

| CSV 列名 | 对应的实验 | 中文 LogiQA 测试准确率 |
| --- | --- | ---: |
| `one` | 独立训练的全参数单遍模型，主要对照 | 62.32% |
| `d1` | 循环模型，中间十层只算一遍 | 61.88% |
| `d3` | 同一循环模型，中间十层算三遍 | **62.65%** |
| `d4` | 同一循环模型，中间十层算四遍，预先指定的方案 | 62.23% |

**怎么解释这两个增幅？** 同一模型从一步改成三步，提升 0.77 个百分点。若要判断是否值得替换原来的单遍模型，应比较 `d3` 和 `one`，提升为 **0.33 个百分点**。三步是在查看结果后选出的候选，95% 配对区间为 −0.74 至 +1.46 个百分点，仍需用新题复验。

以上分数来自 1,594 道中文 LogiQA 测试题。另有 93 道国考逻辑题，三步准确率为 48.75%。汇报时请注明题集。[查看完整结果表](https://github.com/ahzyang/qwen-loop-logic/blob/main/QwenLogic/LoopLab/tables.md)

## 2. 在自己的电脑上跑一次复核

### 取得仓库，两种方式任选一种

**方式 A · 下载 ZIP**　[下载项目压缩包](https://github.com/ahzyang/qwen-loop-logic/archive/refs/heads/main.zip)，解压后进入能看到 `verify_results.py`、`requirements.txt` 和 `QwenLogic` 的文件夹。Windows 下在文件资源管理器地址栏输入 `powershell`，按回车即可在此处打开终端。

**方式 B · Git 克隆**　准备参与协作的同学建议选这一种。安装 [Git](https://git-scm.com/downloads) 后，在想存放项目的目录打开终端，首次执行以下两行。

```bash
git clone https://github.com/ahzyang/qwen-loop-logic.git
cd qwen-loop-logic
```

### 运行基础复核

在仓库根目录执行下面两行。如果 Windows 找不到 `python`，可以试 `py`。macOS 或 Linux 通常可用 `python3`。没有安装时请先[下载 Python](https://www.python.org/downloads/)。

```bash
python --version
python verify_results.py
```

成功时会列出六个数据划分。核对以下关键行，中间省略了其他划分。

```text
split        n     one      d1      d2      d3      d4    pc_1    pc_4
test      1594   62.32   61.88   62.00   62.65   62.23   61.94   62.07
test / d3 vs one: +0.3346 pp, net correct per seed: [-6, 2, 20]
Verified 17718 LoopLab prediction rows.
```

`pp` 表示百分点。17,718 是六个划分、三个训练种子的预测记录总行数。同一道题在不同种子下会出现多次。

### 可选 · 从选项分数复核四个阶段

以下命令适用于 Windows PowerShell。它们会在当前目录创建独立的 Python 环境，安装 NumPy，再从分数文件核对预测、停止规则和统计结果。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify_results.py --full
```

macOS 或 Linux 可用 `python3 -m venv .venv` 创建环境，然后把后两行的解释器路径换成 `.venv/bin/python`。最后看到 `All four stages verified on CPU.` 即通过。

## 3. 动手查两道题，复算一次净增益

用 Excel、WPS 或编辑器打开 [QwenLogic/LoopLab/predictions.csv](https://github.com/ahzyang/qwen-loop-logic/blob/main/QwenLogic/LoopLab/predictions.csv)。先筛选 `split = test` 和 `seed = 42`，再按 `id` 找下面两题。只查看即可，不用另存或覆盖 CSV。

| 题号 | 参考答案 gold | 独立单遍 one | d1 | d2 | d3 | d4 | 三步相对单遍 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| 13579 | D | A | A | A | D | D | 改对，计 +1 |
| 15122 | B | B | B | D | D | D | 改错，计 −1 |

两题合起来净增 0。**换了答案不等于提高了准确率。** 还要注意，`d1` 至 `d4` 是四种总步数设置各自的最终选择，每种设置的更新幅度不同，不能把四列串成一次推理过程。

在仓库根目录打开 PowerShell，复制下面整段，就能统计种子 42 在全部 1,594 道题上改对和改错的数量。

```powershell
$rows = Import-Csv -LiteralPath 'QwenLogic/LoopLab/predictions.csv' -Encoding UTF8 |
    Where-Object { $_.split -eq 'test' -and $_.seed -eq '42' }
$fixed = @($rows | Where-Object { $_.one -ne $_.gold -and $_.d3 -eq $_.gold }).Count
$spoiled = @($rows | Where-Object { $_.one -eq $_.gold -and $_.d3 -ne $_.gold }).Count
"改对 $fixed 题，改错 $spoiled 题，净增 $($fixed - $spoiled) 题"
```

应看到 **改对 133 题，改错 139 题，净增 -6 题**。把 `42` 分别改成 `43` 和 `44` 再试，净增应为 +2 和 +20。三个种子合计净增 16 题次，`16 ÷ (3 × 1594) × 100 ≈ 0.3346` 个百分点，正好对应第 2 节的输出。

## 4. 按任务找代码和数据

| 想做的事 | 建议先读 |
| --- | --- |
| 了解早期选题和 LoRA 放在哪些层 | [选项比较实验](https://github.com/ahzyang/qwen-loop-logic/blob/main/QwenLogic/README.md) · [DepthStudy 分层实验](https://github.com/ahzyang/qwen-loop-logic/blob/main/QwenLogic/DepthStudy/README.md) |
| 查看跨轮记忆和提前停止 | [RecurStudy 报告](https://github.com/ahzyang/qwen-loop-logic/blob/main/QwenLogic/RecurStudy/README.md) · [记忆模块](https://github.com/ahzyang/qwen-loop-logic/blob/main/QwenLogic/RecurStudy/core.py) · [停止策略](https://github.com/ahzyang/qwen-loop-logic/blob/main/QwenLogic/RecurStudy/halt.py) |
| 改循环层数、步数或反馈方式 | [架构说明](https://github.com/ahzyang/qwen-loop-logic/blob/main/QwenLogic/LoopLab/architecture.md) · [内部循环](https://github.com/ahzyang/qwen-loop-logic/blob/main/QwenLogic/LoopLab/inner.py) · [外挂修正](https://github.com/ahzyang/qwen-loop-logic/blob/main/QwenLogic/LoopLab/latent.py) |
| 分析错题和复核提升幅度 | [逐题预测](https://github.com/ahzyang/qwen-loop-logic/blob/main/QwenLogic/LoopLab/predictions.csv) · [主统计](https://github.com/ahzyang/qwen-loop-logic/blob/main/QwenLogic/LoopLab/summary.json) · [三步追加分析](https://github.com/ahzyang/qwen-loop-logic/blob/main/QwenLogic/LoopLab/posthoc.json) |
| 恢复原题、重新训练 | [数据来源与准备顺序](https://github.com/ahzyang/qwen-loop-logic/blob/main/REPRODUCE.md) · [LoopLab 训练流程](https://github.com/ahzyang/qwen-loop-logic/blob/main/QwenLogic/LoopLab/reproduce.md) |

公开仓库提供题号、参考选项、预测、选项分数、代码和报告。**原题、模型权重和训练缓存需另行准备。** 重训会写入同名结果文件，请使用独立副本。组内共享服务器仅使用物理 GPU 2 和 6，按训练文档用 `run_on_card.py` 指定卡号。日常复核无需连接服务器。

## 5. 受邀后怎样提交自己的分析

公开仓库可以直接查看和下载。向原仓库推送分支需要先接受协作邀请，并使用获邀账号登录 GitHub。以下用“复核种子 42 的改题情况”举例，适用于 Git 克隆的仓库。

**第一步，更新主分支并创建自己的分支。** 先运行 `git status`。如果工作区有未提交的改动，请先提交或妥善保存。分支名按自己的任务取名，避免与其他组员重名。

```bash
git switch main
git pull --ff-only origin main
git switch -c analysis/seed42-check
```

**第二步，写下结果并检查提交内容。** 用编辑器在仓库根目录新建 `notes` 文件夹，在其中创建 `seed42-check.md`。写清楚数据划分、种子、比较的两列、改对与改错数量以及结论。保存后执行以下命令。

```bash
python verify_results.py
git add -- notes/seed42-check.md
git diff --cached
```

**第三步，推送并发起合并请求。** 确认差异中只有本次要分享的内容。如果终端进入分页阅读界面，按 `q` 退出。

```bash
git commit -m "复核种子 42 下三步循环的改对与改错题数"
git push -u origin analysis/seed42-check
```

打开 [Pull requests](https://github.com/ahzyang/qwen-loop-logic/pulls) → **New pull request**，基准分支选 `main`，比较分支选刚推送的分支。写清“改了什么、怎样验证、结果如何”，再点 **Create pull request**，请另一位组员复核。

> 仓库公开可见。提交时只添加需要分享的文件，保留原始实验记录，避免上传原题、权重、访问令牌、SSH 配置和私人聊天内容。

## 常见问题

| 遇到的情况 | 处理方法 |
| --- | --- |
| 提示找不到 `verify_results.py` | 检查当前目录能否看到该文件。ZIP 解压后可能还要再进入一层文件夹。 |
| 提示找不到 NumPy | 基础复核不需要 NumPy。完整复核时，安装依赖和运行脚本要使用同一个 Python 解释器。 |
| `--full` 报 SHA-256 不一致 | 先看文件是否被改动或重新保存。保留当前工作，在新目录重新克隆原版复核，避免直接覆盖自己的改动。 |
| 推送时报 403 或无写入权限 | 核对邀请是否已接受、Git 使用的账号是否正确，以及 `git remote -v` 中的仓库地址。 |

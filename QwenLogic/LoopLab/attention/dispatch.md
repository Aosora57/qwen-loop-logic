# 双卡训练和开发集调度

完成环境、模型、预检与冒烟核验后，确认物理 GPU 2、3 都已释放，旧队列不会继续派发任务。从仓库根目录预览后续路线。示例只列出待选组，实际传入本轮已确定的组与种子。

```bash
dispatcher=QwenLogic/LoopLab/attention/dispatch.py
.venv/bin/python "$dispatcher" --run-id pilot01 --arms E4 E5 E6 E7 --seeds 42 --micro-scale 1.0 --dry-run
```

去掉 `--dry-run` 执行。追加种子如 `--seeds 43 44`，每个种子按 `--arms` 顺序创建一组任务。未指定种子和微批缩放时分别使用 42 和 1.0。预览只读已有结果，不查询 GPU。

- 两卡各运行一个进程。卡 2 空闲时优先处理所有已就绪的 dev，否则取下一项训练。卡 3 只取训练。命令统一经 `run_on_card.py` 按 UUID 绑定。调度器之间使用同一目录锁，手动启动的进程和其他队列不受该锁约束。
- 产物位于 `.local/attention/<run-id>/<arm>/s<seed>/`。启动前检查整批的配置、训练结束标记、更新数、轮次、微批缩放与检查点文件。训练完成且两份 dev 文件均缺失时只补 dev。已有 dev 会核对检查点哈希、索引、题号、标签和分数数组。残缺、冲突或重复任务都会报错，保留原文件。
- 每次执行在批次的 `logs/dispatch-*/` 下分任务写日志。任一任务失败后停止派发，等待另一张卡的在途进程结束，再返回非零状态。排查后仅对未开始或可复用的组重新调度。脚本不续训、不运行 test，也不覆盖旧报告。汇总前请先归档已有报告。
- 仅测试调度逻辑可运行 `.venv/bin/python -B -m unittest discover -v -s QwenLogic/LoopLab/attention -p test_dispatch.py`，全程使用 CPU 和临时文件。

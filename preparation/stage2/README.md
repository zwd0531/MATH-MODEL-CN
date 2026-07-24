# 阶段2：主模型拟合与冻结留档

运行：

```powershell
python preparation/stage2/code/run_stage2.py
```

该入口复用 `problems/problem2/analysis.py` 的正式分析内核，但把结果写回本目录的 `output/`，用于完整保存第二阶段论证过程。

正式问题2产物位于 `problems/problem2/`；后续问题3、问题4只读取正式问题目录，不读取这里的阶段留档。

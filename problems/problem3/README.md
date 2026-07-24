# 问题3：稳定性、安全域与动态风险

本目录用于：

- 常参数模型平衡点与稳定性；
- \((\alpha,\beta)\) 参数安全域；
- 分岔图和不同初值轨迹；
- \(\alpha(t),\beta(t)\) 时变风险扩展；
- 动态阈值与稳健净增长裕度。

输入以 `problems/problem2/output/results/problem2_results.json` 为准。

文件组织：

- `problem3_model.py`：问题3完整模型与分析代码；
- `run.py`：独立运行入口。
- `solution.md`：可直接用于论文整理的完整推导与结论；
- `output/figures/`：相线与轨迹、安全域、分岔和风险情景图；
- `output/tables/`：平衡点、安全边界、bootstrap裕度和情景结果；
- `output/results/problem3_results.json`：供问题4读取的冻结结果；
- `output/report.md`：每次运行自动更新的简要执行报告。

从项目根目录运行：

```powershell
python problems/problem3/run.py
```

风险情景中的时变压力和冲击比例只用于机制演示，不是由8个动态观测点拟合的新参数。

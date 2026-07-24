# 问题4：灵敏度与管理决策

本目录用于：

- \(\gamma,\alpha,\beta,K\) 的正负10%扰动；
- 局部归一化灵敏度；
- 不确定性传播；
- 参数敏感等级；
- 运维措施与预警规则。

输入以问题2冻结参数和问题3稳定性边界为准。

文件组织：

- `problem4_model.py`：问题4完整模型与分析代码；
- `run.py`：独立运行入口。
- `solution.md`：可直接用于论文整理的完整推导与结论；
- `output/figures/`：局部弹性、正负10%扰动、安全裕度和不确定性图；
- `output/tables/`：扰动结果、弹性、等级、bootstrap传播和管理措施；
- `output/results/problem4_results.json`：第四问冻结结果；
- `output/report.md`：每次运行自动更新的简要执行报告。

从项目根目录运行：

```powershell
python problems/problem4/run.py
```

敏感等级依赖评价指标。联合 wild bootstrap 区间仍是基于8个有效观测点的小样本近似，不能解释为精确置信或完整预测区间。

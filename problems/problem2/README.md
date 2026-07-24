# 问题2：促进与抑制作用修正模型

正式主模型：

\[
\frac{\mathrm dx}{\mathrm dt}
=x\left(1-\frac{x}{K}\right)
\left(\gamma+\alpha\frac{x}{K}-\beta\right).
\]

运行：

```powershell
python problems/problem2/run.py
```

主要文件：

- `analysis.py`：模型求解、双参数化拟合、诊断和不确定性分析；
- `run.py`：正式运行入口；
- `solution.md`：问题2论文级正式解答；
- `output/report.md`：问题2拟合报告；
- `output/figures/`：拟合、联合置信域和轮廓似然图；
- `output/tables/`：参数、预测、AICc、多初值、删点诊断和滚动时间验证；
- `output/results/problem2_results.json`：供问题3、问题4读取的冻结结果。

问题3、问题4应优先读取 \(\mu,\rho,x_c\) 及联合不确定性，不单独依赖高度相关的 \(\alpha,\beta\) 点估计。

当前只有8个有效动态观测点，AICc、轮廓区间和wild bootstrap均按小样本近似证据使用。

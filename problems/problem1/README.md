# 问题1：Logistic基准模型

正式模型：

\[
\frac{\mathrm dx}{\mathrm dt}
=\gamma x\left(1-\frac{x}{K}\right),
\qquad x(0)=x_0.
\]

运行：

```powershell
python problems/problem1/run.py
```

主要文件：

- `problem1_model.py`：模型、解析解、数值验证、指标与绘图；
- `run.py`：独立运行入口；
- `solution.md`：论文级正式解答；
- `output/figures/`：曲线、残差、相线；
- `output/tables/`：逐时点预测；
- `output/results/`：机器可读指标。

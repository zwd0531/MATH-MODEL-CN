# A题建模项目

本项目按“准备阶段”和“赛题四问”两条线分离组织：

- `preparation/`：保留正式建模前的阶段1数据审查和阶段2模型筛选、诊断过程；
- `problems/`：按问题1—4组织可直接用于论文和后续计算的正式代码与输出。

## 目录

```text
data/                       统一建模数据
reference/                  赛题原文
preparation/stage1/         数据核查、基准诊断、候选模型筛选
preparation/stage2/         主模型拟合与冻结过程的留档
problems/problem1/          第一问正式模型、解答与输出
problems/problem2/          第二问正式拟合、诊断与输出
problems/problem3/          第三问稳定性与风险分析
problems/problem4/          第四问灵敏度与决策分析
paper/                      最终论文组装区
tests/                      快速数值检查
tmp/                        临时文件
```

## 直接运行

```powershell
# 准备阶段1
python preparation/stage1/code/stage1_analysis.py

# 准备阶段2留档复跑
python preparation/stage2/code/run_stage2.py

# 第一问
python problems/problem1/run.py

# 第二问
python problems/problem2/run.py

# 第三问
python problems/problem3/run.py

# 第四问
python problems/problem4/run.py

# 四个问题统一复跑
python run_all.py

# 快速测试
python -m unittest discover -s tests -v
```

自动检查覆盖解析解性质、问题2拟合参数、SSE、多初值收敛、问题3稳定性、
问题4灵敏度和关键输出表结构。

所有脚本均从项目根目录的 `data/problem_a_timeseries.csv` 读取同一份数据，避免多份数据副本产生不一致。

## 产物规则

每个正式问题目录统一采用：

```text
output/
├─ figures/      论文图
├─ tables/       CSV表格
└─ results/      JSON结果和大体量模拟样本
```

`solution.md` 或 `output/report.md` 存放可用于论文的文字结论。准备阶段的结果不能直接替代正式问题结果；只有经确认有后续价值的模型、参数和图表才进入 `problems/`。

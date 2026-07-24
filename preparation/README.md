# 准备阶段

这里集中保存正式解题前的两部分准备工作，阶段编号不等同于赛题问题编号。

- `stage1/`：数据核查、问题1基准诊断、候选模型结构初筛；
- `stage2/`：M3多初值拟合、局部参数化复核、删点诊断、滚动时间验证、AICc、轮廓似然和wild bootstrap。

准备阶段用于保留论证过程。后续真正需要的内容已进入：

- 问题1：`problems/problem1/`
- 问题2：`problems/problem2/`

问题3、问题4将读取 `problems/problem2/output/results/problem2_results.json` 中冻结后的联合参数结果，不直接依赖准备阶段目录。

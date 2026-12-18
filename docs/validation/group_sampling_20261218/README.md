# 分组选型的抽样量对照

使用离线保存的站点候选输出和后续时段的真实观测。9 个任务各用随机种子 11、29、42 划分 3 次，得到 27 组配对结果。同一任务的重复划分共享后续时段。小时颗粒物观测按日分块，日降水观测按周分块。不同数据规模的任务构成不同。

每次比较固定候选输出、选型范围、验证和确认数据。常规抽样保留原来的一次补抽。自适应抽样允许已满足分组条件的子组按需加样。全量选型使用全部可供选型的记录，不含验证、确认和后续评价记录。最终误差按实际采用的方案计算，包含退回统一方案的情形。

## 配对结果

paired_results.csv 仅包含统计结果。case 为任务，seed 为划分种子，tier 为规模，n 和 future 分别为后续评价前的记录数和后续评价记录数。三种方式的字段如下。

| 方式 | 用于拟合分组规则的记录数 | 后续时段 RMSE |
| --- | --- | --- |
| 常规抽样 | original_rows | previous_rmse |
| 自适应抽样 | fit_rows | final_rmse |
| 全量选型 | full_fit_rows | full_rmse |

adaptive_extra 仅统计自适应分组新增的记录，不含常规补抽。same_rows_match 表示用原流程对自适应所选记录复算后，除补抽计数外，原有报告字段是否全部一致。对照版本为 16d4253。

## 复算

在本目录执行以下 Python 代码。记录数按次相加，相对误差按次等权平均。记录数减幅不代表端到端耗时减幅。

```python
import pandas as pd

d = pd.read_csv("paired_results.csv")
assert len(d) == 27 and d.same_rows_match.all()
cols = ["original_rows", "fit_rows", "full_fit_rows"]
print(d.groupby("tier")[cols].sum())
print(100 * (1 - d.fit_rows.sum() / d.full_fit_rows.sum()))
for key in ["previous_rmse", "full_rmse"]:
    change = 100 * (d.final_rmse / d[key] - 1)
    print(key, change.mean(), d.assign(change=change).groupby("tier").change.mean())
```

自适应抽样累计使用 14,506 条记录，常规抽样使用 5,904 条，全量选型使用 215,149 条。自适应抽样相对常规抽样的 RMSE 平均升高 0.07%，相对全量选型平均升高 0.42%。与全量选型相比，3 次误差升高均来自同一小规模 PM10 任务。该任务每次使用 16 条记录，全量选型每次使用 48 条。

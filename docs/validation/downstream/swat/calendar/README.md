# SWAT+ 分区降水复核与跨年验证

[实验约定](protocol.json) · [2014 年留出](2014/summary.json) · [2019 年复跑](2019/summary.json) · [2020 年冻结迁移](2020/summary.json)

**同一批 30 个流域、1,161 个分区。** 本次修复使 2019 年通过验收的分区从 35 个增加到 45 个，32 个实际用到第二源的当日雨量。上游降水误差只略有改善，仍高于固定方法和统一方案。降水指标和出口流量分别评估。

## 先查为什么没有采用

平台修复见 `c94bf73`，跨年重放见 `a9fa4b5`。沿用原有算法评分、分组复核、风险和确认门槛，不依赖在线推荐。按此前[30 流域试验](../expanded/README.md)的站点和河段锁定样本。

1. 首次评分前按可见的降水特征分配开发和验证日期。过去有的分区共 70 天，开发拿走 47 天，验证只剩 23 天，少于原要求的 24 天。重新分配不动独立确认期。
2. 对预算足以核完全部日期的日降水任务，使用完整确认时段核对峰值风险。分区 070200050805 的局部峰值风险原为 46.69%，完成全年复核后为 32.12%，仍用原 40% 上限。完整复核本身不保证采用融合。
3. 在[逐项转移表](2019/transitions.csv)中，上一版 645 个日筛失败分区有 52 个进入后续检查。7 个通过、33 个分组复核失败、11 个供试用、1 个确认失败。原有 123 个分组复核失败分区中另有 3 个通过。原 35 个全部保留。分组复核失败数变为 154，含原来未通过的 120 个、新进入的 33 个和从试用转来的 1 个。
4. [重新分配日期的 194 个分区](2019/rebalanced.csv)和[原先只做了部分抽检的 49 个分区](2019/partial.csv)可以交叉。以[实际数值变化](2019/delivery_changes.csv)判断交付影响。相对上轮，测站上游雨量改变涉及 5 个流域、6 个分区。

## 按年份核对降水

2014 年另用 2010 年拟合、2011–2012 年开发、2013 年确认。2019 年是已用于排错的复跑，拟合、开发、确认分别用 2015 年、2016–2017 年、2018 年。2020 年沿用 2019 年锁定规则、站点和参数。评价期的参考雨量与实测流量不参与选型。2014 年为时间留出，不能证明原工程校准期独立，也没有增加独立流域数。

| 逐区记录 | 获准增强 | 分组 / 统一 / 固定 | 实际改值 | 当日第二源有贡献 | 获准分区的雨量 RMSE 降低 / 升高 / 持平 / 缺参考 |
|---|---:|---:|---:|---:|---:|
| [2014](2014/zone_audit.csv) | 43 | 28 / 9 / 6 | 43 | 42 | 35 / 6 / 0 / 2 |
| [2019](2019/zone_audit.csv) | 45 | 35 / 5 / 5 | 45 | 32 | 37 / 5 / 0 / 3 |
| [2020](2020/zone_audit.csv) | 45 | 35 / 5 / 5 | 44 | 32 | 31 / 8 / 1 / 5 |

获准的订正可能只使用历史关系。是否直接用到当日第二源按 `aux_amount_days > 0` 统计。2020 年 071300090607 的 105 个可评分日持平，全年无数值改变。

按测站上游有参考的分区日汇总平方误差后开方，单位为 mm。参考站是点位代理，多个分区可能共用站点。每行列出的分区日只用于计算误差，不能当作独立案例数。

| 上游明细 | 分区日 | 单源 | 固定各半 | 统一 | 复核前 | 实际交付 |
|---|---:|---:|---:|---:|---:|---:|
| [2014](2014/upstream_proxy.csv) | 129,968 | 4.04506 | 4.00962 | 3.94338 | 4.02984 | 4.03982 |
| [2019](2019/upstream_proxy.csv) | 143,637 | 3.74465 | 3.72003 | 3.71012 | 3.72572 | 3.74325 |
| [2020](2020/upstream_proxy.csv) | 138,655 | 3.67551 | 3.64446 | 3.70283 | 3.67196 | 3.67425 |

## 出口日流量

仅纳入五条路线全部通过原生求解核验、雨量回读、同站同日比对和指标复算的案例。按历史执行耗时安排求解，先完成的流域不能代表剩余流域。见[2014 年清单](2014/cases.csv)和[2019 年清单](2019/cases.csv)。2014 年有 4 个流域无合格的 USGS 观测序列。2020 年工程的大气沉降输入缺失，不以降水试验代替原生流量结果。

| 阶段快照 | 指标 | 差值 | 运行核验 | 过程线 |
|---|---|---|---|---|
| [2014 年汇总](2014/flow_review.json) | [逐方案](2014/scores.csv) | [同站对照](2014/comparisons.csv) | [执行记录](2014/receipts.csv) | [图](2014/flow.png) |
| [2019 年汇总](2019/flow_review.json) | [逐方案](2019/scores.csv) | [同站对照](2019/comparisons.csv) | [执行记录](2019/receipts.csv) | [图](2019/flow.png) |

差值等于交付减对照。RMSE、绝对洪峰偏差和绝对到峰日偏差的负值表示改善。仅当完整雨量序列一致且模型、观测及回读均经核对才复用结果，`previous_verified_control` 标明沿用的历史对照。未完成的流域保留在清单，不计持平。

[2014 年逐流域雨量与流量](2014/rain_vs_flow.csv)和[2019 年同口径对照](2019/rain_vs_flow.csv)按河网汇总测站上游的实际改值数，再与模型回读的分区日逐例核对。只要两者不符，停止该年结果汇总。缺少降水参考时，雨量误差差值留空。

| 流域和年份 | 上游降水代理 RMSE 变化（mm） | 日流量 RMSE 变化（m³/s） | 洪峰绝对误差变化（m³/s） |
|---|---:|---:|---:|
| 07020006 · 2014 | −0.00699 | −0.02146 | +0.09230 |
| 07020010 · 2014 | −0.00311 | +0.00127 | +0.11512 |
| 07020010 · 2019 | −0.03047 | −0.00463 | −0.00148 |

三个例子均相对单源。07020010 两个年份的上游雨量代理误差都下降，出口流量却一升一降。07020006 在 2014 年的日流量 RMSE 下降，洪峰绝对误差同时增大。例子仅用于说明指标差异，不参与方案选择。

## 复现顺序

先按[原试验](../expanded/README.md)准备工程、求解器和原始运行目录 `ARCHIVE`。保留上一轮 35 个增强分区的 `PREVIOUS/full/swat` 目录作为转移分析对照。将下列占位符换成本地路径。在已安装依赖的仓库根目录运行，设置 `PYTHONPATH=src`、`ECODATA_DS_MAX_CALLS=0`。

```text
python tools/downstream/swat_holdout_weather.py GHCN.parquet ARCHIVE ROUND/inputs
python tools/downstream/swat_replay_daily.py ARCHIVE ROUND/independent --independent ROUND/inputs
python tools/downstream/swat_replay_daily.py ARCHIVE ROUND/replay
python tools/downstream/swat_holdout_audit.py ARCHIVE PREVIOUS ROUND 2014
python tools/downstream/swat_holdout_audit.py ARCHIVE PREVIOUS ROUND 2019
```

后一条同时验证 2020 年冻结迁移。按清单逐站下载 2014 年观测，以保留缺资料的站点记录。2019 年沿用历史归档。流量命令可用 `--hucs` 指定子集复核。遇到缺失观测时，该案例退出并保留失败原因，其他案例继续。

```text
python tools/downstream/usgs_discharge.py --work ROUND/independent/usgs --start 2014-01-01 --end 2014-12-31 SITE
python tools/downstream/swat_calendar.py ARCHIVE ROUND/independent 2014 --workers 2
python tools/downstream/swat_calendar.py ARCHIVE ROUND/replay 2019 --workers 2
python tools/downstream/swat_calendar_report.py ROUND/independent 2014 OUTPUT/2014
python tools/downstream/swat_calendar_report.py ROUND/replay 2019 OUTPUT/2019
```

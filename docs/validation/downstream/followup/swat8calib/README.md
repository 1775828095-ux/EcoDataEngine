# 原始 NAM 率定与 USGS 评价站的重叠风险

**30 站均有率定期内的历史日流量。尚不能确认哪一站实际用于率定，也不能认定任何一站完全独立。** 本次直接检查原始压缩包，并以 USGS 历史日值核实记录是否存在。没有新增模型求解、改动评分或把历史资料用作新的检验集。

## 哪些事实可以复核

1. [Zenodo 的 NAM 工程](https://doi.org/10.5281/zenodo.12750127)说明有局部河段率定。[132 份原始工程清单](projects.csv)中，全部 `time.sim` 设为 2000–2018 年，全部 `calibration.cal` 带有 NAM_CAL_FDC 标记。131 个以 07 开头的 HUC8 带汇总图，额外的 10300200 不带该图且未进入评价。30 个目标工程的率定参数文件摘要与[五组复跑核查](../swat8review/inputs.csv)逐一吻合。
2. [Gao 等的会议材料第 14 页](https://swat.tamu.edu/media/o4dnigsh/c3-2-2024-swat-conference-jg-parallel-calibration.pdf#page=14)描述 131 个 HUC8 的并行率定，预热 1997–1999 年，率定 2000–2018 年，目标包含本地水文站流量历时曲线。原包运行时段与公开率定时段相符。材料第 7 页提到站号、河段、汇水面积对照表，未给出本次归档逐站采用清单。仅凭起止年和样本数无法建立逐站对应。
3. [逐站资料](stations.csv)保留 USGS 站号、河段、COMID、原始输出名和时间序列 ID。核查未经平台修改的 `object.prt`，23 站的河段有 `comid_` 输出、2 站有 `fish_comid_` 输出，25 份文件首末日均为 2000-01-01 和 2018-12-31。另 5 站未列出该河段输出，站号为 05336700、053813595、05359500、05514500、05586745。列出了模拟输出不证明使用本站实测，缺少输出也不能证明排除了本站。
4. 通过 [USGS 时间序列元数据](https://api.waterdata.usgs.gov/ogcapi/v1/collections/time-series-metadata/schema?f=html)和[日值接口](https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily)查询 00060 日均流量（统计码 00003，ft³/s）。统一抽查 2018 年 7 月 1–7 日，核对站号和序列 ID、时间范围、值和状态。210 条均为已批准有限值，206 条无额外限定，每站至少有一条无限定值。05359500 有两条历史序列，使用匹配该周日值 ID 的序列。仅凭当前档案能证明该周存在历史资料，无法确认项目制作时的资料版本、其余年份覆盖或率定实际使用。

## 如何解释旧实验

2014、2015 年落在公开率定期间。2019、2020 年晚于该期间，可以报告跨时段复查，不能据此将同一测站写为从未参与率定。要明确排除率定重叠，需要相同版本的 DDS 逐站目标清单或带站号、COMID、时间范围与筛选记录的原始运行档案。

## 复现

BASINS 为原始 132 个 ZIP 所在目录。CACHE 与 OUT 需使用新目录，复用已保存的 `metadata.json`、`daily2018.json` 时去掉 `--fetch`。在线资料后续可能修订。测试只检查仓库内的清单和构造样本。

~~~powershell
$env:PYTHONPATH='src;.;tools;tools/downstream'
python tools/downstream/swat8_calib.py BASINS CACHE OUT --fetch
python -m pytest -q tests/test_swat8_calib.py
~~~
# SWAT+ 新流域复核与 2020 年替代沉降敏感性试验

**保留两本账。** 2019 年按原工程新增两个流域，累计 35 个不同 HUC8。2020 年用独立来源的沉降网格另做四个流域的敏感性试验。两部分均使用实测日流量复核，未用评价流量调参或改变评分门槛。2020 年的替代沉降不计入原工程同源验证。

## 2019 年新增两个流域

从[上一轮合格但未运行的清单](../swat3/screening.csv)按工程字节数、HUC8 升序取前两项，排除重复流域和站号。沿用[原方法](../swat3/README.md)和已冻结的测站、河段与日期，2015 年训练、2016–2017 年开发、2018 年复核、2019 年评价。按单源、固定各半、统一、复核前分组、最终交付五种输入比较，九次原生求解，一项完全相同输入复用。

| HUC8 | USGS 站号 | 有效日 | 交付改变上游分区日 | 交付 RMSE | 相对单源差值 | 相对固定各半差值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 07080106 | 05472500 | 292 | 57 | 19.495944 | −0.002491 | −5.425005 |
| 07100005 | 05481000 | 292 | 0 | 17.504955 | 0 | +1.321054 |

流量单位均为 m³/s，差值按交付减去对照计算。07080106 的峰值绝对误差减少 0.600185 m³/s，KGE 下降 0.000238。07100005 交付与单源相同，固定各半更优。仅一个新增流域的交付在上游实际改变降水，未据此改选其他方案。

[工程](2019/cases.csv) · [气象复核](2019/weather_review.csv) · [输入路径](2019/weather_paths.csv) · [上游代理](2019/upstream_proxy.csv) · [日流量图](2019/flow.png) · [五组评分](2019/scores.csv) · [差值](2019/comparisons.csv) · [求解回执](2019/receipts.csv)

## 2020 年单列的 EPA TDep 情景

[NAM 原工程](https://doi.org/10.5281/zenodo.12750127)的 atmo.cli 只声明 1960–2019 年。末尾重复值不能作为新一年观测。[原 2020 年方案](../../swat/calendar/protocol.json)的同源沉降缺口仍保留。使用 [EPA TDep](https://gaftp.epa.gov/castnet/tdep/CURRENT_grids/) 的监测与模型融合年产品，检验相同沉降条件下的降水处理差异。它含全年信息，只适用于回算，不能作为测站直接观测或实时预报证据。

- 按[产品说明](https://gaftp.epa.gov/castnet/tdep/Total_Deposition_Documentation_current.pdf)及[十个归档文件及摘要](sources.csv)读取 2019、2020 年五层数据。将每个降水站的经纬度按 WGS84 转至 EPSG:5070，在每层单独取包含该点的格元。站点近似分区，未作面积平均。年湿沉降质量（kg N/ha）乘 10 后除以年降水（cm）得到雨水浓度（mg N/L）。干沉降取颗粒铵、颗粒硝酸盐年通量（kg N/ha/年），未并入气态氨或硝酸。
- [覆盖核查](coverage.csv)包括原 30 个流域、1,161 个分区，2020 年取得 4,644 项输入。2019 年以同法回查，4,644 项均与原工程数值不同，存在来源与处理差异。保留原工程 60 年历史，只在独立副本替换沉降文件。逐项核对其余文件字节、原站号与河段、原冻结降水策略以及同一流域五组输入的沉降摘要。
- 按历史单源运行耗时由短到长试算。前三个流域的交付均未改变测站上游降水，随后按同一顺序加跑第四个。报告全部四项，此样本具有选择性。使用 2017–2019 年预热和 2020 年 [USGS 日流量](https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily)评价。20 条对照含 15 次原生求解、5 条输入一致复用。未验证原工程历史率定是否独立。

| HUC8 | USGS 站号 | 有效日 | 交付改变上游分区日 | 交付 RMSE | 相对单源差值 |
| --- | --- | ---: | ---: | ---: | ---: |
| 07050003 | 05359500 | 265 | 0 | 16.491481 | 0 |
| 07030002 | 05331833 | 302 | 0 | 7.383673 | 0 |
| 07030003 | 05336700 | 269 | 0 | 23.571091 | 0 |
| 07140103 | 07016500 | 354 | 196 | 36.127853 | −0.007323 |

共 1,190 个合格站日。07050003 的 124 个改动分区日全在测站上游之外。07140103 日流量 RMSE 略降，但峰值绝对误差增加 0.299352 m³/s，且交付 RMSE 高于固定各半 0.643107 m³/s、高于复核前分组 0.069511 m³/s。不能据此推断普遍改善，亦不能推断替代沉降带来的真实效益。

[沉降输入对照](2020/forcing.csv) · [日流量图](2020/flow.png) · [五组评分](2020/scores.csv) · [差值](2020/comparisons.csv) · [求解回执](2020/receipts.csv)

## 复现

沿用[上一轮环境和归档](../swat3/README.md)，另装 rasterio 1.5.2。ARCHIVE、ROUND 分别为原工程归档与原冻结策略目录，R3 为第三轮工作目录，PREP 为新工作目录，OUT 为结果目录。将 sources.csv 的十项按 file 列存到 PREP/tdep，脚本核对摘要，在线滚动更新的版本不能混用。原始工程、站点响应与大体积求解文件保留在本地。

```text
python tools/downstream/swat_round4_report.py PREP --from-round3 R3
python tools/downstream/swat_expand.py --work PREP enroll --selected PREP/primary.csv --limit 2
python tools/downstream/swat_expand.py --work PREP run --workers 2
python tools/downstream/swat_tdep_pilot.py ARCHIVE ROUND PREP --coverage-only
python tools/downstream/usgs_discharge.py --work PREP/tdep-run/usgs --start 2020-01-01 --end 2020-12-31 05359500 05331833 05336700 07016500
python tools/downstream/swat_tdep_pilot.py ARCHIVE ROUND PREP
python tools/downstream/swat_round4_report.py PREP --out OUT
python -m pytest -q tests/test_swat_round4.py tests/test_downstream_swat_round3.py tests/test_swat_calendar.py tests/test_swat_forcing_coverage.py
```

核对 PREP/coverage.csv 和本文所附 coverage.csv。主报告回读逐日配对、原生完成日志和文件摘要，输出两个年度子目录。

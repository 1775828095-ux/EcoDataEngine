# MODFLOW 6　水力试验与长记录井复查

**原生基线复跑一致。新增可用的同层水力传导系数和独立评价井均为 0。** 本次扩展资料搜索范围，保持[上轮](../mf64/README.md)的非承压、整段筛管落在模型层内、逐月有合格记录、排除校准井等条件。沿用单井单次稳态评分。

## 水力试验

从 [USGS Lower Mississippi–Gulf 公开试验集](https://doi.org/10.5066/P9L2XNXU)下载文本表与字段说明并核对 MD5。发布页概述称有 690 次试验，实际表内有 691 行、691 个不同的 pt_no，按原表全量核对，行数不代表独立试验数。按 NAD83 重投影至 250 m 模型网格。[落入活动格的 6 行](field.json)为 532、536、542–545，水平传导系数和导水系数均填缺测码 −9999。全表未找到 NC-144 对应的风化壳代码 100RGLT。没有用井深、比出水量或邻层系数代替目标层实测值，也未据此修改模型。

## 独立井筛选

[USGS 公开序列](https://api.waterdata.usgs.gov/ogcapi/v0/collections/time-series-metadata)检索框为西经 88.94° 至 81.22°、北纬 33.65° 至 37.87°，变量 72019。508 条序列中 147 条为日均，起止时间覆盖 1985 年 1 月至 2015 年 12 月的有 12 条。4 口在非活动格或网格外。其余 8 口见[逐井清单、下载地址及摘要](inventory.json)。

| 井 | 有合格记录的月份 | 处理依据 |
|---|---:|---|
| NC-40、Sv:E-002 | 未再抽取 | 原工程校准资料中已有 |
| MG:F-005、LAW 3、LI:G-001 | 154、113、218 | 承压井，且月份不齐 |
| [03PP01](https://www.usgs.gov/apps/ngwmn/provider/USGS/site/345403085160001/) | 363 | 筛段 11–72 英尺。[NOAA](https://geodesy.noaa.gov/web_services/ncat/) 将井口地面高程从 NGVD29 的 225.552 m 转为 NAVD88 的 225.539 m。筛顶比模型顶高 0.499 m，地面高程精度约 6.096 m，无法确认整段同层 |
| [Hm:O-015](https://www.usgs.gov/apps/ngwmn/provider/USGS/site/351428085003600/) | 372 | 筛段 50–262 英尺。筛底 146.865 m，比模型底低 57.733 m |
| [NC-144](https://waterdata.usgs.gov/monitoring-location/USGS-351808082374302) | 372 | 原井保留，独立性和筛段重新复核 |

## 原生复跑

由 [USGS 原始工程](https://doi.org/10.5066/P91LFFN1)重建副本，运行 MODFLOW 6.8.2。求解正常，1,695,168 个活动单元的[水头文件和水量收支文件](baseline.json)与前次平台基线逐文件 SHA-256 一致。[NC-144 实测平均水头](replay.json) 645.21353 m，模拟值 644.31529 m，RMSE 0.89824 m。11,218 个日均值合并成一个稳态参考。此次未新增融合对照，不能据此认定融合有效。仍需井旁同层水力试验和覆盖完整评价期的其他未校准井。

## 复现

按[前轮说明](../mf64/README.md)准备 DATA、上一轮目录 PREVIOUS 与同一 EXE。WORK 使用空目录。下载的在线资料可能更新，清单变化时需重新核实。

```text
python tools/downstream/mf6_usgs_baseline.py DATA WORK/baseline EXE
python tools/downstream/mf66_inventory.py DATA PREVIOUS WORK OUT --fetch
python tools/downstream/mf66_conductivity.py WORK OUT/field.json --fetch
python -m pytest -q tests/test_mf66_inventory.py
```

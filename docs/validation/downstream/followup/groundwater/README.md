# MODFLOW 6 · 田纳西河流域基线与独立井筛查

**真实工程 1 个，融合与独立井精度比较 0 个。** 从 [USGS 发布的 75 个稳态分区](https://water.usgs.gov/catalog/datasets/1e58b2a8-676e-45db-bdb3-07a0777ce4a6/)按工程包大小先取 06，未用误差挑选区域。模型为单层非承压、250 m 格网。保留原校准参数，未使用 DeepSeek。该段证据可支持跨版本复算，不能用于证明融合提高水头精度。

## 先核对求解和水量平衡

[运行凭据](audit.json)记录了输入、程序和输出摘要。Windows x64 下运行 mf6.exe 6.8.2，退出码 0，正常结束，输入文件校验值未变化。原工程的水量平衡相对差在累计量和流率两栏均显示为 −0.00%，仅代表列表文件的显示精度。

| 比较 | 数值 |
|---|---:|
| 总网格 / 活动单元 | 4,156,196 / 1,695,168 |
| 与 USGS 6.0.4 模拟水头相比的 RMSE | 0.000001976 m |
| 平均偏差（本次减发布值） | −0.000000151 m |
| 最大绝对差 | 0.000186207 m |

![原场、复算差异与独立井筛查](heads.png)

A 为复跑水头，B 为每个 1 km 方块内最大的绝对差，C 中绿色表示辅助网格可唯一对应，灰色为保守排除区，橙色为待核实井。图 B 与 A 的单位分别为毫米和米。用原始 250 m 网格计算全部指标。

## 为什么暂停融合

1. **井位独立性。** 本分区随工程提供的 332 口井中，122 口有正校准权重，其余 210 口落在 30 个共用单元。未把未赋权记录当成独立实测。另从 [USGS 实地测量](https://api.waterdata.usgs.gov/ogcapi/v0/collections/field-measurements)获取 1985 至 2015 年的 72019 地下水埋深记录。对 50,726 条记录逐一筛查，6,804 条质量或时间等不符，9,573 条命中原 75 个分区井号，16,841 条不在活动区，余下 17,508 条来自 1,375 个站点。
2. **观测口径。** [独立井初筛](wells.json)仅将落在单一网格且有至少 10 个年份记录的 44 口井送去核查元数据。10 年只用于缩小核查范围。按 [USGS 井型编码](https://md.water.usgs.gov/groundwater/gwspecial/GWSI_4.9_Manual.pdf#page=59)，7 口明确为单一非承压含水层，2 口承压，35 口未知。覆盖 31 年和 30 年的两口井分别为 NGVD29、NAVD88，后者井深约 79.86 m，格网层厚仅 26 m。井深不能代替筛管深度。原工程说明只写平均海平面，观测为地面以下英尺数。需核实井筛管、层位和统一高程基准，再将同期观测换算为水头。
3. **辅助源。** [GLHYMPS v1](https://doi.org/10.5683/SP2/DLGXYO) 的地理数据库字段已经是十进对数，区域取值 −16.5 至 −10.9，与 [Gleeson 等，2014，表 1](https://doi.org/10.1002/2014GL059856) 的量级相符。旧版整数列才需除以 100。[换算记录](glhymps.json)采用原说明给出的水密度、重力和黏度，换算至米/日。按单元中心匹配，排除投影后 42 个无效几何各部分的外接矩形，保守排除 1,012,664 个活动格，余下 682,504 格唯一匹配。矩形会多排除正常区域，不能将灰色直接解读为数据缺失。地表岩性与模型有效含水层尚未逐层对应，未覆盖原传导系数。参见[原模型研究](https://doi.org/10.1029/2019WR026724)。

## 复现

本地目录为 D 盘 collab-followup/round2/mf6。DATA 放置 [USGS 原始档案](https://www.sciencebase.gov/catalog/item/631405c5d34e36012efa3190)中的 models.06.zip、outputs.06.zip、Data_Subdomain.zip、PEST_Subdomain.zip 以及 [Borealis 72026](https://borealisdata.ca/api/access/datafile/72026) 的 GLHYMPS.zip。仅解压数据，另备可信的 MF6 可执行程序。使用 Python 3.13、NumPy、FloPy、requests、pyproj、GeoPandas、pyogrio、Rasterio、Matplotlib。WORK 为全新目录，本次为 DATA/baseline1。USGS 接口会更新，重现原快照应保留 waters 和 stations.json。

```text
python tools/downstream/mf6_usgs_baseline.py DATA WORK PATH_TO_MF6
python tools/downstream/mf6_well_inventory.py DATA WORK/case DATA/waters DATA/wells.json
python tools/downstream/mf6_glhymps.py DATA WORK/case DATA/glhymps.json
python tools/downstream/mf6_baseline_plot.py DATA WORK heads.png
```

求解日志位于 WORK/stdout.log，模型列表、HDS 和 CBC 位于 WORK/case。将 MF6_LOCAL 设为 DATA 可在 tests/test_downstream_mf6.py 中核对全部输入及逐格结果。

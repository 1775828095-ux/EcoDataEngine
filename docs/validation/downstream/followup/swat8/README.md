# SWAT+ 历史沉降版本对照

**五组原生回算均正常结束。** 同一流域更换沉降产品版本后，2020 年流量略变，五种降水方案的误差排序保持不变。本次只检验一个既有站年对外部资料版本的敏感性，未新增独立验证年份。

## 资料与口径

从 [EPA TDep 2022.02 归档](https://gaftp.epa.gov/castnet/tdep/Archived_grids/2022_02_archive_grids/)取得 2000、2015、2020 年共 15 份网格。参照 [EPA 版本说明](https://gaftp.epa.gov/castnet/tdep/Archived_README/Total_Deposition_Documentation_archived_2022_02.pdf)，沿用[上次面均总量情景](../swat6/README.md)，在 HUC8 07140103 的 20 个 HUC12 分区对每个图层计算格元相交面积权重。将铵、硝酸盐湿沉降的分区年质量通量分别乘 10，再除以年降水量（cm），得到 mg N/L。还原氮与氧化氮干沉降以 kg N/ha/年计。后两项包含额外氮物种，只作敏感性试验。

[与原工程比对](historical.csv)时，选用[原始 NAM 年表](https://doi.org/10.5281/zenodo.12750127)中逐年变化区间的起止年 2000 和 2015。20 区 × 4 字段 × 2 年共 160 项，均未在三位小数上复原。此结果只排除这套版本与提取方法的直接等价性。2020 年的 NAM 列保留为空。该年仍不能纳入同源下游验收。

## 原生复跑

沿用 USGS 07016500 测站、2017 至 2019 年预热和 2020 年同一批 354 个合格实测日。每组对照仅允许 `atmo.cli` 与上一轮面均总量情景不同。其余入模文件、引擎、降水策略与实测摘要均已核对。日流量 RMSE 单位为 m³/s。

| 降水方案 | 上次 TDep 2026.01 | 本次 TDep 2022.02 |
|---|---:|---:|
| 单源 | 36.134468 | 36.134580 |
| 固定各半 | 35.484375 | 35.484390 |
| 统一 | 35.564695 | 35.564716 |
| 复核前分组 | 36.058296 | 36.058170 |
| 默认交付 | 36.127578 | 36.127547 |

默认交付与本次单源相差 −0.007033 m³/s。仅更换沉降版本后，默认交付全年 366 天中有 211 天流量发生变化，日变化最大 0.030764 m³/s，峰值与峰时未变。[逐项评分](scores.csv)及[运行凭据](receipts.csv)给出完整记录。

## 复现

按[下载地址及 SHA-256 清单](sources.csv)下载 15 个 EPA 网格 ZIP 到 GRIDS，将相同的 USGS 边界快照放在 PRIOR6。ARCHIVE 为原工程存档，PRIOR4 和 PRIOR6 分别沿用[第四轮](../swat4/README.md)与[第六轮](../swat6/README.md)工作目录。WORK 必须为新目录。需安装 rasterio、shapely 和已有 SWAT+ 下游依赖。去掉 `--solve` 可以只生成历史对照表。

~~~powershell
$env:PYTHONPATH='src;.;tools;tools/downstream'
python tools/downstream/swat8_archive.py ARCHIVE GRIDS PRIOR6 PRIOR4 WORK --solve
python -m pytest -q tests/test_swat8_archive.py
~~~

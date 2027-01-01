# MODFLOW 6 同层辅助传导资料核查

本轮复跑了 HUC06 原生工程，核查了两个公开资料集。**没有新增可用于融合的同层等效水平水力传导系数 K。** 保持原模型参数及评价规则，未执行融合对照。以下结果只覆盖本次核查的数据。

## 1. 250 m 栅格实际提供了什么

目标为 [USGS HUC06 模型](https://doi.org/10.5066/P91LFFN1)的 250 m 单元，K 单位为 m/d。[NC-144 评价井](../mf64/README.md)所在单元的层顶、层底分别为 651.86 和 630.86 m（NAVD88），厚度 21 m，评价井筛段处于风化壳内。候选参数需有相应层位、空间尺度和水平传导方向的依据。

核对了 de Graaf、Condon 与 Maxwell（2020）的[公开数据](https://doi.org/10.25739/e2fw-fe79)、[论文](https://doi.org/10.1029/2019WR026004)和[字段说明](https://data.cyverse.org/dav-anon/iplant/projects/commons_repo/curated/deGraaf_hyper-resolution_parameterizition/ReadMe.txt)。下载六个压缩文件共 811,856,644 字节，逐一验证摘要、解压并以 32 行为一块读取全部栅格。[原始链接、文件摘要、有效格数和数值范围](verification.json)可逐项核对。

| 分辨率 | 发布字段 | 全域有效格数 | 与目标 K 的区别 |
|---|---|---:|---|
| 250 m | 浅层厚度 | 176,456,142 | 提供长度，无法据此推算水力传导系数 |
| 250 m | 总厚度 | 191,621,587 | 除物理量不同外，还覆盖整个含水层 |
| 1 km | 浅层厚度、总厚度 | 9,446,417、10,182,773 | 空间尺度不同，浅层边界与模型层界的对应关系未确认 |
| 1 km | de Graaf 与 GLHYMPS 的整层导水系数 T | 各 9,905,850 | 覆盖整层，且网格边长为目标的四倍 |

六个 PCRaster 文件均未检出内嵌坐标参考系，压缩包里也没有配套投影文件。本次未猜测投影或提取井位值。两个 T 场在发布说明中标为 m/d，与[导水系数的通常量纲](https://pubs.usgs.gov/of/1991/0199/report.pdf#page=23)不一致。即使确认单位后可按对应饱和厚度计算平均 K，也不能把整层平均值当作目标浅层 K。

## 2. GLHYMPS 2.0 是否提供了新的参数

根据 Huscroft 等的[数据发布页](https://doi.org/10.5683/SP2/TTJNIU)、[字段说明](https://borealisdata.ca/api/access/datafile/71773)和[论文](https://doi.org/10.1002/2017GL075860)，以 HTTP 字节范围读取 ZIP 目录和完整属性表。逐批核查 1,803,242 条 DBF 记录并验证 CRC。沿用[前次井位叠置](../mf64/verification.json)的原始多边形编号 `USA_NC770`，只查到一条同编号记录。`GUM_K=1` 表明数值沿用原 GLHYMPS，`logK_Ferr_=-1410` 对应 log₁₀(k/m²) 为 −14.10，与上一版本一致，粒度与目标层位缺少对应证据。

[本轮属性追溯](glhymps2.json)只核查编号来源，未下载完整几何或重新判定坐标归属。不能把沿用旧值的记录算作新独立测量。

## 3. 原生求解与复现

用 MODFLOW 6.8.2 对 1,695,168 个活动格重新求解。[本次](baseline.json)和[前次](../mf67/baseline.json)的输入、水头和水量收支文件摘要相同。沿用 NC-144 的一个独立稳态评价值，观测 645.21353 m，模拟 644.31529 m，单井 RMSE 0.89824 m。审计文件中的 `against_published_simulation` 比较的是两次模拟结果。外部井位评价见 [target](verification.json)。

按[原工程说明](../groundwater/README.md)准备 DATA 和 EXE，WORK 为本地空目录，OUT 为输出目录。使用已安装 PCRaster 驱动的 Rasterio。六个压缩包逐一解压到 WORK 内的临时目录，单个最大约 2.8 GB，处理后释放。已缓存的文件可去掉 `--fetch` 离线复核。

~~~text
python tools/downstream/mf6_usgs_baseline.py DATA WORK/base EXE
python tools/downstream/mf68_aquifers.py WORK OUT --fetch
python tools/downstream/mf68_glhymps2.py WORK OUT --fetch
python -m pytest tests/test_mf68_aquifers.py
~~~

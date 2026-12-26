# CAPTEX 第 5、7 场 · 萨德伯里释放

**两场分别实跑 CALMET → CALPUFF 三路对照，新增 331 个不同的完整受体采样窗。** 沿用第 1 场[冻结的复核方案](../captex5/review.json)，复核方案保留网格风矢量、气温等权。两场相对网格对照的 RMSE 均略有增大。风温全部等权在第 5 场改善、第 7 场退化，未据此重新选择权重或修改评分标准。

| 释放 | 方案 | 完整窗口 | RMSE（pg/m³） | MAE（pg/m³） | 实测非零且模拟非零 |
|---|---|---:|---:|---:|---:|
| 5 | [网格对照](release5/grid/paired.csv) | 100 | 1176.0302 | 400.3739 | 11 / 24 |
| 5 | [风温等权](release5/blend/paired.csv) | 100 | 1150.8562 | 383.3902 | 11 / 24 |
| 5 | [冻结复核](release5/reviewed/paired.csv) | 100 | 1176.0323 | 400.3748 | 11 / 24 |
| 7 | [网格对照](release7/grid/paired.csv) | 231 | 2056.4087 | 552.2962 | 4 / 38 |
| 7 | [风温等权](release7/blend/paired.csv) | 231 | 2116.6872 | 559.3693 | 5 / 38 |
| 7 | [冻结复核](release7/reviewed/paired.csv) | 231 | 2056.4549 | 552.3026 | 4 / 38 |

[第 5 场](release5/audit.json)覆盖 56 个受体、100 个 6 小时窗。[第 7 场](release7/audit.json)覆盖 57 个受体、105 个 3 小时窗和 126 个 6 小时窗。第 7 场的[原始文件](../captex.csv)有 21 条完全重复记录，整份文件按受体、起时和时长去重后再截取首日。每个窗口的模拟值取相应完整小时均值，保留实测零值，各窗等权。加上[已完成的四场](../captex8/README.md)，共 6 场、976 个完整窗口。按场比较，复核方案相对网格的 RMSE 三降三升，未见稳定改善。

## 输入核对

1. 按 [NOAA CAPTEX 报告表 1](https://www.ready.noaa.gov/documents/Tutorial/captex/arl-142.pdf#page=5)与[既有资料](../captex.md)核对源位置 46.62°N、80.78°W。第 5 场于 1983 年 10 月 26 日 03:45 UTC 开始，180 kg 在四个整小时内按 15、60、60、45 分钟折算。第 7 场于 10 月 29 日 06:00 UTC 开始，183 kg 分三个整小时释放。按源开始所在整点起算 24 小时，核对求解日志内的源坐标、逐时系数和总质量。第 5 场首尾小时内为均匀近似。
2. 两场分别读自己的 [AWRF 原时次](../captex_surface.csv)，每场连续 25 帧。与 [NOAA ISD 萨德伯里机场 YSB](https://www.ncei.noaa.gov/pub/data/noaa/1983/717300-99999-1983.gz) 实测逐小时配对。按记录经纬度 46.617°N、80.800°W 找到约 4.40 km 外的最近格点，旋转风向后按原规则试算。五个地面站从前一天 05 UTC 开始，分别有 47 和 50 条整点记录。每场只改变 YSB 自释放首小时起的风温，其他站及预热相同。各场各有 3 条降水类别不明确或属混合、固态的记录保留 9999。第 5、7 场分别另有 1、2 条云量缺测。沿用 PMCH 不计干湿沉降的设置。
3. 改用 [NOAA IGRA 72734](https://www.ncei.noaa.gov/pub/data/igra/data/data-por/USM00072734-data.txt.zip) 替换远离新源的 74570，保留 72520、72528，在每场对应日期独立读取三站 21 个探空剖面，分别计 303 和 314 层。72734 距源约 275 km，在 400 km 搜索半径内。三路共用地表、控制文件和高空观测。CALMET 两项 BIAS 提示与前批相同，保存在核验记录中。核对地面站坐标及高空站号、CALPUFF 三维气象文件、各受体的时间和单位，六次求解均正常结束。
4. 原试验的地面站、探空和网格位置均位于代顿一带，直接沿用会错配。本轮复用的是[既有算法](../captex7/README.md)和求解器，没有复用其他场次的风温。两次释放共用同一区域和部分测站，真实气象稀疏，20 km 网格、首日截断和使用事后探空限制了推广范围。

## 峰值与时刻

沿用[前四场规则](../captex8/README.md)，每个受体至少有两个不重叠的同长度窗口，实测至少有一个正值。只在三路模拟均检出时比较峰值窗口的起始时刻。第 5 场合格受体 13 个，三路共同检出 8 个，峰时 MAE 均为 0.75 小时。第 7 场 20 个中共同检出仅 3 个，峰时均落在同一窗口。复核方案漏报另外 17 个，不能据此称到达时刻完全准确。[逐受体明细](timing.csv)与[峰值及漏报汇总](peaks.csv)同时保留。

## 复现

按[第 6 轮](../captex6/README.md)准备 Windows 原生 REF、DATEM 和 CACHE。将上述 717300 和 72734 文件按原文件名放在 EXTRA，使用空目录 RUN、OUT。可执行程序和输入归档按摘要核验，来源版本变化时停止。仓库根目录运行以下命令。

~~~text
python tools/downstream/captex8_expand.py 5 REF DATEM CACHE RUN/five OUT/release5 EXTRA
python tools/downstream/captex8_expand.py 7 REF DATEM CACHE RUN/seven OUT/release7 EXTRA
python -c "from tools.downstream.captex8_expand import save_timing, Path; save_timing(Path('OUT'))"
python -m pytest -q tests/test_captex8_expand.py tests/test_captex8_native.py tests/test_captex7_native.py
~~~

最后一条命令可仅用仓库记录复核，不需要安装原生程序。

## 六次释放汇总

[逐场指标](six/events.csv)按释放等权计数。复核方案的浓度 RMSE 相对原网格 3 降、3 升，相对固定等权 2 降、4 升。全部 [114 个符合峰值条件的受体与释放组合](six/timing.csv)中，只有 43 个三路都检出，各场在这些组合上的峰时 MAE 与原网格持平。漏报保留为漏报。

![六次释放的逐窗误差分布及代表受体的观测和三路模拟](six/paired.png)

图中曲线段表示采样窗口内均值。示例按各受体相对网格的平均绝对误差变化选取改善组和退化组的中位附近个例。执行 `python tools/downstream/captex8_timing.py OUTPUT --all-releases` 复算。

# CAPTEX 2 与 4　新增两场 Dayton 释放回算

**新增 316 个完整受体采样窗。** 两场沿用第 1 次释放时确定的[风温复核结果](../captex5/review.json)。与网格对照相比，冻结方案两场的 RMSE 降幅均小于 0.02%。全等权方案第 2 次变差，第 4 次误差明显降低，但在 51 个实测非零窗口中，模拟非零的命中数由 19 降至 16。不能据此认定融合可以稳定改善羽流模拟。

| 释放 | 方案 | 完整窗 | RMSE（pg/m³） | MAE（pg/m³） | 实测非零且模拟非零 |
|---|---|---:|---:|---:|---:|
| 第 2 次 | [网格对照](release2/grid/paired.csv) | 127 | 4476.591 | 1418.930 | 19 / 41 |
| 第 2 次 | [风温等权](release2/blend/paired.csv) | 127 | 4755.277 | 1489.186 | 18 / 41 |
| 第 2 次 | [保留网格风，气温等权](release2/reviewed/paired.csv) | 127 | 4476.130 | 1418.808 | 19 / 41 |
| 第 4 次 | [网格对照](release4/grid/paired.csv) | 189 | 4070.287 | 1244.732 | 19 / 51 |
| 第 4 次 | [风温等权](release4/blend/paired.csv) | 189 | 2673.100 | 775.741 | 16 / 51 |
| 第 4 次 | [保留网格风，气温等权](release4/reviewed/paired.csv) | 189 | 4070.244 | 1244.721 | 19 / 51 |

两场均为首日 24 个整小时的回算。[第 2 次](release2/audit.json)覆盖 49 个受体、48 个 3 小时窗和 79 个 6 小时窗。[第 4 次](release4/audit.json)覆盖 59 个受体、80 个 3 小时窗和 109 个 6 小时窗。连同[第 1、3 次](../captex7/README.md)，四场共 645 个不同的“释放、受体、起时、时长”组合。重复求解和三组对照都不增加窗口数。不同事件可能使用相同受体。

## 输入与时段核对

1. [NOAA 报告表 1](https://www.ready.noaa.gov/documents/Tutorial/captex/arl-142.pdf#page=5)给出两次释放点均为 39.90°N、84.22°W。1983 年 9 月 25 日 17:05–20:05 UTC 共释放 201 kg。为适配小时计算，分别按 55、60、60、5 分钟分摊至 17、18、19、20 时开始的 4 个小时。总质量保留，首尾小时内排放作均匀近似，未做到分钟级重现。1983 年 10 月 14 日 16–19 UTC 共释放 199 kg。按原控制配置写入模拟开始至次日同一整点的 24 小时，防止重复释放。复核 CALPUFF 清单中的速率和 24 个实际缩放系数。
2. 第 4 次原探空站 74570 在 10 月 15 日 12 UTC 缺风向、风速，跳至 18 UTC 实测会留下 18 小时间隔，超过 CALMET 本次运行允许的 14 小时。邻站 72426 在该日无可用剖面。改用 [NOAA IGRA 72425](https://www.ncei.noaa.gov/pub/data/igra/data/data-por/USM00072425-data.txt.zip) 当天及前后的 5 个实测剖面，按[IGRA 格式](https://www.ncei.noaa.gov/pub/data/igra/data/igra2-data-format.txt)核对站号、时间、坐标、风温和 500 hPa 覆盖。三组全程使用新站实际位置，地面 FFO 站保持原样。新站位于计算域南界以南约 57 km、距释放点约 222 km，落在原 400 km 高空搜索半径内，不能当作释放点当地探空。两场均保留 72520、72528，第 2 次仍用 74570。每场各 15 个 12 小时间隔剖面，分别为 197 层和 201 层。
3. 按[地面观测格式](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf)读取 5 站逐时记录。按[CALMET 表 E-12](https://www.calpuff.org/calpuff/download/MMS_Files/MMS2006_Volume2_CALMET_Preprocessors.pdf#page=290)将液态降水记为类别 1。第 4 次有两条无法确认的降水类别和一条缺云量，保留 9999 缺测码，由求解器处理。逐时标记见各场的 `surface_flags`。沿用 PMCH 不计干湿沉降的控制设置。站点当前天气和整点记录对小时条件的代表性有限。
4. 原始[浓度实测](https://github.com/noaa-oar-arl/hysplit_gmm/tree/4af3981b9f910278817c25b7316f026d71a04d69/Data)和 [AWRF 逐小时字段](../captex_surface.csv)按既有摘要核对。沿用[上轮方案](../captex7/README.md)，仅改变 FFO 的风矢量和气温，其余站点和协变量保持一致。每组独立运行 CALMET 和 CALPUFF，检查气象文件实际读取、小时、浓度单位和受体序号。按每个完整窗口计算模拟小时均值，保留实测零值，所有窗等权。未用两场浓度选择算法。受体集中于部分区域，三组均沿用原 20 km 格距、静态地表和两项 CALMET BIAS 调整。使用了事后探空，适用范围限于历史回算。

## Windows 复现

按[上轮说明](../captex7/README.md)准备原生程序和控制模板 REF、DATEM 观测及网格 INPUTS、原资料 CACHE。将上述 72425 的 ZIP 放入 EXTRA，使用新目录运行。额外探空按 5 个原始剖面逐条核对摘要，以便 NOAA 追加后续年份后仍能复现。脚本串行运行三组。

~~~text
python tools/downstream/captex8_native.py 2 REF INPUTS CACHE RUN/two PROOF/release2
python tools/downstream/captex8_native.py 4 REF INPUTS CACHE RUN/four PROOF/release4 --supplemental EXTRA
python -m pytest -q tests/test_captex8_native.py tests/test_captex7_native.py
~~~

另用新目录重跑两场，逐个文件比对全部三组输入记录、逐窗浓度和含控制参数、气象场及浓度文件摘要的 `audit.json`。最后一条命令仅检验存档，无需安装原生程序。

## 四次释放的峰值和到达时间

将第 1、3 次的[逐窗对照](../captex7/README.md)与本次合并复核。以各受体同一时长窗口的最大平均浓度表示窗口峰值，同值取最早窗。峰时以起始时刻比较，分辨率为 3 或 6 小时。仅统计首日有至少两个不重叠窗口且实测有正值的受体，模型全零计为漏报。只有三种模拟都检出时才比较峰时，避免把漏报记为零误差。

| 释放 | 可比受体 | 三组均检出 | 复核方案漏报 | 峰时 MAE，原网格 / 等权 / 复核（小时） |
|---|---:|---:|---:|---|
| 1 | 23 | 8 | 15 | 4.125 / 4.125 / 4.125 |
| 2 | 17 | 9 | 7 | 2.000 / 1.667 / 2.000 |
| 3 | 14 | 6 | 8 | 6.000 / 6.000 / 6.000 |
| 4 | 27 | 9 | 15 | 2.333 / 5.000 / 2.333 |

[逐受体明细](timing.csv)涵盖 232 个受体与释放的组合，81 个可以检验峰值，32 个满足共同峰时条件。同一受体跨释放不能相加为独立站。复核方案相对原网格的浓度 RMSE 三次下降、一次升高，相对等权仅第 2 次下降。四次相对原网格的峰时 MAE 均持平。首日截断与漏报使这些窗口不足以说明完整羽流的到达时刻更准。

![全部窗口的误差差值分布以及改善、退化受体的同轴过程](paired.png)

图左为复核后绝对误差减对照误差，负值较好。图右在至少三个窗口且有实测正值的受体中，分别取相对原网格改善和退化组内最接近中位差的例子。实测缺口不连线。运行 `python tools/downstream/captex8_timing.py OUTPUT` 可用仓库内的逐窗资料重建[事件指标](events.csv)、峰时和图。

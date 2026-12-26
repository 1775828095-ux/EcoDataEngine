# HUC06 真实工程与 NC-144 独立井核对

**1 个原生稳态模型，1 口独立井，0 组真实传导系数融合对照。** [上轮](../groundwater/README.md)已核对 USGS 模拟结果。此次取原 7 口明确为单一非承压含水层的候选，按同一高程基准、1985 年前已成井、井深与单层范围初筛。4 口为 NGVD29，Hm:O-015 井深大于层厚且缺筛管佐证，AEDC-177 于 1991 年成井。NC-144 通过档案复查。初筛时曾查看各井稀疏现场记录和基线，以下是回顾性核查，不能当作新方法的盲测。

## 实际结果

[对照表](paired.csv)给出原生水头 644.3153 m、同期实测平均水头 645.2135 m。模拟减实测 −0.8982 m，单井 RMSE 为 0.8982 m。水平分辨率 250 m，站点地面较网格顶面高约 2.70 m。保留两者原始高程，未用模型高程替换测站地面。原工程使用 MODFLOW 6.8.2 重新求解并正常退出，累计量和流率的水量收支相对差均报告 −0.00%，仅表示显示精度。对照[复跑记录](baseline.json)和[后续独立评价](verification.json)中的水头文件摘要可核实两步来自同一次执行。

![NC-144 实测月均水头及稳态模拟值](nc144.png)

实线为审核通过的观测月均值，绿线为全期有效日平均，虚线为唯一的稳态模型结果。不能按月或按天当成多个模拟过程。

## 为什么这口井可以比较

- [USGS 工程](https://doi.org/10.5066/P91LFFN1)的 zell2020_wrr.xml 明列 NAVD88。元数据高程单位记英尺，实际模型 DIS 和 usgs.model.reference 均声明米。对 [NC-144 站](https://waterdata.usgs.gov/monitoring-location/USGS-351808082374302/)使用现测地面高程 2147.5 ft NAVD88。观测为 72019 地面以下英尺深度，不是测管顶以下深度。按（地面高程减日均埋深）× 0.3048 得到米制水头。
- [USGS 井档 PDF 第 40 页](https://pubs.usgs.gov/of/1992/0057/report.pdf#page=40)明确井号和浅层非承压片麻岩风化壳，开孔段地面以下 15–58 ft。旧资料采用 NGVD29，仅用其构造记录。筛段 636.880–649.986 m 落在模型 630.862–651.862 m 之间。按 WGS84 投影到原网格，零起点行列 909、2226，属活动单元。
- 已查 75 份校准井表、75 份 PEST 控制文件及 75 份残差清单，无该井号，本分区同格也无输入校准点。这里的独立性仅指未列入所发布的模型校准清单。
- 原现场测量只覆盖 18 年。改查 [USGS 日值](https://api.waterdata.usgs.gov/ogcapi/v0/collections/daily)，只取已审核的 00003 日平均，11,222 条剔除 4 条估计值，11,218 日有效，覆盖 31 年及 372 个月，最少年份有 326 日，未插补。按原研究 1985–2015 年整年范围计算。因 FGDC 结束日期另记 2015-01-01，同时按该日截止重算偏差为 −0.8969 m，未据误差改选窗口。

## 仍缺的资料

[GLHYMPS v1](https://doi.org/10.5683/SP2/DLGXYO) 此处为 USA_NC770，按[原论文表 1](https://doi.org/10.1002/2014GL059856)的渗透率、标准差和孔隙度匹配区域结晶岩类别，按原公式换算约 0.00673 m/d。它不能单独证明局部风化壳与[原模型有效传导系数](https://doi.org/10.1029/2019WR026724)的层位和尺度相同，未改写任何网格。后续须有同层试验或独立有效参数场，再做固定融合与平台交付比较。

## 复现

复用[原始资料及 Python 环境](../groundwater/README.md)。DATA 为上轮 round2/mf6，WORK 为新建 round4-mf6，OUT 为新建输出目录。原始资料和逐日记录不入库。水文 API 会修订，核对 verification.json 中的来源和校验值。

```text
python tools/downstream/mf6_usgs_baseline.py DATA WORK/baseline PATH_TO_MF6
python tools/downstream/mf6_independent_well.py DATA WORK OUT/verification.json --fetch
python tools/downstream/mf6_well_plot.py WORK OUT
python -m pytest -q tests/test_downstream_mf6.py tests/test_downstream_mf6_independent_well.py
```

baseline.json 为 WORK/baseline/audit.json 原样副本。未调用 DeepSeek。

# MODFLOW 6 井试验与网格传导系数核对

**取得 10 口井的现场试验值，2 口通过名义井位的含水层和筛段核对，1 口可定位至唯一网格，0 口具备 250 m 单元等效水平传导系数证据。** 本轮只运行了真实基线，没有据此改写模型参数，也没有增加独立评价井。

## 从试验井到单元

[北卡罗来纳州 Bent Creek 研究站报告表 6](https://www.ncwater.org/Reports_and_Publications/GWMS_Reports/Quality/Hydrogeology_and_Water_Quality_at_Bent_Creek_Research_Station%2C_Buncombe_County%2C_North_Carolina%2C_2002_-_2009.pdf#page=47)给出 5 口风化壳井和 5 口过渡带井的注水或抽水瞬变试验（slug test）结果。依据表内逐井值及[州环境质量部门井构造表](https://www.deq.nc.gov/documents/files/rep/wc-bent-creek/download)整理[输入表](bent.csv)，不取概括性段落的分组平均值。过渡带井保留作排除对照。井号在州表为 BC，在联邦档案为 MW，使用站名、编号、井深及位置交叉匹配。

1. [USGS 站点目录](https://api.waterdata.usgs.gov/ogcapi/v0/collections/monitoring-locations/items?f=json&limit=1000&bbox=-82.65,35.47,-82.63,35.5)中核对 10 口井，原始水平基准为 NAD83。使用地理服务返回的经纬度投影至 HUC06，两个来源的井位差距须不超过 32 m，约为一秒纬度的量级。根据站点标注的经纬度各 ±1 秒，本次以对角线长度约 40 m 作为水平误差包络，触及格边则记录归属不确定。
2. 州表地面高程仅标英尺和平均海平面，不能当作 NAVD88。使用 USGS 的 NGVD29 地面高程，经[NOAA NCAT](https://geodesy.noaa.gov/web_services/ncat/)逐井转至 NAVD88。转换请求用相同的 NAD83(2011) 水平输入和输出，仅取垂直转换。按地面以下筛段深度换算高程，核对名义井位整个筛段是否落在活动模型层内。计算时计入 USGS 地面高程精度和转换标准差之和，不代表完整测量误差的置信界。
3. 逐井核对与 [NC-144](../mf64/README.md) 相同的风化壳材料和 USGS 代码 100RGLT。传导系数由英尺/日乘 0.3048 得米/日。即使井位和层位符合，也必须单独核对试验值代表网格尺度水平传导的依据。

| 井号 | K（m/d） | 核对结果 |
|---|---:|---|
| BC-2S | 0.9144 | 名义筛段通过，距单元边界 17.25 m，小于定位误差包络。 |
| BC-3S | 0.1524 | 名义筛段和单元归属通过。缺网格尺度等效性依据。 |
| BC-4S | 0.6096 | 筛底仅高于层底约 0.016 m，小于高程核对余量 0.059 m。 |
| BC-5S | 0.6096 | 筛段低于该格模型层底。 |
| BC-7S | 0.0610 | 井表写浅层风化壳，USGS 代码为 110SPRL。未认定与 100RGLT 等同。 |

其余 5 口属于过渡带。BC-2S 和 BC-3S 距 NC-144 分别约 19.86 km 和 19.95 km，没有把井旁的局部试验值转用到评价井。详见[逐井坐标、筛段、排除原因及来源](verification.json)。本次仅筛查 HUC06，无法据此认定所有区域都缺目标数据。

## 复用入口

[screen_k](../../../../../src/ecodata/mf67_conductivity.py) 接收同一层的二维活动格、顶底面、原 K 数组以及 WGS84 井表。字段和单位示例见 [测试](../../../../../tests/test_mf67_bent.py)。对多层模型须逐层调用。未补齐依据时返回 `no_verified_auxiliary` 和逐井原因。合格记录返回 `ready_for_review` 和候选格，供后续算法试跑。该函数只检查外部等效性审查记录与当前单元、尺度、方向和数值的绑定，不能替代对证明资料的专业审核，不自动触发交付。

## 复跑

使用[原始工程](https://doi.org/10.5066/P91LFFN1)与 MODFLOW 6.8.2 重建并运行，1,695,168 个活动格。[水头与水量收支文件摘要](baseline.json)和[前次](../mf66/baseline.json)相同。沿用先前 11,218 个合格日均值形成的一个稳态水头，NC-144 实测 645.21353 m，模拟 644.31529 m，单井 RMSE 0.89824 m。没有把多个日期计为多次独立求解。

按[原始资料说明](../groundwater/README.md)准备 DATA 和 EXE。指定独立的 WORK 与 OUT 目录。NCAT 响应带查询编号，重取时比较站点、基准及高程，响应摘要可能改变。

~~~text
python tools/downstream/mf6_usgs_baseline.py DATA WORK/base EXE
python tools/downstream/mf67_bent.py WORK OUT --fetch
python -m pytest -q tests/test_mf67_bent.py
~~~

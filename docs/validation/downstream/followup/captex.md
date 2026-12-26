# CALPUFF 前置核查 · NOAA CAPTEX

**6 次示踪释放的受体时空覆盖及近地面气象核验完成。CALMET、CALPUFF、CALPOST 联合求解 0 次。** 未计算浓度误差或到达时间，不能把气象文件的读取成功算作下游精度证据。

## 核对范围

| 检查内容 | 结果 |
|---|---|
| [释放与受体](captex.csv) | 1983 年编号 1、2、3、4、5、7。原始 2,154 条，第 7 次有 21 条重复。保留 2,133 个站点时间窗，含 341 个 3 小时窗和 1,792 个 6 小时窗。真实零值保留 |
| 小时索引 | 每次的释放时段和所有唯一受体时间窗两端都有对应的气象时次。共 493 个逐小时索引。每小时含 1 个索引记录和 624 个数据记录，网格 217 × 226，共 44 层（含地面） |
| [地面数值](captex_surface.csv) | 逐小时解码 PRSS、T02M、U10M、V10M。共 1,972 个字段记录、96,710,824 个数值。逐个核对时间、层位、字段、记录长度和旋转校验和，逐小时保存内容摘要及数值范围 |
| [首层样本](captex_sample.csv) | 每次另取释放开始所在 UTC 整点的前 37 个记录，核对文件索引、全部 22 个地面字段和首个高空层 14 个字段。与分段取回的地面数据逐字节相同。不是所有高空层、全时段的解码 |

地面字段的原始解码范围为 PRSS 858.43 至 1,039.05，T02M 259.80 至 308.47，U10M −13.68 至 17.65，V10M −16.86 至 14.24。本表仅做档案完整性核对，未完成风向旋转或单位认证。

## 释放点和受体是否在气象网格内

[逐次位置核对](captex_geometry.csv)显示，6 次释放、各次合计 382 个受体站次和 2,133 个不重复观测时间窗均位于网格内。按到最外侧有效格点线的行列间隔计算，释放点至少留出 52.24 格，受体至少留出 55.18 格。同一站点可参与多次释放，382 不能作独立站数。

仅对上述 AWRF 文件采用双标准纬线 33°、45°，中央经线 80°W，10 km 网格，球半径 6,370 km。以 ARL 同步点 (108.5, 113) 对应 43.5°N、77.58°W。依据 [ARL 索引定义](https://www.ready.noaa.gov/hysplitusersguide/S141.htm)、[WPS 投影实现](https://github.com/wrf-model/WPS/blob/master/geogrid/src/module_map_utils.F)和[球半径](https://github.com/wrf-model/WPS/blob/master/geogrid/src/constants_module.F)建立待核对的投影。通用 ARL 规范把第 12 项标为保留字段，不能对其他文件直接套用这一解释。

从每次释放所在整点的原文件取出 MSFT、MSFU、MSFV 比例因子。核实标量末行末列重复、U 末行重复、V 末列重复后，分别按 216 × 225、217 × 225、216 × 226 计算。U 向西错半格，V 向南错半格。与解码值相比，三个场的最大绝对差均小于 0.000008。此项只核查几何一致性，尚未认证风矢量或运行扩散模型。

## 为什么不能直接写入 CALMET

以第 1 次释放为例，U10M 最大值为 9.78，第一高空层 UWND 解码最大值为 877,677.62。时间、字段和校验和都匹配。文件还含 MUU0、MUV0 等质量相关字段。[NOAA 对 WRF 质量耦合风的说明](https://hysplit2.arl.noaa.gov/documents/Tutorial/html/parm_disp.html)指出此类场涉及质量与速度的组合。仅凭字段名将其直接写成米每秒会产生明显错误。本轮保留原字段，未用猜测的系数换算。

尚需针对这套 AWRF 文件确认质量耦合、交错网格、垂直坐标和风向定义，并以可信解码结果核对。随后配齐 CALMET 所需地形与土地利用数据，核对浓度单位、释放和积分时段，先跑单源基线，再比较固定和实际交付。现阶段没有可用于评分的原生浓度场。

## 数据与复现

释放位置、时间和质量来自 [NOAA CAPTEX 报告表 1](https://www.ready.noaa.gov/documents/Tutorial/captex/arl-142.pdf)。受体资料固定在 [NOAA 数据版本](https://github.com/noaa-oar-arl/hysplit_gmm/tree/4af3981b9f910278817c25b7316f026d71a04d69/Data)，气象来自 [READY DATEM 档案](https://www.ready.noaa.gov/data/archives/datem/)。按 [ARL 格式文档](https://www.ready.noaa.gov/hysplitusersguide/S141.htm)读取索引、差分和校验和。按释放编号、站号、开始时间和时长去重，同站位置或重复值冲突即停。

```text
python tools/downstream/captex_inputs.py CACHE captex.csv
python tools/downstream/captex_surface.py CACHE captex_surface.csv
python tools/downstream/captex_sample.py CACHE captex_sample.csv
python tools/downstream/captex_geometry.py CACHE docs/validation/downstream/followup captex_geometry.csv
```

依次运行，四个输出文件需为新路径。脚本按 HTTP Range 请求对应记录，原始文件片段留在 D 盘 collab-followup/round2/datem。将 CAPTEX_LOCAL 指向 CACHE 后运行 tests/test_downstream_captex.py，可离线复核索引、逐时地面数据及高空样本。

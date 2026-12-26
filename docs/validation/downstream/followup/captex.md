# CALPUFF 前置核查 · NOAA CAPTEX

**6 次示踪释放的受体时间窗口及近地面气象核验完成。CALMET、CALPUFF、CALPOST 联合求解 0 次。** 未计算浓度误差或到达时间，不能把气象文件的读取成功算作下游精度证据。

## 核对范围

| 检查内容 | 结果 |
|---|---|
| [释放与受体](captex.csv) | 1983 年编号 1、2、3、4、5、7。原始 2,154 条，第 7 次有 21 条重复。保留 2,133 个站点时间窗，含 341 个 3 小时窗和 1,792 个 6 小时窗。真实零值保留 |
| 小时索引 | 每次的释放时段和所有唯一受体时间窗两端都有对应的气象时次。共 493 个逐小时索引。每小时含 1 个索引记录和 624 个数据记录，网格 217 × 226，共 44 层（含地面） |
| [地面数值](captex_surface.csv) | 逐小时解码 PRSS、T02M、U10M、V10M。共 1,972 个字段记录、96,710,824 个数值。逐个核对时间、层位、字段、记录长度和旋转校验和，逐小时保存内容摘要及数值范围 |
| [首层样本](captex_sample.csv) | 每次另取释放开始所在 UTC 整点的前 37 个记录，核对文件索引、全部 22 个地面字段和首个高空层 14 个字段。与分段取回的地面数据逐字节相同。不是所有高空层、全时段的解码 |

地面字段的原始解码范围为 PRSS 858.43 至 1,039.05，T02M 259.80 至 308.47，U10M −13.68 至 17.65，V10M −16.86 至 14.24。本表仅做档案完整性核对，未完成风向旋转或单位认证。

## 为什么不能直接写入 CALMET

以第 1 次释放为例，U10M 最大值为 9.78，第一高空层 UWND 解码最大值为 877,677.62。时间、字段和校验和都匹配。文件还含 MUU0、MUV0 等质量相关字段。[NOAA 对 WRF 质量耦合风的说明](https://hysplit2.arl.noaa.gov/documents/Tutorial/html/parm_disp.html)指出此类场涉及质量与速度的组合。仅凭字段名将其直接写成米每秒会产生明显错误。本轮保留原字段，未用猜测的系数换算。

尚需针对这套 AWRF 文件确认质量耦合、交错网格、垂直坐标和风向定义，并以可信解码结果核对。随后配齐 CALMET 所需地形与土地利用数据，检查真实受体空间覆盖，核对浓度单位、释放和积分时段，先跑单源基线，再比较固定和实际交付。现阶段没有可用于评分的原生浓度场。

## 数据与复现

释放位置、时间和质量来自 [NOAA CAPTEX 报告表 1](https://www.ready.noaa.gov/documents/Tutorial/captex/arl-142.pdf)。受体资料固定在 [NOAA 数据版本](https://github.com/noaa-oar-arl/hysplit_gmm/tree/4af3981b9f910278817c25b7316f026d71a04d69/Data)，气象来自 [READY DATEM 档案](https://www.ready.noaa.gov/data/archives/datem/)。按 [ARL 格式文档](https://www.ready.noaa.gov/hysplitusersguide/S141.htm)读取索引、差分和校验和。按释放编号、站号、开始时间和时长去重，同站位置或重复值冲突即停。

```text
python tools/downstream/captex_inputs.py CACHE captex.csv
python tools/downstream/captex_surface.py CACHE captex_surface.csv
python tools/downstream/captex_sample.py CACHE captex_sample.csv
```

依次运行，三个输出文件需为新路径。脚本按 HTTP Range 请求对应记录，原始文件片段留在 D 盘 collab-followup/round2/datem。将 CAPTEX_LOCAL 指向 CACHE 后运行 tests/test_downstream_captex.py，可离线复核索引、逐时地面数据及高空样本。

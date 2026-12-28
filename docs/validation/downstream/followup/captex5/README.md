# CAPTEX 1 实际释放的单柱原生对照

1983-09-18 17:00 至 20:00 UTC，Dayton 地区释放 208 kg PMCH。使用 [NOAA 原始报告的释放参数](https://www.ready.noaa.gov/documents/Tutorial/captex/arl-142.pdf) 和 [DATEM 站点记录](https://github.com/noaa-oar-arl/hysplit_gmm/blob/4af3981b9f910278817c25b7316f026d71a04d69/Data/captex1.txt)，在 CALPUFF 5.8.5 的原生 ISC 单柱模式下，从释放开始算到 19 日 06:00 UTC。62 个受体、806 个站时，覆盖 110 个完整的 3 或 6 小时采样窗。**这是早期输送诊断，仅含一场释放，未完成全域 CALMET 联算。**

## 结果与实际交付

| 输入 | PMCH RMSE，pg/m³ | MAE，pg/m³ | 实测非零的 22 个窗口中模型亦非零 |
|---|---:|---:|---:|
| [原网格](grid/run.json) | 8091.2434 | 1854.8007 | 6 |
| [等权融合风矢量与气温](blend/run.json) | 4219.6019 | 908.9303 | 4 |
| [平台分字段复核后重新求解](reviewed/run.json) | 8091.2434 | 1854.8007 | 6 |

固定对照的平均误差降低，同时漏掉更多非零观测。原方案已知浓度后才增加等权实验，没有调权或据此选择交付，属于探索性结果。按[复核记录](review.json)，气温通过，东西风与南北风均未获得稳定选型收益。风矢量整体保留网格值，气温用等权融合。第三组重新生成气象输入并独立启动求解器，三组控制文件相同、气象文件摘要各异。第三组的 CPUF.CON 与原网格逐字节相同。此次惰性示踪、无化学和沉降、无热抬升的体积源配置下，改动温度未改变输出浓度。

## 逐步核验

1. **气象与位置。** 从 [NOAA AWRF](https://www.ready.noaa.gov/data/archives/datem/captex1/) 连续读取 14 个 UTC 整点的地面和前 10 层，每帧前 8,001,996 字节，对照历史索引，逐记录核对时间、层、变量和旋转校验和。源坐标 39.80°N、84.05°W，最近格点 39.8423°N、84.0099°W，SHGT 约 266.82 m。受体位置使用各自格点的地表高程。采用以源点为中心的 WGS84 Lambert 投影。网格 U10M、V10M 经投影收敛角旋转到地理东和北。
2. **站点。** [FFO 745700-13840](https://www.ncei.noaa.gov/pub/data/noaa/1983/745700-13840-1983.gz) 在 39.833°N、84.050°W，海拔 251 m。按 [ISD 说明](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf) 核验位置及质控码，温度原始整数除以 10 再加 273.15 转 K。气象来向转为东、北分量，风速为零且标记 C 的 999 风向按零矢量处理。固定对照对站点与网格的两个风分量、气温分别取均值，混合层高度与辐射保持原网格。近地面风按名义 10 m 使用，站点实际仪器高度和暴露条件尚未独立核验。
3. **平台原复核。** [DAY 724290-93815](https://www.ncei.noaa.gov/pub/data/noaa/1983/724290-93815-1983.gz) 在 39.900°N、84.200°W，海拔 303 m，未输入融合。用其作为邻近站参照，前 7 个时刻选型、后 7 个确认，使用平台 blend_fields、ResultQualityGate、BlockedSearchValidation、BlockedReference 和 blocked_confirmation.review 原规则。三个字段均通过质量检查。气温分块目标值从 0.6112 降为 0.4638 K，确认期从 1.5914 降为 0.9762 K。DAY 与源点不同址；时间邻接，同化资料是否重合未知。两段未共享整点标签，但用于求解的小时均值共用相邻端点。未以示踪浓度作为气象选型依据。此处直接调用平台算法及验收模块，未经过桌面界面或动态寻优。
4. **求解输入与回显。** 相邻整点的矢量、温度、HPBL 和辐射取均值，作为时段近似，按 [CALPUFF 手册表 4-8](https://www.calpuff.org/calpuff/download/CALPUFF_UsersGuide.pdf) 写入流向和结束小时 1–24。稳定度按 [MMIF 表 2-2](https://gaftp.epa.gov/Air/aqmg/SCRAM/conferences/2023_13th_Conference_On_Air_Quality_Modeling/Review_Material/MMIF_4.1_UsersGuide.pdf) 适用风速档估计。本例小时风速均不低于 2.5 m/s，夜间无需用未知温差分级。开启原生 LDEBUG 复跑，[39 条回显](trace.csv)的 TEMPSS 误差均小于 0.0001 K，U、V 按 D 类幂律折算到单层中点后核对。19 日 03–04 UTC 两端站点均静风，等权融合保持网格流向，风速减半。复核组保留原风速，温度从 298.7 K 变为 297.6 K，程序回显 297.600006 K。每个调试运行与相应正式运行的浓度相同，二进制仅有回显的两个调试控制参数不同。
5. **浓度与限制。** 按 [DATEM §2.3](https://www.arl.noaa.gov/wp_arl/wp-content/uploads/documents/datem/datem.pdf) 使用已扣背景的 pg/m³，模型打印的 ng/m³ 乘 1000 后按实际窗口取平均，保留零值。在各自 paired.csv 中列出配对。简化为有效高度 10 m、初始水平与垂直扩散尺度各 1 m 的体积源。地表参数沿用农村设置，未引入逐格土地利用。单柱随时间变化，水平上均匀，长距离输送偏差较大。

[近地层诊断](grid/profiles.csv)单独记录源点 140 个层时。假设 PRES 与 PPRE 是基态和扰动气压、SPHU 为水汽混合比，用虚温测高和干空气柱质量积分交叉检查，层心估计最大相差 4.573 m。两者共用温湿资料，不能取代原始位势高度。高空风仍按[上轮方法](../captex4/README.md)估算，时均通量的确切统计窗未核实，未输入此次单柱模型。不能外推到余下释放或宣称全面提升。

## 浓度峰值出现在哪个采样窗

按[逐站对照](peak_windows.csv)与[计数汇总](peak_summary.json)，62 个受体中 30 个只有一个完整实测窗，不能判断峰时。余下 32 个受体中，8 个各有 4 个连续的 3 小时窗，24 个各有 2 个连续的 6 小时窗。实测全零 22 站，并列正峰 1 站，唯一正峰 9 站。三组模拟各有 28 站全零、4 站有唯一正峰。站点并不完全重合，320 站实测并列，310 站实测全零。

仅 **314、316、318** 三站的实测和三组模拟均有唯一正峰。三站实测最大平均浓度均出现在 9 月 18 日 21:00 至 19 日 00:00 UTC，三组模型的最大值均出现在 19 日 03:00 至 06:00 UTC。按采样窗中心相减，三个方案的峰值窗均晚 **6 小时**。固定融合降低了浓度 RMSE，未缩小此项时间偏差。

比较单位为原始的 3 或 6 小时平均窗，不插值推断小时峰时。只比较各站连续、等长、完整且三组实测键值一致的窗口。缺窗不填零，窗口之间有空档或长度混合时不计时差。首个有效采样时刻为 18 日 18:00 UTC，早于此时和截断后的过程未知。所有可比站的模拟峰都在最后一个窗口，**没有可用于确认全过程峰时的内部峰对**。此项复用现有三组浓度记录，没有新增释放实验。

## 在 Windows 复现

先按[上一轮准备步骤](../captex4/README.md)取得 DATEM 索引及观测目录 CACHE、经校验的 EPA 原生程序目录 REF。MET 为气象缓存，RUN、DEBUG 和 OUT 为全新目录。运行命令时将占位名称换为对应路径。仓库仅保存小型证据。

~~~text
python tools/downstream/captex5_compare.py CACHE MET REF RUN OUT
python tools/downstream/captex5_review.py CACHE MET REF RUN OUT
python tools/downstream/captex5_trace.py RUN DEBUG OUT
python tools/downstream/captex5_peaks.py OUT
python -m pytest tests/test_captex5_native.py tests/test_captex5_peaks.py -q
~~~

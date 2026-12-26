# CAPTEX 1 原生 CALMET → CALPUFF 联算

本轮从 1983 年的实测探空、地面报告及公开地表资料构建三维气象场。三组独立运行 CALMET 和 CALPUFF 5.8.5，均算至 9 月 19 日 06 UTC。**固定融合降低 RMSE，却提高 MAE；按平台原规则交付的方案两项误差均略增。** 这是同一次示踪释放的回算，未新增独立释放。

| 仅改变 FFO 后 13 小时的风和气温 | PMCH RMSE（pg/m³） | MAE（pg/m³） | 实测非零且模拟非零 |
|---|---:|---:|---:|
| [基准，使用网格值](grid/paired.csv) | 9150.918 | 1506.383 | 9/22 |
| [固定对照，等权融合风矢量和气温](blend/paired.csv) | 8608.407 | 1540.375 | 9/22 |
| [原复核后，保留网格风、等权融合气温](reviewed/paired.csv) | 9154.660 | 1506.873 | 9/22 |

三组使用相同的 62 个受体和 110 个完整的 3 或 6 小时采样窗。每组模型有 11 个非零窗，其中 2 个对应实测零值。沿用[上轮已锁定的风温处理](../captex5/review.json)，不根据浓度重新选择。DAY 站未写入气象场。三组仍共用其他站点及高空观测，基准仅指 FFO 指定变量，整场都含实测信息。固定对照在上轮已查看部分浓度结果后增加，本轮继续作探索性对照。

## 高空、地表与时序核对

1. [NOAA IGRA](https://www.ncei.noaa.gov/pub/data/igra/data/data-por/) 提供 USM00074570、USM00072520、USM00072528 的探空。按[格式](https://www.ncei.noaa.gov/pub/data/igra/data/igra2-data-format.txt)读取 9 月 18、19 日各 00 和 12 UTC 的气压、位势高度、气温、风向和风速，12 个剖面共 185 层。剔除缺项，核验垂直次序及 500 hPa 覆盖。使用了事后探空，只支持回算。
2. [NOAA ISD](https://www.ncei.noaa.gov/pub/data/noaa/1983/) 五站 FFO、CVG、CMH、PIT、BUF 从 18 日 05 UTC 到 19 日 06 UTC 共 26 个整点。三组共同使用前 13 个整点，后 13 个整点仅在 FFO 替换风与气温。按小时结束时间对齐，将 ISC 去向转为来向，气温保持 K。FFO 站压由海平面气压和 251 m 海拔估算，其他站取 MA1。相对湿度、站压等协变量固定。仅以地面瞬时报告近似时段条件，未核验各站实际风仪高度。
3. [WPS 静态地表](https://www2.mmm.ucar.edu/wrf/src/wps_files/) 使用 10 角分高程及 USGS 土地利用占比，按网格中心取样，以占比最大类映射为城镇、农地、林地或水体。沿用模板文件名 GEO1KM.DAT，实际为 **20 km 格距**，70 × 50 格、10 层，Lambert 投影中心为释放点。非 1983 年同期地表，沿海和湖泊统一简化为水体，站点集中于西部，东部外推不确定。CALMET 报两条 BIAS 重设警告。按 IEXTRP=-1，底层不用高空站，上层不外推地面风，三组一致。
4. 18 日 17 UTC 起 3 小时共释放 208 kg PMCH，沿用[原体积源设定和 DATEM 实测](../captex5/README.md)。CALPUFF 从释放起算 13 小时，以 METFM=1 读取各自新生成的 CMET.DAT。[摘要及输入指纹](receipt.json)可核对控制文件、气象场和浓度文件。两次全新目录联算逐组对照，气象场与浓度文件摘要一致。各方案之间气象场和浓度文件均不相同。

## 峰值到达与时间限制

[逐站峰值窗](peak_windows.csv)和[统计](peak_summary.json)沿用原判据。30 站只有一个完整采样窗，另 32 站中实测全零 22 站、并列正峰 1 站、唯一正峰 9 站。仅 5 站在实测和三组模型下均有唯一正峰。314、316、318 站实测峰值窗为 18 日 21 至 24 UTC，三组模型均迟一个 3 小时窗。452 和 454 站双方峰值窗都在最后一窗，存在截断。按窗中心计算，五站平均迟 1.8 小时，仅看内部峰的三站均迟 3 小时。未推断逐小时到达时刻，也不能据此确认全过程峰值。

## Windows 复现

按[准备步骤](../captex4/README.md)取得原生程序与模板目录 REF、DATEM 观测目录 INPUTS。将 receipt.json 中 archive_sha256 所列 10 个文件从以上三个数据源按原文件名下载至 CACHE。IGRA 历史包可能随更新改变，必要时核对本目录 U*.txt 和各组 SURF.txt 的转换内容。文本证据去掉了第 4 行 NONE 后的四个填充空格，按原格式补齐并使用 CRLF 后可核对摘要。RUN 与 PROOF 须指定新目录。

~~~text
python tools/downstream/captex6_native.py REF INPUTS CACHE docs/validation/downstream/followup/captex5 RUN PROOF
python -m pytest tests/test_captex6_native.py tests/test_captex5_native.py tests/test_captex5_peaks.py -q
~~~

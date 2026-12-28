# 小规模真实空气质量工程案例

本目录是真实公开数据的小区域子集，非 PM2.5 合成示例。位置为美国洛杉矶附近；大气数据时间为 2024-01-01 至 2024-01-02 UTC。无需再次联网即可运行。

## 如何操作

1. 双击本目录的 **运行工程测试.bat**。使用现有项目 Python 环境，不安装新依赖、不运行环境模型。
2. 正常结束时出现 `DONE`。打开 `output/model_input.nc` 查看最终标准化数据。
3. `output/engineering_report.json` 是识别、处理方案、匹配与质量报告；`output/input_analysis.json` 是四份输入的识别结果。
4. `output/fused_pm25.nc` 是未经非负修正的原始融合场，保留 `background_value` 和 `residual_correction`，供检查，不应直接用作物理合格输入。
5. 完整说明见项目 `docs/engineering_case_test.md`。

重新运行只读取本地数据。首次重新下载时才使用项目根目录命令：

```powershell
.\.venv\Scripts\python.exe examples/run_engineering_case_air_quality.py --download
```

下载有单文件 5 MiB、原始来源档案总量 30 MiB 上限。已交付原始来源约 8.47 MiB，整个案例约 9 MB；不下载全球场或整块高分辨率 DEM。

## 输入文件与来源

| 文件 | 真实内容 | 作用 |
|---|---|---|
| observation/pm25_station.csv | AirNow 两个站点、16条观测 | PM2.5 残差校正 |
| meteorology/era5_sample.nc | **NASA GEOS-CF，不是 ERA5**；48个小时平均时段、4×5子采样网格 | temperature、wind、humidity 与风分量 |
| terrain/dem.tif | USGS 3DEP 裸地高程，128×128，EPSG:3857 | 地形重投影及重采样 |
| background/pm25_background.nc | NASA GEOS-CF PM25_RH35_GCC，8个小时平均时段、3×3网格 | PM2.5 背景场 |

`era5_sample.nc` 仅沿用任务指定文件名；文件属性、来源记录及文档均明确其为 GEOS-CF，不可当作 ERA5 数据引用。GEOS 下载使用服务端 OPeNDAP 子集，经 ASCII 数值传输后写成 NetCDF；原始响应、字段映射及来源保留，不是直接下载全球 NetCDF 后裁剪。

官方来源：

- [AirNow 小时数据说明](https://files.airnowtech.org/airnow/docs/HourlyDataFactSheet.pdf)。站点与观测的逐文件 URL 见 `source_manifest.json`。
- [NASA GEOS-CF 数据入口](https://gmao.gsfc.nasa.gov/gmao-products/geos-cf/data-access_geos-cf/)及[文件规范](https://gmao.gsfc.nasa.gov/pubs/docs/Knowland1446.pdf)。
- [USGS 3DEP 官方服务](https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer)、[高程产品规范](https://pubs.usgs.gov/tm/11b9/tm11B9.pdf)。请求关闭 Hillshade，保留浮点高程，而非渲染图片。

`_sources/` 保留原始公开响应；`source_manifest.json` 记录下载 URL、字节数、SHA256。请勿把它当作废文件删除，否则将失去追溯与复查依据。

## CSV 字段

- station_id：保留前导零的字符串站号；station_name：官方站名。
- latitude、longitude：官方站点位置，WGS84；crs：EPSG:4326。
- time：UTC 小时平均时段中心。time_start、time_end：真实测量起止时间。原始 AirNow 文件的时间是时段开始，不是中心。
- PM25：观测浓度；unit：ug/m3（来源 UG/M3 的等价写法）。
- qc_flag=VALID：来自 AirNow 已发布有效小时记录；source_quality=preliminary：仍为初步数据，不能解释为监管级最终审核。
- agency、source_file：数据机构及原始文件名。

## 必须了解的限制

- 背景及最终输入只取两天中每隔6小时的一个真实小时平均时段，共8段，**不是连续48小时驱动文件**。`time_bnds` 明确保留每段1小时的测量窗口。
- 气象网格0.5°来自原生0.25°场的隔点子采样，非0.5°面积平均；再通过已有双线性重网格对齐。目标0.25°不是固定公里尺度。
- humidity 来自模型近地面层72，非明确的2米相对湿度；wind 是小时平均10米风向量的模，不是风速的小时平均。
- 当前 DEM 是静态现行镶嵌产品，不宣称与2024年同期采集。USGS 会调整范围以维持投影像元比例，处理使用实际 transform。
- 背景 PM2.5 的 RH35 条件与站点测量条件不完全相同，尚未做经验证的湿度条件修正。
- 简单残差融合产生30/72个负浓度像元。最终候选输入显式截为0，并提供 `PM25_bound_flag`；原融合场保留。**这不是精度提升证据，不能据此直接用于正式模型计算。**
- 没有独立真值，不报告虚假的 MAE/RMSE。
- 输出为自定义五变量科学数据预处理案例，不是已验证 CMAQ、WRF-Chem 或其他模型的原生输入。网页目前不能一键完成四类异构文件的自动合并，本案例通过脚本串联现有后端能力。

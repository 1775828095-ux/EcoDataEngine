# 开源库集成测试数据

这些 Kriging 数据是**已知真实值的合成试验**，不是下载的真实 PM2.5/DEM。只有 `cmaq_official/` 中的 ICON profile 是 EPA 官方数据，来源见同目录 manifest。

## 在现有网页自己操作

1. 双击原来的 `D:\codex\EcoData Engine 1.0\双击打开软件.bat`。
2. 进入“数据转换”，同时上传此目录的 `background_grid.nc`、`stations_train.csv`、`dem_grid.nc`。
3. 主数据选 `background_grid.nc`；自定义输出选 NetCDF；处理变量只选 `PM25`。
4. 不勾选时间/空间分辨率转换。目标网格已是 21×21、500m，时间是静态合成截面。
5. 勾选“对多个兼容网格进行数据融合”。
6. 第一次选 `GSTools Ordinary Kriging`；点击“执行数据转换”，下载结果。
7. 第二次选 `GSTools External Drift Kriging`；辅助变量选 `elevation`；再次执行并下载。
8. 查看处理报告中 `GSTools`：应有 `drift_count=1`、训练留一关系诊断、拟合 variogram 参数、辅助变量单位。

**不要上传 `stations_validation.csv` 参与训练。**它是单独的25站验证集。网页只有训练数据时不会显示独立精度；实际独立验证结果已经在 `D:\codex\EcoDataEngine\output\open_source_integration\kriging_comparison.csv` 中。代码另有训练/验证标记隔离防线，即使混上传也不允许验证值参与拟合。

## 文件

| 文件 | 用途 |
|---|---|
| background_grid.nc | 合成初始场/目标规则网格，PM25=45 ug/m3，EPSG:3857 |
| dem_grid.nc | 同域合成 elevation，m；以 External Drift 进入约束，不直接加到 PM25 |
| stations_train.csv | 60 个训练站；明确 CRS、单位、station_id、split=train、qc_flag=VALID |
| stations_validation.csv | 25 个独立站，split=validation，不用于拟合、选参或可靠性筛选 |
| water_units.csv | 中文字段/单位解析、整数年份、字符串地区，以及 CSV→NetCDF 检查 |
| source_grid.nc / target_grid.nc | 两个不同的网格，用于核实重网格后端 |
| cmaq_official/ic_profile_CB05.dat | 未修改的 CMAQ 5.0.2 官方 ICON ASCII profile，8227 字节 |

`water_units.csv` 转成 NetCDF 可以保留数据，但中文 NetCDF 变量名等不满足 CF 1.8 检查，会报告标准检查 FAIL。不要把这个 FAIL 理解为数值丢失；数值/类型检查是独立的。

## 重现

在项目目录运行 `.venv\Scripts\python.exe examples\run_open_source_integration.py`。种子710、固定60/25站切分；无需再次联网。输出写入 `output/open_source_integration/`，不会覆盖之前的 P1–P3 实验目录。

xESMF 当前 Windows 环境缺少 ESMF，真实 xESMF 测试被明确跳过；两个网格的实际转换使用现有 xarray-regrid fallback，报告不会把它写成 xESMF。

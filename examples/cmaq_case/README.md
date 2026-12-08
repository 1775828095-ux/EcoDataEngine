# CMAQ 辅助数据准备：自己上传测试

本案例调用新增“模型数据准备”页面与相同后台接口。复用此前已下载的AirNow、NASA GEOS-CF与USGS真实小样本，不联网下载、不运行CMAQ。

## 点击清单

1. 用原来的Windows启动脚本打开软件；已打开则刷新网页。
2. 左侧选择 **模型数据准备**，目标模型保持 **CMAQ**。
3. 点击上传，进入本目录的 `input`，一次选中四份文件。
4. **pm25_station.csv 时间语义**选择 `mean`。这份AirNow观测为小时平均，文件已含测量起止时间，但未明确写入平均值语义，系统不能自行猜测。
5. 四个类别应自动匹配：背景=`pm25_background.nc`、气象=`geos_cf_meteorology.nc`、地形=`dem.tif`、观测=`pm25_station.csv`。
6. 查看匹配和处理方案。默认双线性重网格、nearest残差插值、负值显式截为0；无须填系统已识别的CRS或单位。
7. 点击 **执行模型数据准备**。
8. 下载 `model_input.nc` 与 `quality_report.json`，或点击 **下载全部模型准备结果(zip)**。

正常结果：8个真实小时平均窗口、3×3网格；PM25、temperature、wind、humidity、elevation均为float64，NaN比例0。地形为静态二维，其余为time×lat×lon。原始残差融合30格负浓度会显示警告，最终PM25截为0，原值、背景与标记保留。

失败测试：高级设置把“负浓度处理”改为“阻止输出”，再次运行，应报错而不是下载旧结果。删去一个必需输入或提供未知单位、无共同时间的数据，应提示缺项或不兼容。

## 文件与来源

`input/`只有四份输入；`output/`为实际执行的对照结果，不要把output一起上传。

- `pm25_station.csv`：洛杉矶附近2站、16记录，AirNow preliminary小时PM2.5，ug/m3，真实位置与UTC时段。
- `geos_cf_meteorology.nc`：NASA GEOS-CF，不是ERA5；48小时，temperature、wind、humidity及风分量。
- `dem.tif`：USGS 3DEP裸地高程，128×128，EPSG:3857，m。
- `pm25_background.nc`：GEOS-CF RH35条件PM2.5背景，8个窗口、3×3、0.25°，EPSG:4326。

`source_manifest.json`记录来源URL与原始响应SHA256。其中 `_sources` 路径相对原案例 `../engineering_case_air_quality/`，原始下载档案仍在那里，不重复复制全国站点原文。原始四份数据未修改。来源文档详见原案例README。

## 本阶段不是原生CMAQ适配

`model_input.nc`只是初始浓度辅助/配套字段，不是三维机制物种初始场，也没有I/O API原生网格与TFLAG等验收。小时平均不冒称瞬时初始状态；humidity为GEOS近地面模型层，wind为平均风向量的模。DEM/气象目前仅对齐，不声称参与同化权重；没有独立真值，不给精度指标。

只有获得同域、同时间、指定CMAQ版本/机制的原生网格、MCIP和三维初始/边界样例并通过官方读取检查后，才可标记原生适配。

开发者离线复跑：

```powershell
.\.venv\Scripts\python.exe examples/run_cmaq_case.py
.\.venv\Scripts\python.exe -m pytest tests/test_model_scenario.py -q
```

首次复制已有小样本可加 `--prepare`，没有新下载。最新架构、接口及真实测试结果见 `docs/model_scenario_completion_report.md`。

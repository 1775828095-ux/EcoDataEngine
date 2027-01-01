# SWAT+ 2020 年沉降输入准备

增加了可单独使用的 [Python 接口和命令行导入器](../../../../../src/ecodata/models/swat7_tdep.py)。输入为一个 NAM 的 HUC8 原始 ZIP 和一组 EPA TDep 网格。导入器只在新目录生成 `atmo.cli` 与 `forcing.json`，不修改输入包，不自动启用替代资料。适用于需要在 2020 年进行历史回算的用户。

**来源限制仍在。** [原始 NAM 归档](https://doi.org/10.5281/zenodo.12750127)中这 132 个工程的沉降只声明到 2019 年。[上轮核查](../swat6/README.md)和本轮原文件回读均无法确认表末重复数值代表新一年。又查阅了 [SWAT 数据目录](https://swat.tamu.edu/data/)和 [NAM 保护措施数据说明](https://zenodo.org/records/22084580)，没有找到可直接核对的同源 2020 年年表。EPA 年度资料含全年信息，只作回顾性替代情景。原验收不计入这些样本。

## 用法

在已安装平台依赖及 rasterio 的 Python 环境下操作。本轮实测使用 rasterio 1.5.2。准备以下三项。

- `PROJECT.zip` 为包含 `file.cio`、`weather-sta.cli`、`atmo.cli`、`pcp.cli` 及对应 HUC12 日降水文件的原始 ZIP。它们应位于压缩包根目录。
- `GRIDS` 放置 [EPA TDep](https://gaftp.epa.gov/castnet/tdep/CURRENT_grids/) 的 nh4_ww、no3_ww、nh4_dw、no3_dw、precip_ww 五个 2020 年 ZIP。按[下载地址和摘要](../swat4/sources.csv)选用文件名以 `-2020.zip` 结尾的条目。导入仅支持已核验的 Output_v2026.01 版本，滚动更新的网格摘要不一致时会停止。
- `OUTPUT` 为尚不存在的目录。在仓库根目录运行以下命令，也可以通过 Python 调用 `ecodata.models.swat7_tdep.export_scenario(project, grids, destination)`。

~~~powershell
$env:PYTHONPATH = 'src'
python -m ecodata.models.swat7_tdep PROJECT.zip GRIDS OUTPUT
~~~

核对 `forcing.json` 中的输入与输出摘要、各 HUC12 的位置及四个字段。若需运行，将新 `atmo.cli` 用于同一工程的独立副本，在该副本另行核验模拟期、气象与上游输入。此操作只解决沉降时段的覆盖，不能证明工程其他输入或参数通过核验。

## 绑定和单位检查

1. 核对 [气象站与沉降站的对应关系](https://swatplus.gitbook.io/io-docs/introduction-1/climate/atmo.cli)。每个 HUC12 要能唯一对应气象站、降水目录和降水文件。检查 1960 至 2019 年年度记录的长度、字段顺序和数值。仅允许忽略与最后一年完全相同的单个表外填充值。
2. 将各站代表点的 WGS84 经纬度投影到 EPSG:5070，对每个图层分别取包含该点的格元。某层缺值、范围不覆盖、雨量为零或数值无效时停止。代表点结果不能当作分区面积均值。
3. 依据[原对照的换算方式](../swat4/README.md)，将年湿沉降质量（kg N/ha）乘 10 并除以年雨量（cm），得到湿沉降浓度（mg N/L）。干沉降采用颗粒铵和颗粒硝酸盐，单位为 kg N/ha/年。未合入其他气态氮物种。保留原有 60 年数值，只增加一个年度。

## 复跑

[逐流域核验](coverage.csv)覆盖 132 个 HUC8、5,779 个分区、23,116 项新增值。两次转换逐文件比对，132 份 `atmo.cli` 均一致。首轮只取原始格式的气象站与降水文件绑定，第二轮加查了降水目录和回执数值。原试验的 30 个流域逐一匹配[第四轮输出摘要](../swat4/coverage.csv)。其余 102 个流域仅验证输入转换。

[原生回执](native.csv)记录了 07030002、07030003、07050003、07140103 四个流域的单源降水复跑。使用已有的已核验求解器，在新副本按原设置模拟 2017 至 2020 年，沿用 2017 至 2019 年预热。每次核对引擎、原始 ZIP、派生沉降表及退出状态。全部正常完成，日流量和景观单元水平衡输出分别与[第四轮相同情景](../swat4/2020/receipts.csv)逐文件一致。这里只验证导入后可复算，未新增独立年份或新的精度结论。

重做上述核验时，ARCHIVE 下需有 `basins` 内的原始项目及既有河段绑定资料。SCENARIOS 与 NATIVE 均使用新目录。最后一条命令只核对测试夹具和已提交的派生表，不会启动求解器。

~~~powershell
$env:PYTHONPATH = 'src;.;tools;tools/downstream'
python tools/downstream/swat7_inventory.py ARCHIVE GRIDS SCENARIOS
python tools/downstream/swat7_native.py ARCHIVE SCENARIOS NATIVE
python -m pytest -q tests/test_swat7_tdep.py
~~~

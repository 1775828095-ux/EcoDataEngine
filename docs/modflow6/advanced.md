# 从单层稳态到多层地下水流、溶质和热量输运

[平台接入基线](README.md) · [第一轮多源融合](fusion.md) · [本轮功能提交](https://github.com/lyr200778-cyber/EcoDataEngine/commit/82698dfd1d826fe652097b546b36b515a6e08b29) · [数值与输入文件摘要](advanced-results.json) · [多边形示例原生工程与结果](advanced-native.zip)

## 复现方法

在 Windows 桌面选择 MODFLOW 6，直接导入下表任一文件。查看处理依据，选择是否运行本机 MODFLOW 6，再继续处理并下载。复现本地对照实验时关闭在线推荐。旧版单层文件沿用原流程。新入口由 NetCDF 全局属性 `modflow_schema="ecodata.mf6.v2"` 识别，不执行上传包内的程序。

| 可直接导入的合成输入 | 网格 | 检验内容 |
|---|---|---|
| [矩形网格](../../examples/modflow6/coupled-dis.nc) | 2 层 × 5 行 × 8 列 | 初始溶质浓度为零，观察含溶质入流与热量输运 |
| [多边形网格](../../examples/modflow6/coupled-disv.nc) | 2 层 × 40 个变形四边形 | 初始浓度 0.0001 kg/m³，核对不规则网格结果 |
| [分层融合](../../examples/modflow6/layered-fusion.zip) | 2 层 × 24 行 × 30 列 | 分层补样、对照、复核，再写入模型 |
| [多边形网格融合](../../examples/modflow6/mesh-fusion.zip) | 2 层 × 720 个多边形 | 用实际单元中心做空间对照，核对分层融合和联合求解 |

所有示例均使用明确的合成场。[输入生成脚本](../../tools/generate_modflow6_advanced.py) 可复现字段、参数和边界。每组先稳态运行 1 天，再瞬变运行 4 天、6 天。在第 1、3、5、7、9、11 天检查水头、浓度、温度、定水头和给定湖面高程。井流量依次为 −1、−8、−4 m³/d。河流水位、湖面和补给随应力期改变。另测中间应力期停泵，收支表的抽水量依次为 1、0、0、4、4、4 m³/d。

![处理依据与分层复核](advanced-prepare.png)

![多层地下水流、溶质与热量计算](advanced-result.png)

## 输入约定

以下使用模型内部编号，从 0 连续编号。层从上到下，应力期按时间排列。标识坐标须显式提供。数据必须注明 `crs` 和高程基准 `vertical_datum`。物理字段按下表标注单位。维度顺序遵循示例。

- 水平空间 H 可为 `(y,x)`，坐标以米表示单元中心，注明 `delr` 和 `delc`。也可为 `(cell,)`，给出以米为单位的 `vertex_x(vertex)`、`vertex_y(vertex)` 以及整数 `cell_vertices(cell,corner)`。共享边使用同一组顶点编号，不重复闭合点，多余位置用 −1。多边形须连通、无重叠、质心在单元内部，各层使用相同平面拓扑。
- 静态三维场 V 的维度为 layer 加 H。动态三维场 P 的维度为 period 加 V。湖泊和时段单独编号。

| 功能 | 必需字段与单位 |
|---|---|
| 计算时段 | 各 period 提供 period_length (d)、nstp (1)、transient (1)，0 表示稳态、1 表示瞬变，期内等步长 |
| 地层 | top (H, m)，bottom、initial_head (V, m)，hydraulic_conductivity、vertical_conductivity (V, m/day)，convertible (V, 1) |
| 瞬变 | specific_storage (V, 1/m)，存在可转换单元时提供 specific_yield (V, 1) |
| 基本边界 | constant_head (P, m)，recharge (period 加 H, m/day)。每期至少一个定水头。无定水头处用 NaN |
| 井与河流 | well_rate (P, m3/day)，负值抽水、正值注入。river_stage、river_bottom (P, m)，river_conductance (P, m2/day)。无对应边界用 NaN |
| 湖泊 | lake_id (H, 1)，非湖泊单元为 −1。lake_leakance (H, 1/day)，仅湖底有值。lake_stage (period,lake, m)。顶层垂向连接，每期指定湖面水位 |
| 溶质 | porosity (V, 1)，initial_concentration (V, kg/m3)，diffusion (V, m2/day)，longitudinal_dispersivity、transverse_dispersivity (V, m) |
| 热量 | porosity (V, 1)，initial_temperature (V, degC)，solid_density (V, kg/m3)，solid_heat_capacity (V, J/kg/K)，water_thermal_conductivity、solid_thermal_conductivity (V, W/m/K)。湖泊另给 lakebed_thermal_conductivity (lake, W/m/K) 与 lakebed_thickness (lake, m)。导热参数按 86400 秒/天换算，水密度与比热沿用 GWE 默认值 |
| 边界输运 | 启用浓度或温度时，对每个已有边界提供 chd、rch、wel、riv、lake 对应的 _concentration (kg/m3) 或 _temperature (degC) 字段，使用相同位置和维度。井等流出按所在单元模拟值带走物质或热量 |

## 融合、工程回读与结果

可按层融合水力传导系数，按期融合补给强度。每个字段支持一个主源和一个辅助源、同来源补充数据及可选参考。文件用 `source_id` 和 `modflow_role` 区分，保持相同高程基准、层顶层底和空间网格。多源补给还要明确同一 `period_origin` 与各期长度。参考必须声明实测或合成来源。按层或期调用既有推荐、执行与复核流程，禁止拿其他层的值补同一位置。示例均以本地方案运行，未验证线上推荐。

两个多源案例各有 2 层，每层配对从 342 增至 684，36 个原始缺口由辅助源恢复。每层 98 个确认位置与选型位置互斥。多边形示例的分块 RMSE 从约 0.48592 降至 0.00374 m/day。这里量度合成传导系数的遮点恢复，未以监测井实测数据验证水头预测能力。

- 生成的 36 个原生输入从 `mfsim.nam` 启动，FloPy 回读各层参数、边界位置与时段。示例工程压缩包另含融合记录、模型清单、汇总 NetCDF 和三张逐步收支表。完整桌面下载还含求解器原始二进制文件与日志。
- 数值验收使用本地 MODFLOW 6.8.2。每步水量、溶质和热量收支相对差绝对值均须不超过 0.1%。控制试验 `example(mesh=True,background=0.)` 正常结束，但第三步浓度最小值约 −1.058×10⁻¹² kg/m³，超出本次采用的 10⁻¹² kg/m³ 绝对容差，已拒绝。另设已知均匀初始背景的多边形算例通过。该反例记录在数值附件中，未对计算结果截零。
- 本轮开发副本的 109 项相关测试通过，D 盘平台复跑 38 项桌面与扩展测试通过。进入项目根目录，设置 `ECODATA_MF6_EXE` 后运行 `python -m pytest -q tests/test_modflow6_advanced.py tests/test_modflow6_desktop.py`。无本机求解器时只可验证输入生成与回读。
- 范围为单一水流模型、可选单种保守溶质与热量输运，水流驱动输运。未实现任意 DISU 网格、化学反应、多组分、浓度或温度对密度的反向耦合、复杂湖泊调蓄及任意已有原生工程的导入。

参考 [USGS 模型说明](https://www.usgs.gov/software/modflow-6-usgs-modular-hydrologic-model)、[DISV](https://modflow6.readthedocs.io/en/latest/_mf6io/gwf-disv.html)、[STO](https://modflow6.readthedocs.io/en/latest/_mf6io/gwf-sto.html)、[LAK](https://modflow6.readthedocs.io/en/latest/_mf6io/gwf-lak.html)、[溶质源汇](https://modflow6.readthedocs.io/en/latest/_mf6io/gwt-ssm.html)、[热量输运](https://modflow6.readthedocs.io/en/latest/_mf6io/gwe-est.html)。

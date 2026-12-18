# 分层加密网格上的地下水流、两种溶质和动态湖泊

[功能提交](https://github.com/lyr200778-cyber/EcoDataEngine/commit/721e0f19a8b4ef857766aee3c8503617783ad141) · [平台输入](../../examples/modflow6/active-fusion.zip) · [原生工程与结果](transport-native.zip) · [数值记录](transport-results.json) · [生成脚本](../../tools/generate_modflow6_transport.py)

## 演示步骤

1. 在桌面平台选择 MODFLOW 6，导入 `active-fusion.zip`。使用本地推荐可复现实验。输入由一个主网格、一份辅助场和一份同源补充瓦片组成。
2. 检查两层的配对、空间留出位置、边界和物质名称。勾选本机求解，继续处理并下载。求解器设置见[第一阶段](README.md)。未勾选时仅生成工程并回读。
3. 查看归档中的 `simulation_results.nc`、各模型的逐步收支 CSV 和 `modflow6_fusion.json`。原生工程解压后可直接由 MODFLOW 6 在 `mfsim.nam` 所在目录独立求解。

![分层输入、输运和动态湖泊](transport-prepare.png)

## 可核对的结果

示例是确定性合成数据。上层 720 个单元、下层 360 个单元。平台根据同层共享边和跨层实际重叠面积计算 DISU 连接关系，按层分别补样与评分。通过空间分块复核后把传导系数写入工程，其他物理参数和边界来自输入文件。

| 层 | 配对数 | 恢复原始缺口 | 确认点 | 传导系数分块 RMSE（m/day） |
|---|---|---|---|---|
| 上层 | 342 → 684 | 36 | 98 | 0.45954 → 0.00360 |
| 下层 | 171 → 342 | 18 | 49 | 0.20000 → 0.00364 |

本地 MODFLOW 6.8.2 读取了 47 个原生输入文件，完成三个瞬变应力期、六个时间步。动态湖面高程从初始 11.8 m 上升至 11.84177 m，末步为 11.83721 m。地下水、两种溶质、热量以及湖泊对应收支的逐步相对差绝对值均低于 0.1%。从本页归档单独提取 47 个原生输入重跑，地下水头、两种地下水浓度、地下水温度、湖面高程、两种湖水浓度和湖温共 25,944 个输出值与归档结果逐一比较，最大绝对差为 0。

![求解与下载](transport-result.png)

**溶质隔离对照。** 在独立的矩形网格例子中，两个示踪物采用相同的初始和边界输入，关闭吸附衰减时，末步单元浓度算术均值同为 0.0001016793 kg/m³。只给 B 开启线性吸附和一级衰减后，B 变为 0.0000847511 kg/m³，A、水头和温度在测试精度内保持不变。此对照不代表区域污染物预测的实测精度。

## 输入约定与限制

### 初始场多源融合

扩展工程可按层融合初始水头 `initial_head`（m）、初始温度 `initial_temperature`（degC）及各溶质 `initial_concentration`、`initial_concentration_2` 等（kg/m3）。辅助场可采用能换算的单位，例如 K 和 mg/L。主源与辅助源须声明相同的 ISO 8601 起始时刻 `period_origin`，例如 `2020-01-01T00:00:00Z`。浓度字段须逐个标注一致的 `solute_name`。

辅助文件沿用主工程的网格、层面、投影和高程基准，声明独立的 `source_id` 与 `modflow_role=support`。同源补充文件用 `supplement` 并保留被补来源编号。按层核对来源、单位和分块复核结果可查看 `modflow6_fusion.json`。生成工程后回读各模型的 IC 初始值。遮点验证评估恢复能力，真实区域精度需要独立观测。

### 网格与输运设置

沿用[扩展 NetCDF 约定](advanced.md)。新增字段均在[示例生成脚本](../../tools/generate_modflow6_transport.py)中给出。

- [多种溶质](../../examples/modflow6/two-solutes.nc)。第一个 GWT 使用原字段，后续物种按 _2、_3 等连续后缀分别提供初始浓度、边界浓度、扩散和弥散参数。每种初始浓度注明唯一 solute_name。体积干密度 bulk_density (kg/m³) 和 distribution_coefficient (m³/kg) 启用线性吸附。decay_rate (1/day) 启用一级衰减，吸附同时开启时需提供 sorbed_decay_rate (1/day)。溶质独立求解，未模拟物种间反应、反应链或密度反馈。
- [DISU 分层非结构网格](../../examples/modflow6/refined-disu.nc)。用 node 与 node_layer 表示从上到下连续编号的节点和层，cell_vertices(node,corner) 表示节点多边形。每个节点有自己的 top 和 bottom。同层格网须连接且无重叠，相邻层范围相同，界面连续。允许层间单元数量不同。补给和湖泊只绑定顶层。未覆盖任意断层错接、悬空单元或用户自定义连接矩阵。
- [动态湖泊](../../examples/modflow6/dynamic-lake.nc)。全瞬变输入提供 lake_initial_stage 和逐期降雨、蒸发、径流、外部入流、取水率，以及各输运量的初始条件与入湖来源条件。根据湖泊收支计算水位、浓度和温度。未包含水库优化调度或多湖闸门控制。
- [指定湖温对照](../../examples/modflow6/refined-fusion.zip)。指定湖温时，6.8.2 湖泊热收支 CSV 的原始相对差可达 122.21%。这组数据中差额与湖床导热相符。程序检查指定温度、记录逐步差额，额外无法解释的差额仍会阻断。此类算例只用于核对指定边界，不用于证明湖泊热量闭合。动态湖泊按完整收支检验。

开发副本与 D 盘平台分别通过同一组 128 项相关测试。未进行现场率定或本轮线上 DeepSeek 效果评估。设置 ECODATA_MF6_EXE 后可在仓库根目录运行以下命令。

```powershell
python -m pytest -q tests/test_modflow6_desktop.py tests/test_modflow6_flopy_adapter.py tests/test_five_model_preparation_scenarios.py tests/test_all_model_preparation_catalog.py tests/test_desktop_simple_flow.py tests/test_desktop_download_cleanup.py tests/test_modflow6_fusion.py tests/test_modflow6_advanced.py tests/test_modflow6_transport.py
```

官方输入说明见 [DISU](https://modflow6.readthedocs.io/en/latest/_mf6io/gwf-disu.html)、[MST](https://modflow6.readthedocs.io/en/latest/_mf6io/gwt-mst.html)、[LAK](https://modflow6.readthedocs.io/en/latest/_mf6io/gwf-lak.html)、[LKT](https://modflow6.readthedocs.io/en/latest/_mf6io/gwt-lkt.html) 和 [LKE](https://modflow6.readthedocs.io/en/latest/_mf6io/gwe-lke.html)。

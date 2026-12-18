# MODFLOW 6 桌面接入记录

**第四阶段**　[分层加密 DISU 网格、独立多溶质、吸附衰减与动态湖泊](transport.md) · [综合示例](../../examples/modflow6/active-fusion.zip)

**第三阶段**　[多层、瞬变、非规则网格、井河湖边界、溶质和热量输运](advanced.md) · [可直接导入的多源示例](../../examples/modflow6/mesh-fusion.zip)

**第二阶段**　[智能融合接入、双源示例、原生工程与求解证据](fusion.md)。下文保留第一阶段的单网格接入基线，便于比较。

**验证结论**　平台复用了已有的模型定义和 FloPy 写出能力，将 MODFLOW 6 接入 Windows 桌面的「数据与任务 → 处理依据与方案 → 结果与下载」流程。单层稳态算例在本地执行了 MODFLOW 6.8.2。15 个单元均输出有效水头，6 个定水头单元与输入一致。末步水量收支相对差约为 **0.000348%**。

[接入前记录](https://github.com/lyr200778-cyber/EcoDataEngine/commit/ad7100f) · [桌面入口与输入校验](https://github.com/lyr200778-cyber/EcoDataEngine/commit/5088dd4) · [本地求解与结果检查](https://github.com/lyr200778-cyber/EcoDataEngine/commit/3aa7fd6) · [数值记录与文件摘要](verification.json)

## 01　接入基线与研究问题

2026-12-17。研究问题是已有模型适配器能否通过平台公共桌面流程完成新模型的数据准备、原生输入写出与验证。评价依据为用户可达的入口、实际导出文件、回读数值、异常阻断以及求解器运行证据。

- [平台起点 1c49415](https://github.com/lyr200778-cyber/EcoDataEngine/tree/1c4941531907c551147c352404c93711591c0bba) 的桌面目标包含 SWAT+、WRF、CMAQ、CAMx、CALPUFF，另有仅数据处理模式。
- 对照 [协作仓库 5beef5c](https://github.com/1775828095-ux/EcoDataEngine/tree/5beef5c94fb70e7c5d3abc36eed3028c4f26057d)，模型配置、FloPy 适配器、示例生成器和原测试均已有。接入前对相关文件执行 Git 差异检查，未发现差异。
- 复用 [模型定义](../../src/ecodata/models/profiles/modflow6.json)、[适配器](../../src/ecodata/models/adapters/modflow6_flopy.py)、[通用场景执行器](../../src/ecodata/models/scenario.py)。原始能力是单层 DIS 规则网格、单应力期 GWF 的输入构建与 FloPy 回读。现有桌面目标菜单未开放该模型。
- 计划在原有三步界面内增加目标与确认流程，核验单位、格网、边界及输出完整性。以公开可复现的小型算例测试。分别报告格式回读、官方求解与科学适用范围。保留原有五个模型和通用评分路径。

本记录按提交阶段追加，示例与输出的验证结论以实际运行记录为准。

## 02　桌面接入与输入质量控制

从桌面「选择目标模型」进入 MODFLOW 6，复用原文件扫描、模型需求库、场景执行器和结果下载。新增的[桌面桥接](../../src/ecodata/desktop/modflow6.py)将用户输入交给原有 FloPy 写出器。要求一份完整 NetCDF，支持单文件、目录或 ZIP。多个候选文件或字段重名时停止并提示明确选择。

在[原适配器](../../src/ecodata/models/adapters/modflow6_flopy.py)上补充米制投影、格距、方向与位置检查。按北至南、西至东写出 DIS，并用中心坐标恢复网格原点。写出后重新载入，核对六个物理量、定水头位置及网格中心。原有的输入生成与回读能力归属协作仓库。本次工作把它接入桌面并扩展校验。

[教学算例](../../examples/modflow6/groundwater_grid.nc)是人为设定的规则网格，用于检验数据传递和稳态求解。通过[桌面回归测试](../../tests/test_modflow6_desktop.py)实际导出 ZIP，其中包含 mfsim.nam 等 10 个原生文件及标准化 NetCDF、检查记录。

## 03　如何复现

1. 在已安装依赖的 Windows 平台上启动 `Start_PySide.bat`，选择 [groundwater_grid.nc](../../examples/modflow6/groundwater_grid.nc)，将目标模型设为「MODFLOW 6（地下水流）」，点击「开始自动处理」。此流程在本地运行，无需 DeepSeek 密钥。
2. 核对下图中的格距、输入值域和边界数量。默认仅生成输入。如需试算，勾选「同时运行本机 MODFLOW 6」，点击「继续处理」。
3. 点击「下载结果与检查记录」。查看 `modflow6_manifest.json` 的 validation 和 solver。只导出时保留原生输入和回读结论，求解成功后另含水头文件 groundwater.hds、水量收支 groundwater.cbc 和运行清单。解压后也可在 mfsim.nam 所在目录独立运行 mf6。

![桌面核对输入并选择本地求解](prepare.png)

本次使用 FloPy 3.12.0 和 [MODFLOW 6](https://github.com/MODFLOW-ORG/modflow6/releases) 的 [conda-forge Windows 构建](https://anaconda.org/conda-forge/modflow6) `modflow6-6.8.2-h57928b3_0`。求解器程序未提交到仓库。其他电脑可用环境变量 `ECODATA_MF6_EXE` 指定可信的 mf6.exe 绝对路径。未设变量时，Windows 版本查找平台 Python 环境下的 `opt/modflow6/bin/mf6.exe`。平台只把新生成的输入传给求解器，不执行用户数据包内的程序。

### 算例设计

采用 EPSG:32618 米制投影，单层 3 行 × 5 列，格距均为 100 m。西侧 3 个单元的水头为 10 m，东侧 3 个单元为 8 m，其余位置不指定水头。上下两边无外加通量。单应力期长度 1 天，1 个时间步，采用稳态假设。

| 输入字段 | 物理含义 | 算例取值 |
|---|---|---|
| top / bottom | 含水层顶面和底面高程 | 20 / 0 m |
| initial_head | 初始水头 | 9 m |
| hydraulic_conductivity | 水力传导系数 | 2.5 m/d |
| recharge | 面补给强度 | 0 m/d |
| constant_head | 定水头边界 | 西侧 10 m，东侧 8 m，内部 NaN |

### 求解与核对

[本地运行模块](../../src/ecodata/desktop/modflow6_solver.py)检查正常终止标志、输出时刻、数组形状、无效水头、定水头边界和末步水量平衡。用二进制收支记录中 CHD 和 RCHA 的流入和流出量计算相对差。分母为流入量与流出量绝对值的平均值。0.1% 为本次桌面试算选用的质量阈值。试算限时 120 秒，规模限制为（网格数 + 100）× 时间步数不超过 2,000,000。超限可仅导出输入。

| 核对项 | 实际结果 |
|---|---|
| 计算结束状态 | Normal termination of simulation |
| 中间一行自西向东的水头（m） | 10.00000、9.53951、9.05557、8.54417、8.00000 |
| 空间分布 | 各行水头向东递减，同列最大行间差小于 0.001 m |
| 末步流入 / 流出（m³/d） | 33.72301561 / 33.72313296 |
| 末步水量收支相对差 | 0.000347996% |

![桌面运行完成和下载入口](result.png)

## 04　测试范围与论文表述

设置上述求解器环境变量后，在项目根目录执行以下命令。此次 66 项通过，包含 12 项 MODFLOW 6 相关测试。未设置环境变量时自动化测试跳过一次外部求解。测试覆盖单文件及 ZIP、方向反转、别名、输入变化、只导出与勾选求解，以及错误单位、非米制投影、错误格距、缺失边界、层面冲突、缺少字段、字段歧义。

```powershell
python -m pytest -q tests/test_modflow6_desktop.py tests/test_modflow6_flopy_adapter.py tests/test_five_model_preparation_scenarios.py tests/test_all_model_preparation_catalog.py tests/test_desktop_simple_flow.py tests/test_desktop_download_cleanup.py
```

另一次更广的回归测试因长时间未完成而中止。旧测试中的 `tests.test_model_scenario` 导入失败和 Streamlit「功能」控件查找失败，在接入前的平台也能复现。上表仅列本算例的结果。

**可用于论文的表述**　为验证模型接入机制的可扩展性，选取 MODFLOW 6 地下水流模型作为扩展实例。基于已有模型需求描述与 FloPy 适配器，复用平台的文件扫描、场景执行及结果导出流程，补充网格定位、边界一致性验证和本地求解接口。在 3 × 5 单层稳态算例中，平台生成 10 个原生输入文件，求解器正常结束，水头分布符合给定边界，水量收支相对差为 0.000348%。该实例验证了现有框架能够通过模型专用适配代码扩展至地下水流计算。验证范围限于规则 DIS 网格、单应力期和指定边界条件，未覆盖多层含水层、非稳态、多种源汇及实测率定，尚不能据此推断区域预测精度或融合收益。

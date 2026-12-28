> **[本轮协作需求](协作需求.md)** · 完善分组融合的局部优化与回退，检查论文中哪些实验需要扩充样本或新增对照。
>
> 当前协作基准：`main`。桌面窗口标题中的 `20261128-wrf-public` 是界面版本标识，不是当前代码提交号。
>
> 新电脑直接克隆或拉取本仓库即可取得当前代码，不需要另传补丁。Windows 首次参考 `Start_PySide.bat` 建立 Python 3.12 x64 环境；后续使用 `launch_platform.ps1` 或 `python -m ecodata.desktop`。DeepSeek 密钥、真实测试数据、模型程序/权重与 `.venv` 不入库，需要在新电脑分别配置。
>
> WRF 已退出独立推荐/选图循环，第二步选择起点、第三步公共变异及候选导出共用平台服务。当前空间路径实际后端为 `random_graph_search`，不冒称官方 GOLEM。WRF 的验收边界见 [验收摘要](docs/acceptance/wrf_public_bridge_20261128/acceptance.json)和 [WRF 当前流程](docs/wrf_station_gap.md)。SWAT+ 站点与网格案例已从桌面页面完成推荐、变异、复核和下载；原生工程写回仍未完成，详见唯一总交付报告最新章节。
>
> 下文保留早期 README；历史 Streamlit、冻结池或仅插值等说明不代表当前全部能力。`verify_handoff.py` 验证的是旧交付冻结清单，不能代替当前版本的定向行为验收。

# EcoData Engine

[桌面版用户手册](docs/user-guide/zh.md) · [English user guide](docs/user-guide/en.md) · [教学数据与官网发布说明](docs/user-guide/README.md)

P1 implements one reproducible file pipeline:

```text
irregular station CSV -> validation -> hourly interpolation -> NetCDF
-> re-read -> independent validation report
```

The current implementation intentionally supports linear interpolation only for
instantaneous continuous variables, never extrapolates, never converts units
implicitly, and marks generated samples as `INTERPOLATED`.

Run the example from the project directory:

```powershell
python examples/p1_csv_to_netcdf.py
```

Run tests with `pytest`.

P2 adds semantics-aware interval resampling, rectilinear nearest/bilinear/
conservative regridding, uncertainty-weighted multi-source fusion, residual
background-observation fusion, sequential transform scheduling, and independent
fidelity metrics.

Run the P2 known-truth experiment:

```powershell
python examples/p2_synthetic_experiment.py
```

Current scope is intentionally limited to rectilinear latitude/longitude grids.
Native CMAQ I/O API export is not implemented; only the explicitly scoped PM2.5
auxiliary-preparation scenario is available.

## Windows 上的 V5 网格与排放后端

在 D 盘仓库根目录用 **64 位 CPython 3.12** 执行以下命令。已实测版本为 3.12.10；如果 Python 启动器没有登记 3.12，可以直接使用该版本的 python.exe。桌面验收需要先配置项目主环境 `.venv` 和 pytest。

```powershell
py -3.12 tools/setup_v5_runtime.py --verify
```

安装器从 PyPI 下载 Windows wheel 到当前仓库所在盘，在 `.venv-capability-v5` 中安装 pyresample 1.35.0、emiproc 2.10.0、h5netcdf 1.8.3 和 h5py 3.16.0。完整版本清单见 `requirements-v5-grid-win-py312.txt`。已安装的电脑可运行 `py -3.12 tools/setup_v5_runtime.py --check-only --verify` 离线核对版本、导入数值内核并执行桌面回归。

验收使用仓库中的 USGS 高程与 GEOS-CF 目标网格，以及欧盟 JRC EDGAR 的 CO 年均排放数据。EDGAR 案例根据年均通量推导代表日总量，再用本地确认的曲线分配到小时。测试会检查开发样本试跑、选中后的完整计算、NetCDF 回读、空间和时间分配的质量守恒，并运行两步排放组合。CMAQ/CAMx 的排放预处理需要在原生模型任务中确认。另行运行 LIIF 需要与训练记录相符的权重、固定版本的源码和深度学习依赖。

## ForDs 的地形气温和气压校正

在 D 盘仓库根目录使用项目主环境安装固定版本的 [ForDs 官方实现](https://github.com/leelew/ForDs/tree/c533dfa4aa65089da2dcc0035aeda536094bfe53)。

```powershell
.\.venv\Scripts\python.exe tools/setup_fords_runtime.py
.\.venv\Scripts\python.exe tools/setup_fords_runtime.py --check-only
.\.venv\Scripts\python.exe -m pytest tests/test_fords_runtime.py tests/test_field_workflow_fords.py
```

安装器从固定提交获取两个官方源文件及 MIT 许可证，逐文件校验 SHA-256。第二条命令可离线检查。两项内核使用项目主环境中的 NumPy、SciPy、scikit-learn、netCDF4 和 xarray。气温算法使用官方递减率拟合与地形订正，在 Windows 通过 xarray 实现其双线性插值接口。气压算法使用官方海拔与气温校正函数。任务需要提供同一时空范围内的地面气象场、参考和目标高程，气压校正还需要参考与目标温度。完整 ForDs 降水模型与 CoLM 联动各有独立的资源和验证要求。

桌面真实数据测试默认从仓库上一级的 `outputs/fords-real` 读取已经准备好的 WRF 初始场和 USGS 高程，可用 `ECODATA_FORDS_INPUTS` 指向相同结构的数据目录。缺少这些文件或固定版本的后端时，pytest 会将真实案例标为跳过。验收时请检查两项真实案例均通过，并核对 NetCDF 输出的坐标、单位和气压公式。

## Galileo Nano 遥感特征

在已配置 PyTorch 的项目主环境中运行 `.\.venv\Scripts\python.exe tools\setup_galileo_runtime.py`，即可恢复固定版本的官方编码器、配置和许可证。安装器逐个校验文件的 SHA-256，已有且内容一致的文件可离线复核。验收命令为 `.\.venv\Scripts\python.exe -m pytest tests/test_galileo_plugin.py`。

## EcoData Engine 1.0 统一转换平台

Windows 用户双击 `start_ecodata_1_0.bat`，浏览器将打开 Streamlit。界面保留
“数据转换”，新增“模型数据准备”（CMAQ 辅助场景，非原生输入），统一完成自动识别、真实结构转换、时间/空间处理、融合、
模型需求匹配和结果导出。架构见 `docs/统一转换平台架构说明.md`，格式边界见
`docs/支持格式列表.md`。

1. Select Nearest, Bilinear, Conservative, Constrained QP or Peak-aware QP.
2. Select a 2.5 km or 5 km target resolution and an hour.
3. Click **Run conversion**.
4. Compare coarse input, transformed output and known reference truth.
5. Review errors, peak metrics and runtime below the figure.
6. Download the transformed NetCDF file or JSON evaluation report.

平台提供模型适配检查和自定义转换两种模式；P3 QP 对照实验保留在独立实验页。界面调用
现有 Pipeline，不包含另一套处理逻辑。通用 CF-NetCDF 示例配置位于
`examples/configs/cf_netcdf_generic.json`；真实 CMAQ 适配尚未完成。

完整中文说明见 `docs/中文操作说明.md`。

新增“格式与数据结构转换”页面：表格与规则网格转换、二维 HDF5 映射、GeoTIFF 读写、GeoJSON/Shapefile ZIP 读写、矢量栅格化和分类栅格多边形化。范围和限制见 `docs/格式结构转换说明.md`。2026-09-30 全量测试 103 项通过，记录见 `output/teacher_revision_02/regression.xml`。

## 模型需求库

`src/ecodata/models/profiles` 包含 24 个独立模型配置，传统 SWAT 与 SWAT+
分开维护。CMAQ、WRF、SWAT/SWAT+、WASP 和 MODFLOW 6 为重点配置，其余为
官方资料可追溯的基础索引。除 WASP 标为 `standardized_preprocessing` 外，
其余 profile 保持 `requirements_index`；CALMET SURF.DAT、传统 SWAT 天气、
WPS SST 和 CMAQ 辅助场景等专项转换均明确标注范围和未验证边界，不声称
可直接运行完整模型。模型清单见 `docs/model_library_catalog.md`。

CALPUFF、SWAT+、WRF、CAMx、CMAQ 的标准化预处理边界见
`docs/five_model_standardized_preparation.md`。

## P3.2 多尺度峰值保真改进

P3.2 保留普通 QP 与原始峰值感知 QP，并新增自适应平滑 QP、
自适应平滑＋可信峰值软约束 QP。运行完整可复现实验：

```powershell
python examples/tune_p32_training_cv.py
python examples/run_p32_experiment.py
```

训练侧交叉验证记录和 48 小时正式评估输出位于 `output/p3_2`。
参考真值与独立验证站只用于最终评估，不参与权重计算或参数选择。

# EcoData Engine · 模拟技术引擎

用于环境数据检查、时空对齐、多源融合与模型输入转换。桌面工作台支持 WRF、SWAT+、CAMx、CMAQ 和 CALPUFF 的相应工程任务。具体可处理的变量、输入条件和原生写回范围见[项目总交付报告](docs/EcoData%20Engine项目总交付报告.md)。

## Windows 启动

安装 Python 3.12 x64 后，在仓库根目录双击 `Start_PySide.bat`。首次运行会建立 `.venv` 并安装依赖。已有环境可用 `launch_platform.ps1` 启动。在线推荐使用本机配置的 `DEEPSEEK_API_KEY`。模型程序、权重和案例数据按具体任务配置。

## 协作和检验

团队通过 `main` 同步代码。新电脑克隆仓库，已有工作副本使用 `git pull --ff-only` 更新。[协作说明](协作更新说明.md)

- `src/ecodata` 包含工作台、公共算法及评价服务。
- `integrations` 包含模型专用转换实现。
- `examples` 和 `tests` 提供样例与回归检验。
- `docs` 包含科学约束、历史实验和验收记录。[WRF 工作流](docs/wrf_station_gap.md) · [公共流程验收摘要](docs/acceptance/wrf_public_bridge_20261128/acceptance.json)

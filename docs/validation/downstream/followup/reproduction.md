# 第二轮复现与验收记录

[返回复核目录](README.md) · [论文证据清单](../../environment_review/论文证据清单.md) · [PR #16](https://github.com/1775828095-ux/EcoDataEngine/pull/16)

## 阅读顺序

1. 看各任务的协议和逐例表。区分输入评价、模型读入、原生求解和与独立观测的误差。站点补缺实验不能替代空气质量模型求解。
2. 用对应版本和同一份输入复算。原评分、严重退化定义、独立留出和交付要求不变。在线聊天次数上限设为 0，复跑没有调用 DeepSeek。
3. 比较实际放行的值。回退时单列复核前候选、试用与默认方案。案例按流域、天气过程、污染过程和释放编号计数，同一过程的额外站时不增加案例数。

## 版本对应

本地实验记录使用左列编号。GitHub 提交元数据不同，已逐项比对 Git 目录对象，13 个版本的文件路径、模式和内容分别相同。点击中列可查看队友仓库提交。

| D 盘版本 | GitHub | 对应记录 |
|---|---|---|
| `e228712` | [e228712](https://github.com/1775828095-ux/EcoDataEngine/commit/e2287122fd19dab327b3bce8e126813772d882c1) | 修改前的对照版本 |
| `e4c73f8` | [791f600](https://github.com/1775828095-ux/EcoDataEngine/commit/791f600430e87f86868b1979e2a50ce12a8eb1bc) | 局部替换、组内补样、网格续算 |
| `e272b3f` | [c2fc125](https://github.com/1775828095-ux/EcoDataEngine/commit/c2fc12527c6a2ca01549f4531d23276488504f80) | 同名组边界修复、跨站复查 |
| `163f5d2` | [1074d24](https://github.com/1775828095-ux/EcoDataEngine/commit/1074d2474f41e22fc9e3f91c2dd7db6c7db82d36) | SWAT+ 两年复算、统一方案修复前对照 |
| `3901b6c` | [645b142](https://github.com/1775828095-ux/EcoDataEngine/commit/645b1427cb3c4ca2b4997c6c63d132f74cf776e5) | CAMx 连续 11 小时评价 |
| `a0b9333` | [958f193](https://github.com/1775828095-ux/EcoDataEngine/commit/958f193c5e63a2c76ca05e1138320750c389056f) | 非降水站点统一方案送审和七组对照 |
| `db6bf90` | [0b1f2db](https://github.com/1775828095-ux/EcoDataEngine/commit/0b1f2dbc95b650cd0dc2bc4ae5638773a21ceff7) | 地下水原生基线与井位筛查 |
| `18489d8` | [b51e883](https://github.com/1775828095-ux/EcoDataEngine/commit/b51e883265eaf293e23dfe6ccbb96748b85c2d3a) | 固定 IDW 与严重退化站日 |
| `d47c470` | [3ed4cd8](https://github.com/1775828095-ux/EcoDataEngine/commit/3ed4cd8aab3c9350a4914c061cf288da52e38119) | 逐日降水敏感性 |
| `35e167c` | [0a71c0d](https://github.com/1775828095-ux/EcoDataEngine/commit/0a71c0df0ca1f358da6a492f607fd8a91902fdd0) | 冻结网格复验、回读与发布顺序 |
| `2c2dadb` | [4e7eb10](https://github.com/1775828095-ux/EcoDataEngine/commit/4e7eb10db56da8f7746ee657b01f495cf747d188) | CAPTEX 时间和地面气象核对 |
| `08f5b37` | [39e229b](https://github.com/1775828095-ux/EcoDataEngine/commit/39e229b8bbf6180eba59bbb93ce9494f72bb5b6d) | CMAQ 清单及依赖修复、受体空间核对 |
| `47c3a8b` | [838d14b](https://github.com/1775828095-ux/EcoDataEngine/commit/838d14bfca5ce08c70fc3ca78543dea24262ad07) | PM₂.₅ 按实际分支重算的 448 组结果 |

## 本轮新增故障的复查

- **分组与交付**　[分组边界](README.md)、[统一方案送审](pm25/README.md)、[桌面复验](desktop_replay.md)分别记录故障、前后指标和独立复算方式。未通过确认的组仍回退。测试用的外推期不参与拟合、选型或决定交付。
- **CMAQ 本机工程**　缺少 run.csh 时，旧代码先访问启动脚本，两个非法清单用例均抛出文件错误。现先拒绝非模型配置和未解析的值，随后必须读取本机受控脚本并逐键核对。脚本缺失时明确报错，不跳过依赖或运行模型。另把非电力清单旧断言改为检查实际隔离的 33 个完整排放源及原因。
- **CMAQ 独立读入**　Python 3.13.9 实测旧版 PseudoNetCDF 3.4.1 调用了已移除的 unittest.makeSuite，导致 53 项中的 4 项失败。以独立目录使用 3.5.0 后 53 项全过。将 verification 与 pnc 的声明对齐，更新 requirements-verification.txt。保留旧交接环境快照和独立预处理环境，未覆盖用户虚拟环境。复现本轮验证请单独建环境，不要叠加固定到 3.4.1 的历史约束。
- **验证资料**　旧的 open_source_integration 示例目录未随仓库提供。已用仓库中的 [EPA 初始剖面](../../../../examples/ai_round1/cmaq/reference_format_only/ic_profile_CB05_CMAQ5.0.2.dat)核对读取，得到 101 个变量。克里金回归测试使用固定种子的合成网格、60 个训练站和 20 个留出站。它只测试接口、导出和数据隔离，不计入实测样本。

## 测试范围和环境

Windows x64，Python 3.13.9，pytest 9.2.0。数值库包括 NumPy 2.5.5、pandas 3.1.1、SciPy 1.18.1、xarray 2026.9.0、netCDF4 1.7.5.1.post1、h5netcdf 1.8.3。使用 SliceLine 0.3.1、scikit-learn 1.9.1、thegolem 0.5.0、GSTools 1.7.0、FloPy 3.12.0、pyproj 3.8.0。原始文件和运行环境另行准备。原始压缩包、逐时档案和大型网格保留在 D 盘，仓库只放脚本、明细和图表。

在源码根目录用 PowerShell 选择同一批 79 个测试文件。先将 MF6_LOCAL、CAPTEX_LOCAL、CAMX_WINDOW_DATA 分别指向[地下水工程](groundwater/README.md)、[示踪资料](captex.md)、[臭氧时段](window/README.md)对应目录。CAMX_PUBLIC_DATA、CAMX_TEST_DATA 指向本地基准档案，CAMX_RESTART_DATA 和 CAMX_FOLLOWUP_DATA 指向前两批[重启资料](../camx/restart_protocol.md)。缺少资料时请检查跳过项，部分归档重算只在指定数据目录后执行。

```powershell
$env:PYTHONPATH = "src;tools;tools/downstream"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONUTF8 = "1"
$env:ECODATA_DS_MAX_CALLS = "0"
$env:ECODATA_PNC_PYTHON = (Get-Command python).Source
$pattern = '^test_(batch015_monthly_site_ratio_and_weighted|group_delivery|grid_paired_release|registered_conversion|camx_mechanism_variants|camx_initial|camx_emissions|camx_boundary|downstream_|adaptive_group_sample|discovery_policy_review|group_risk_preservation|local_repair|local_opportunity|paired_|rain_daily_review|station_group|result_summary|rain_local_search|environment_review|swat_calendar|swat_forcing_coverage|swat_holdout_replay|camx_window|camx_restart|camx_reference48|wrf_published_audit|grid_replay|sampled_grid|streaming_deployment|streaming_fill_marker|frozen_publication|dynamic_regime|group_graph_trials|cmaq_|round1_ioapi_errors|round1_cmaq_regressions|open_source_engines)'
$tests = Get-ChildItem tests -File | Where-Object { $_.Name -match $pattern } | ForEach-Object { $_.FullName }
python -m pytest -rsf -q -p no:cacheprovider -o 'addopts=' @tests
```

较早的 573 项在工作目录及干净副本两次通过。补充 CMAQ 与空间覆盖检查后，08f5b37 的干净副本通过 754 项。各次测试包含重复项目，不能累加。

### 最终代码复跑

从 47c3a8b 单独解出干净副本，对应队友仓库 838d14b。**755 项通过，3 项跳过，0 项失败**，耗时 394.60 秒。8 条警告来自时间类型、CSV 读入及合规库的弃用提示。范围是上面的相关测试，未运行全仓库测试或重打安装包。

| 跳过项 | 数量 | 影响 |
|---|---:|---|
| CMAQ 外部原生工程实物 | 2 | 缺少 platform_exported_project.json 及其原始输入。垂直头差异和活动点源清单的真实工程验收仍待复测 |
| xESMF 两网格重映射 | 1 | 当前环境没有 xESMF。其原生后端不计入通过数量 |

另从该副本读取 11 份原始 EPA 压缩包，重做 64 个站的 7 种对照。[方法使用表](pm25/routes.csv)共 484 行，覆盖 448 组逐站结果，重新生成的 CSV 与提交内容逐字节一致。SHA-256 为 `af4849a57f4e9f6a5eccbc02b58b257e42937c84b564cf70428c82c70b0e303d`。随后将[对照图](pm25/routes.png)的 14 组候选与交付指标和原站点评分表独立核对，图像重建一致。

### 仍需补充的实测条件

1. SWAT+ 先配齐 2020 年真实沉降与独立流量资料，再扩展年份。WRF 需要新的区域或年份、按起报时刻可用的输入版本和未参与选择的观测，验证更长预报时效。
2. CAMx 应先取得 [得州 2019 工程](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/tx2019)及相应的访问权限，预先固定季节、过程和独立评价站。已有 2016 年过程只能检验一次订正的短时表现。CMAQ 原生跨模型复验另计。
3. MODFLOW 6 需要留出井的筛管、含水层及高程基准证据。CALPUFF 需要确认 AWRF 高空质量耦合风的解码、垂直坐标、地形和土地利用，再验证从 CALMET 到浓度输出的全过程。

原始输入及大型输出留在 D 盘 EcoDataEngine-7 下的 outputs/collab-followup 和 work/downstream-data-20261224。本轮新增运行目录为 outputs/collab-followup/round2。未提交原始观测包、用户凭据或求解器。

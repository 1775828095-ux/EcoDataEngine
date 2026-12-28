# WRF 原生开发预检和存档验证

已在 D 盘便携 Linux 环境完成 [2023 年 3 月、6 月、9 月三次起报](expansion.md)。每次都实际跑完 geogrid、ungrib、metgrid、REAL、WRF，再从该次 REAL 输出分别运行固定各半和[平台海温替换](retrospective.md)，每路均配到 6 站、3 个时次。见[首例结果场](single.svg)。三个过程均保留了海温改动，原始参数下近地层温度和风速却逐格不变。[另设物理诊断](physics.md)验证了原始设置之外的响应。

**正式融合验证仍为 0 例。** 前日资料时间不覆盖起报，同日资料包含未来信息。另核验 3 份已有 WRF 初始场与 NOAA OISST 的日期、网格和单位，2 份存档模拟结果可与沿海逐时气象站配对。所有数据均为开发预检，后续确认应另留天气过程。未调用在线推荐。

新增[起报前海温持续性检验](asof.md)，把海温观测日、文件生成和修订时间与起报时间分别核对，额外保留 12 月天气过程。三路统一启用第四辅助输入流，在同一组站点上检验 +3 h 气温和风速。该检验单独记账，原平台默认交付和正式验证计数保持不变。

新增[平台复核与默认交付检验](platform_protocol.md)。另取 2023 年 4 月、10 月、11 月三个起报，每次用同一批沿海站实测检验原始 GFS、固定各半和平台实际交付。历史浮标选出的 75% GFS 权重仅供试用，三个过程的默认工程均按复核结果保留 GFS。求解后逐格与单源一致。相对固定各半，默认气温误差 3 次降低，风速误差 2 次降低、1 次升高。实际采用平台增强并验证精度提升仍为 0 例。

## 预检结果

[约定与来源分组](protocol.md) · [输入和回读清单](case_inventory.csv) · [逐帧海温回读](archived_sst.csv) · [配对统计](archived_pairing.csv) · [源文件 SHA256](sha256.json)

| 案例及起报 UTC | 原始版本 | 无冰水格点 | 与前日海温匹配 | 初始 SST 与存档起报帧最大差值 | 存档气温 RMSE | 存档风速 RMSE |
|---|---|---:|---:|---:|---:|---:|
| W00 · 2000-01-24 12 | 3.1 | 2,018 | 1,982 | 0 K | 1.638 °C | 1.753 m/s |
| W08 · 2008-02-05 12 | 3.9pre#2 | 1,875 | 1,775 | 无预报输出 | — | — |
| W23 · 2023-03-31 00 | 4.5 | 1,979 | 1,800 | 0 K | 1.990 °C | 1.704 m/s |

- 只在初始场 `LANDMASK=0` 且 `SEAICE=0` 的位置核对 OISST。经度统一到 0–360°，查所在 0.25° 格点，摄氏度转 K。要求双方海温有效，剔除 OISST 报告正冰量的位置。冰量字段稀疏，空值没有作为无冰证据，无冰判定来自 WRF。内存中与背景各取一半时，上表匹配位置全部改变超过 0.00001 K。此项没有写回原工程，匹配位置也可能包括内陆水体。
- 复查 W00、W23 存档 `wrfinput_d01` 与 `wrfout_d01`。从起报至 +24 小时，每 3 小时一帧，两例各 9 帧。在起报时已匹配的格点上，每帧海温最大绝对差都是 0 K，陆海和海冰标记都未变化。18 帧只代表两个存档天气过程。W08 无预报输出，三例均缺对应的 `met_em`，无法验证 WPS 到 REAL 的传递。
- W23 每帧都有两处陆海标记从陆地变为水面，约在北纬 34.485° 西经 82.865° 和北纬 41.754° 西经 83.465°。另有 25 个格点从 +3 小时起每帧的海温与初始值相差超过 0.00001 K。它们在初始场均为 `LANDMASK=1` 且 `SEAICE>0`。两种差异都在预检匹配范围外，原因未定。[逐帧表](archived_sst.csv)中 `changed` 计范围内的变化，`changed_outside` 计范围外的变化，`changed_outside_land_ice` 是后者中初始陆地且有海冰的子集。
- 上表的 RMSE 只用 [NOAA GHCNh 说明表 3](https://noaa-ghcnh-pds.s3.amazonaws.com/hourly/doc/ghcnh_DOCUMENTATION.pdf) 所列第一批旧数据源的完整通过码 1、5。W00 有 5 站 40 个站次，W23 有 6 站 48 个站次。原定的空质量码组两例均没有合格配对，保留空结果。W00 另一站的两项数据都来自源 223，原筛选未纳入。排查后单列第二类来源的码 1（Good），W00 和 W23 分别配到 33 与 40 个站次。两种来源可能覆盖同一站时，不能相加或择优。W08 有观测，没有模拟场，不能计算误差。
- 图中每个时刻为同一批匹配站均值，表中为逐对误差的均方根。仅使用起报后 3 至 24 小时的 8 个时刻，图中 UTC 小时跨午夜。尚未逐站核验仪器高度，也不能排除旧驱动资料使用同源观测。

![WRF 存档与沿海站点同轴过程线](archive.svg)

## 原生求解和下一步

[Windows 便携环境和命令](portable.md) · [Linux 基线与输入清单](native.md) · [平台工程预检](retrospective.md) · [海温物理响应](physics.md) · [补充开发样本](expansion.md)

首次预检时本机缺少 WSL 发行版和 WRF/WPS 可执行文件。现已在 D 盘准备独立运行环境，详见[原生运行记录](native.md)。仓库 [SST 演示](../../../../src/ecodata/interface/wrf_runner.py) 只接受特定快照并运行 36 秒。W23 旧存档配套资料为 FNL，另存的 `v431_test_case.tar.gz` 实际起报为 2019-09-04 12 UTC，只有 metgrid 文件且首帧没有 SST。不能将这些资料称为本轮 GFS 三路试验。

后续按[协作要求](../../../../协作需求.md)在具备 [WRF/WPS 编译与运行环境](https://www2.mmm.ucar.edu/wrf/users/wrf_users_guide/build/html/compiling.html) 的 Linux 主机上预先选定新沿海过程。先运行 [GFS](https://gdex.ucar.edu/datasets/d084001/) 原始海温基线。固定其余输入，逐时核对 met_em、wrfinput 和起报帧，再运行固定对照和真实交付对照。只有原生输出、实测配对、独立性和实际海温写入证据齐全才进入正式计数。

[三路起报海温核对](readback.md)提供单源、固定、平台交付三套文件的回读命令及失败判定。该脚本只核对起报快照。读取器已解析三份真实存档初始场和两份对应起报帧，记录见本地 `pairs04/archive_snapshot_check.json`。仍缺通过正式准入的前日产品，不能以同日离线试验替代。存档、驱动、回读、物理诊断和便携环境的离线测试共 33 项通过。

## 复现

首次预检使用 `main@624a36f` 与 `f15b5f6` 的集成工作区。逐帧复查使用 `da075dd` 加本次脚本改动。脚本仅依赖 Python 3.11+、NumPy、netCDF4 和 Matplotlib。在仓库根目录设置 `$Source` 为本地资料目录，`$Out` 为尚不存在的结果目录。本轮在 D 盘 `Codex/EcoDataEngine-7/work/downstream-data-20261224/wrf` 下保留源文件及 `pairs04` 逐时配对资料。与首次预检 `pairs02` 比对，输入清单、配对统计、逐站逐时配对和源文件散列清单四个文件均逐字节相同。

1. 将 [2000 工程](https://www2.mmm.ucar.edu/wrf/src/data/real4jan00.tar.gz)、[2000 输出](https://www2.mmm.ucar.edu/wrf/src/data/wrfout_jan00.tar.gz)、[WRFDA 2008 样例](https://www2.mmm.ucar.edu/wrf/users/wrfda/download/testdata.html) 中的 `rc/2008020512/wrfinput_d01` 与团队原始 `severe_outbreak_2023_output.tar.gz` 放入同一目录。后者与[项目报告](../../../EcoData%20Engine项目总交付报告.md)记录的文件散列相同。
2. 下载 [NOAA OISST v2.1](https://www.ncei.noaa.gov/products/optimum-interpolation-sst) 表内各起报时间前一 UTC 日的 `oisst-avhrr-v02r01.YYYYMMDD.nc`，使用 [2023 文件示例](https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/202303/oisst-avhrr-v02r01.20230330.nc) 同一目录规则。按 [GHCNh 年度站点文件示例](https://noaa-ghcnh-pds.s3.amazonaws.com/hourly/access/by-year/2023/psv/GHCNh_USW00003822_2023.psv) 替换两处年份和站号，下载 3 年 × 6 站。数据会修订，复现时应核对散列。
3. 运行以下命令。逐站行包含 UTC、源坐标、配对偏差、距离、格点坐标、气温和风速。

```powershell
python tools/downstream/wrf_archive.py --source $Source --out $Out
python tools/downstream/wrf_plot.py "$Out/station_pairs.csv" "$Out/archive.svg"
python -m pytest tests/test_downstream_wrf_archive.py tests/test_downstream_wrf_readback.py tests/test_downstream_wrf_gfs.py tests/test_downstream_wrf_retro.py
```

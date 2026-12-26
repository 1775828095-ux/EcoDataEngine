# W23 原生开发预检

过程起报为 2023-03-31 00 UTC，终止为 03 UTC。先跑原始 GFS 路径，再从同一次 REAL 的初始场做[离线海温试验](retrospective.md)，不用站点结果选型。与已有存档共用天气过程，网格和驱动不同，不增加独立案例数。

## 运行结果

**原生单源运行 1 次。** [运行与回读记录](single.json)和[单源配对统计](single_metrics.csv)来自 `cycle02.tar`。geogrid、ungrib、metgrid、real、wrf 均退出 0，日志中均有完成标记。两份 met_em 文件各 29 层，WRF 输出包含 00、03 UTC 两帧，水平网格 60 × 60。使用 WRF 4.3.3、WPS 4.3.1、虚机内存 768 MiB 和 1 GiB 虚机交换盘。

- 两份 met_em 中均有 `SKINTEMP`，没有独立的 `SST` 或 `FLAG_SST`。[REAL 4.3.3 初始化代码](https://github.com/wrf-model/WRF/blob/v4.3.3/dyn_em/module_initialize_real.F#L3232-L3240)在未提供海温时用 `TSK` 填充 `SST`。本例两者全域相等，首份 met_em 中全部 2,251 个水格的 `SKINTEMP` 也与初始场 `SST` 相等。WPS 的 3 个第 21 类格点与 REAL 的湖泊掩膜吻合。
- 按 REAL 初始场固定 2,234 个前日 OISST 匹配点，其中湖泊 0 个。REAL 和两个输出时刻的海温在这些位置均相差 0 K，陆海和海冰标记无变化。此结果仅核对原始路径。后续试验在 REAL 之后改动初始条件，不能说明 WPS 已接收独立的海温场。
- 仅在 +3 h 核对 `T2`、`U10` 和 `V10`。沿用[质量码和配对规则](protocol.md)，旧来源通过组 6 站各 1 个时次，气温 RMSE 2.37356 °C、风速 RMSE 1.58120 m/s。补列来源组 4 个站次，空码组无配对，不合并。USW00013894 对应第 0 列，处于侧边界，本轮保留。REAL 日志还提示 8 个格点使用替代土壤类型，内陆湖泊缺少平均地表温度。正式试验须预先界定边界缓冲、选取新过程、核对站点独立性和仪器高度。不能与旧存档误差直接比较或据此推断融合收益。
- 首次 `cycle01` 在 ungrib 后停止。日志虽有成功标记，实际采用下划线分隔时间，两个中间文件仅 681.3 和 388.5 MiB。脚本原先只检查冒号命名。此次兼容两种命名，针对相同字段清单额外核对未压缩文件字节数。虚拟工作盘从 4.5 GiB 扩至 5 GiB 后复跑，同一输入得到两份 681.3 MiB 文件，并通过后续全部阶段。没有直接写盘错误日志，无法单独断定首轮大小异常的原因。两轮日志及归档均留在本地 `native`，成功归档 SHA256 为 `7e6c973713d8dc3d029140ba13dff934df9d14d3971713b251ebac5c1242dd97`。

![W23 原生预报场及六个站点的模拟减观测误差](single.svg)

## 环境与资料

程序、输入、索引、关键配置表和运行环境的散列见[输入与程序清单](native_inputs.json)。两次 GFS 下载合计 262,629,426 字节。

- 使用曼彻斯特大学 [UoMResearchIT/wrf-docker](https://github.com/UoMResearchIT/wrf-docker) 的 Linux amd64 镜像 `ghcr.io/uomresearchit/wrf-wps:4.3.3`。固定清单散列 `sha256:e0a381199e53050ddad3d5c4e0fa013bca51070066a29456c2d049d3d5591baa`，逐层比对清单中的 SHA256。程序来自该镜像，WPS 版本按镜像内 `WPS-run/README` 为 4.3.1。另下载的 WPS 4.7.0 源码只用于查阅。
- Windows 无可用 WSL 发行版。仅在 D 盘解包 [QEMU 11.2.0](https://www.qemu.org/download/)，使用 [Scoop 清单](https://raw.githubusercontent.com/ScoopInstaller/Main/master/bucket/qemu.json) 中的 SHA512 核对。WHPX 加速，2 个虚拟 CPU，虚拟机不联网，未安装 Windows 系统组件。内核与启动盘取自 [Debian 13 netboot](https://deb.debian.org/debian/dists/stable/main/installer-amd64/current/images/netboot/debian-installer/amd64/)，核对 [SHA256SUMS](https://deb.debian.org/debian/dists/stable/main/installer-amd64/current/images/SHA256SUMS)。使用选定的镜像程序、库及表，Debian 提供系统库和驱动。整个容器未直接运行。
- 从 [NCAR 地理资料页](https://www2.mmm.ucar.edu/wrf/users/download/get_sources_wps_geog.html) 下载[低分辨率必需地理包](https://www2.mmm.ucar.edu/wrf/src/wps_files/geog_low_res_mandatory.tar.gz)。原包 149,872,777 字节，SHA256 为 `cbdbcc43554d946a38cbce658b7d563afd7a2889f2c0735b8aa3f2206c7256e7`，读取 649 个文件，含 19 份索引。使用 `lowres` 进行工程预检。
- [NCAR GDEX d084001](https://gdex.ucar.edu/datasets/d084001/) 指向的 [NOAA GFS 公开镜像](https://registry.opendata.aws/noaa-gfs-bdp-pds/)提供同一 00 UTC 循环的 [f000 索引](https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.20230331/00/atmos/gfs.t00z.pgrb2.0p25.f000.idx)和 [f003 索引](https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.20230331/00/atmos/gfs.t00z.pgrb2.0p25.f003.idx)。每份选 28 个气压层和地表、近地层、土壤、对流层顶及最大风速层等共 171 条原始 GRIB2 消息。按源字节区间取回，核对消息长度、首尾标志、段落结构、起报时间、预报时效与 1440 × 721 网格。完整逐条清单、字节区间和散列保留在本地。GFS 表将 `TMP:surface` 映射到 `SKINTEMP`，不能自动将其记为独立的 WPS 海温字段。
- OISST 和 GHCNh 沿用[存档预检](README.md)中的前日海温和 2023 年 6 站文件。原始材料均留在 `D:/Codex/EcoDataEngine-7/work/downstream-data-20261224/wrf`，本轮原生资料与日志在其 `native` 目录。

## Linux 复现

当前 Windows 主机可直接按[便携环境说明](portable.md)核验 D 盘资料并在独立工作盘复跑，不需要安装 WSL。

在仓库根目录、准备好 Python 与 requests 的主机上执行。先将 `work` 设置为全新工作目录的绝对路径。运行环境应提供上述镜像的程序、动态库、`/WPS-run` 和 `/WRF-run`。将原地理包放入工作目录，解包后应有 `WPS_GEOG_LOW_RES` 目录。保留程序实际写出的文件名，部分编译版本会用下划线替代冒号。

```sh
repo="$PWD"
export EDE_WRF_DAY=20230331
python tools/downstream/wrf_gfs.py "$work"
cd "$work"
tar -xzf geog_low_res_mandatory.tar.gz
mkdir geogrid metgrid
cp /WPS-run/geogrid/GEOGRID.TBL.ARW geogrid/GEOGRID.TBL
cp /WPS-run/metgrid/METGRID.TBL.ARW metgrid/METGRID.TBL
cp /WPS-run/ungrib/Variable_Tables/Vtable.GFS Vtable
cp /WRF-run/*.TBL /WRF-run/RRTM_DATA /WRF-run/RRTM_DATA_DBL .
cp /WRF-run/RRTMG_LW_DATA /WRF-run/RRTMG_SW_DATA /WRF-run/ETAMPNEW_DATA /WRF-run/CAMtr_volume_mixing_ratio.SSP245 .
ln -s gfs.t00z.pgrb2.0p25.f000.wps.grib2 GRIBFILE.AAA
ln -s gfs.t00z.pgrb2.0p25.f003.wps.grib2 GRIBFILE.AAB
sh "$repo/tools/downstream/wrf_d01.sh"
```

[取数脚本](../../../../tools/downstream/wrf_gfs.py)默认处理此起报时刻，另接受[预先指定的两次起报](expansion.md)，每个日期需使用独立工作目录。[原生命令与参数](../../../../tools/downstream/wrf_d01.sh)采用 30 km 单域、61 × 61 网格边界、35 层、120 秒步长，固定海温更新选项 `sst_update=0`。每一步记录退出码、日志、成功标记和输出文件。

使用 Python 3.11+、NumPy 和 netCDF4 运行[回读脚本](../../../../tools/downstream/wrf_baseline.py)。`weather` 指向 OISST 和 GHCNh 所在目录，`result` 指向尚不存在的输出目录。第一项参数也可换成本机的 `cycle02.tar`。输出包含 `single.json`、`single_metrics.csv` 和逐站数据 `single_pairs.csv`。本机结果位于 `native/result01`。

```sh
python "$repo/tools/downstream/wrf_baseline.py" "$work" "$weather" "$result"
python "$repo/tools/downstream/wrf_field.py" "$work" "$result/single_pairs.csv" "$result/single.svg"
```

[绘图脚本](../../../../tools/downstream/wrf_field.py)另需 Matplotlib。图中标注为同一时刻匹配陆地格点的模拟值减站点观测值，底图为模型原网格，黑线沿陆海掩膜。

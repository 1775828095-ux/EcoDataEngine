# CAMx 公开基准工程与便携编译环境

2026-12-24 复查 [TCEQ 得州 2019 工程](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/tx2019)，本机访问 `amdaftp.tceq.texas.gov/TXO3/camx/dfw_hgb_fy26_s08/` 仍报 DNS 11001，备用域名 `amdaftp1.tceq.texas.gov` 也无法解析。[官方账户说明](https://amdaftp.tceq.texas.gov/user/index.php)允许浏览器免注册取少量文件，批量 SFTP 需注册。本次没有注册账户或变更系统配置。已取得 [7.20 与 7.40 官方源码和各自的版本文件](https://www.camx.com/download/source/)，7.20 的版本包并不包含得州排放、边界、气象、初始场及工程控制。

得州工程恢复访问后还应核对[项目专用的编译配置目录](https://amdaftp.tceq.texas.gov/TXO3/camx/dfw_hgb_fy26_s08/camx_code/)，包括 `camx.prm.noprob.txo3.gz` 和 TCEQ 专用 Makefile。当前 7.20 使用通用发布版的 `camx.prm.v7.20`，不能证明得州工程的容量与编译选项已经匹配。

## 公开案例

[官方 7.40 两日测试](https://www.camx.com/download/camx-test-case/)使用美国 EPA 2016 平台，起报 2016-06-10 00 UTC，主网格 36 km，嵌套网格 12 km，20 层，第二天重启。保留原始化学和物理配置。这里只完成了主网格首小时求解和同域 EPA 站点配对。它不计入得州 2019 的三个污染过程。

数据位于 `D:/Codex/EcoDataEngine-7/work/downstream-data-20261224/camx`，下文记为 `$Camx`。本地大文件不进仓库。[源文件清单](archives.csv)的 `source` 均相对 `https://www.camx.com/getmedia/`，含压缩包字节数与本次下载 SHA-256。8 个归档共 3,688,123,326 字节，含上次取得的官方参考输出。三份测试输入包合计 3,221,116,087 字节。

| 本地相对目录 | 内容 | 文件数 | 解压字节 |
|---|---|---:|---:|
| public740/met | 气象、下垫面、垂直扩散 | 16 | 1,916,059,792 |
| public740/emiss | 网格排放 | 16 | 1,441,303,072 |
| public740/ptsrce | 点源排放 | 6 | 6,808,033,680 |
| public740/icbc | 首日初始场、两日边界 | 3 | 590,992,344 |
| public740/inputs | 7.40 化学参数、光解、臭氧柱 | 31 | 7,130,901 |

`public740/runfiles` 放原始控制脚本，`reference740` 放两天两网格参考逐时平均浓度及模型日志。仅从其他输入包取初边界和点源，化学参数及控制统一从版本专用包取。核对原始 NetCDF 时发现两处需要保留的条件。

- `icbc/ic.36km.20160610.nc` 中 O3 标为 `mol hr-1`。7.40 原版 `IO_NCF/ncf_readcnc.f` 读气相浓度时按 ppm 换算。保留原文件，不按该属性换算或订正。用它开展实测订正前需向提供方核对，不能套用至 `avrg` 逐时平均结果。
- 首日 othpt、ptnonipm 和 pt_oilgas 三份点源的 `TFLAG` 日期分别为 2016-06-07、06-07 和 06-11。官方控制脚本设 `Ignore_Emission_Dates = .true.`，`CAMx/readnml.f` 与 `IO_NCF/ncf_readpt.f` 使用该配置。保留原始设定，只用于官方基准复现，不宣称排放与实测同日。

## 复现

[编译准备脚本](../../../../tools/downstream/camx_setup.py)需要 Windows x86-64、Python 3.11 以上及本机环境已有的 `backports.zstd`。运行与读取另用项目的 NumPy、pandas、pyproj、xarray 及 NetCDF 后端。先阅读 CAMx 源码包的 LICENSE。新机器选空目录，下载前预留至少 20 GB 数据和运行空间。本机已有归档和解压目录可直接做 `verify` 和 `probe`。按操作分开执行，前一步异常时先修复。

```powershell
$Camx = 'D:/Codex/EcoDataEngine-7/work/downstream-data-20261224/camx'
$Python = 'D:/Codex/EcoDataEngine-7/EcoDataEngine/.venv/Scripts/python.exe'
$env:TEMP = $env:TMP = $env:TMPDIR = $env:MPLCONFIGDIR = $Camx
$env:PYTHONPATH = 'src'
$env:ECODATA_DS_MAX_CALLS = '0'
& $Python -B tools/downstream/camx_setup.py fetch --root $Camx
& $Python -B tools/downstream/camx_setup.py verify --root $Camx
& $Python -B tools/downstream/camx_setup.py runtime --root $Camx
& $Python -B tools/downstream/camx_setup.py unpack --root $Camx
& $Python -B tools/downstream/camx_setup.py probe --root $Camx
& $Python -B tools/downstream/camx_setup.py build740 --root $Camx
& $Python -B tools/downstream/camx_setup.py build720 --root $Camx
```

- [Cygwin 包清单](cygwin.csv)来自 `https://mirrors.kernel.org/sourceware/cygwin/x86_64/setup.xz` 的 2026-12-24 版本，记录 78 个包、106,989,508 字节及 SHA-512。本机同时使用中科大镜像，逐包校验。镜像下架旧版时可将对应的原始包放入 `cyg-pkgs` 复用。仅在专用 `cyg` 目录解开编译与运行所需的文件，不启动安装程序、安装脚本或系统服务。所含旧版运行库仅用于本地模型离线读文件。
- 使用 Cygwin 3.6.12、GNU Fortran 14.4.0、Make 4.4.1、NetCDF C 4.10.1 和 Fortran 4.6.1。脚本将与版本一致的 `camx.prm` 放入 Includes，用原版 Makefile 分别构建 `modules` 和 `model`，单进程，无 MPI/OpenMP，`NCF=NCF4_NC`，链接栈预留 512 MiB。7.20 补 GNU Fortran 的 `-fallow-argument-mismatch` 兼容选项，7.40 Makefile 已自带。保留编译期参数类型不一致等警告，不改模型源码。日志见 `build720.log`、`build740.log`。
- 8 个官方包及 78 个 Cygwin 包校验通过。小程序 `probe_camx.f90` 编译并链接两套 NetCDF 库，退出 0。读取 `camx.3d.36km.20160610.nc` 得到 158 列、91 行、20 层、25 时次。2016-06-10 00 UTC 第 71 列、第 22 行、第 1 层温度为 300.624542 K（Fortran 一基），另用 Python 直接读取为 300.62454 K。详见 `probe_camx.log`。
- 两个版本编译、链接及 Cygwin 依赖检查均退出 0。为便于 Windows 运行，将原始目标文件按原内容复制为 `src.v<版本>/CAMx.v<版本>.noMPI.NCF4.gfortran.exe`。本机哈希用于追溯，编译时间等差异可令重编译哈希变化。原版未消除的数组下标、参数类型和秩警告保留于日志。使用程序前让该进程可访问 `cyg/bin` 下的 DLL，运行脚本已为子进程设置。

| 版本 | 字节数 | 本机可执行文件 SHA-256 | 编译器 Warning 行数 |
|---|---:|---|---:|
| 7.20 | 4,898,450 | `f3ae0d3cd007dade121ef649402f63cf0735bb461a09ba2886ad8c289ecacc08` | 883 |
| 7.40 | 5,074,864 | `b239f3c4b18a672efdb8e40841949dd26924c30da03fc2878f723ffe9692bf2e` | 633 |

用 f90nml 读回首日和次日控制，首日从初始场起报，次日从前一天的 `.inst` 和 `.finst` 文件重启。首日双网格共 24 份输入、5,414,284,053 字节。首日主网格单独检查涉及 16 份输入、4,387,510,393 字节。两份逐文件哈希和头信息保存在 `public740/preflight`，这里只确认实际文件和预定控制，求解器读入仍需运行日志。

## 运行与核对

[原生运行脚本](../../../../tools/downstream/camx_public.py)只展开 SHA-256 一致的官方 noMPI 脚本中的控制文本，按目录调整文件路径。首小时检查仅将首日截止改到 01 UTC，内存需求仍接近完整双网格。两日命令保持原始时段，每次指定新目录。首小时通过不能替代完整两日复现。

```powershell
& $Python -B tools/downstream/camx_public.py --root $Camx --name master-repro --first-hour-check --master-only --watch-memory
& $Python -B tools/downstream/camx_public.py --root $Camx --name check01 --first-hour-check --watch-memory
& $Python -B tools/downstream/camx_public.py --root $Camx --name baseline01 --watch-memory
$env:CAMX_PUBLIC_DATA = $Camx
& $Python -B -m pytest -q -p no:cacheprovider -o addopts='' tests/test_downstream_camx_public.py
```

本机可选 `--watch-memory` 在启动前要求物理可用内存和进程可提交余量各至少 5120 MiB，启动后每 0.25 秒检查，任一降至 2048 MiB 即中止当前子进程并记录失败。这是本机运行保护。单独使用 `--first-hour-check --master-only` 可去掉嵌套配置和对应输入，仅试运行主网格，网格条件改变时不计算与双网格参考值的误差。

`public740/runs/<名称>` 保存逐日 CAMx.in、控制台输出、原生结果和 `run.json`。逐日核对输入路径、哈希、实际退出码、完成标志及各网格 O3 文件时段、形状、层次、单位和有限值。双网格时按小时在同网格上计算与官方参考结果的 RMSE 和最大绝对差（ppb）。完成标记仅代表通过运行和文件检查。没有以参考输出作为实测或初始场。

### 本机运行记录

各次均使用同一 7.40 程序、主网格和首小时控制，日志和收据分别在 `public740/runs/master01` 至 `master05` 下。GNU size 测得程序 BSS 静态区为 1,524,690,364 字节，缩短模拟时段不能消除这部分内存需求。首轮后将启动条件从 4096 MiB 提至 5120 MiB。第三轮后调整同机任务时序，并将预留内存从 2560 MiB 改为 2048 MiB。下表中内存按物理可用量、进程可提交余量排列，单位均为 MiB。

| 记录 | 启动前 | 最低余量 | 退出码 | 结论 |
|---|---:|---:|---|---|
| master01 | 4181 / 4381 | 2658 / 2407 | 1 | 读取控制后触发保护 |
| master02 | 6021 / 6222 | 4516 / 2556 | 1 | 00:36 触发保护 |
| master03 | 6002 / 6093 | 4464 / 2512 | 1 | 00:36 触发保护 |
| master04 | 5730 / 3686 | — | 未启动 | 可提交余量不足 |
| master05 | 6004 / 6091 | 4540 / 3606 | 0 | 5 步完成 00:00 至 01:00 UTC |

`master05` 实际运行约 107 秒。原生日志确认 CB6R5、22 个输入单元打开、5 个主网格积分步和 `END SIMULATION`。首层 O3 逐时结果含 14,378 个格点，范围 0 至 81.167802 ppb。`CAMx.v7.40.36.12.20160610.avrg.grd01.nc` 的 SHA-256 为 `5a4b390df2195cd611830c26d6a6b1fed7ca8d5accba9157853ae5db9c11e8cc`。完成的是原始主网格首小时，双网格与第二日重启未运行。

## 2016 年首小时的实测对照

使用 EPA AQS 的 [2016 年逐时 O₃ 归档](https://aqs.epa.gov/aqsweb/airdata/hourly_44201_2016.zip)和[字段说明](https://aqs.epa.gov/aqsweb/airdata/FileFormats.html)。原始 ZIP 为 69,752,136 字节，SHA-256 为 `241515ed36c0b61381dd7b5086c319f1e43928adfe7e515fed5579d88e835b44`。归档后续若有更新需重新审查版本。[配对脚本](../../../../tools/downstream/camx_aqs2016.py)核对原生完成收据、退出码、日志和结果哈希。以 GMT 起始时刻选 2016-06-10 00:00 至 01:00 UTC 的完整小时。筛选 44201、POC 1、FEM/FRM、空 Qualifier、ppm、有效坐标以及有限值，剔除重复站和时次。O₃ 模拟值取逐时平均首层，ppmv 和实测 ppm 均乘 1,000。

将 NAD83/WGS84 原角度投至 CAMx 6,370 km 球面的 Lambert 正形圆锥网格。使用文件给定的原点、标准纬线和格距反查二维经纬度中心，取站点所在单元，排除域外及最外圈。忽略两种基准的细微角度差，格界附近存在定位不确定性。1,267 行中 1,151 站合格，7 站在域外，边界圈 0 站。按站点等权计算，偏差为模式减实测。见[分区结果](public2016_regions.csv)和[州及特区 FIPS 结果](public2016_states.csv)。一个格子同时有得州和邻州站点，分区格数相加比去重后多 1。

| 范围 | 站数 | 格数 | 实测均值 ppb | 模拟均值 ppb | 偏差 ppb | MAE ppb | RMSE ppb |
|---|---:|---:|---:|---:|---:|---:|---:|
| 全域 | 1,144 | 837 | 45.983 | 52.085 | +6.101 | 10.102 | 12.716 |
| 其中得州 | 56 | 44 | 50.125 | 56.629 | +6.504 | 9.816 | 12.844 |
| 其余区域 | 1,088 | 794 | 45.770 | 51.851 | +6.081 | 10.117 | 12.709 |

这是同一份原始方案首小时的回顾性配对。站点观测来自外部 AQS 归档，无法确认官方工程的历史定标是否用过这些站点。首小时容易受初始场影响。不能从中推断预报泛化性能、日峰值或输入订正增益。

### 起报前分组

在查看全站原始基线后、提取前一小时分组观测和制作任何候选场前，记录[校正检查方案](initial_review_2016.md)。SHA-256 按 LF 换行计算为 `2f7dd6afa529f8329e432c51628017e9e9a34cb5273ec6a73dd7223044cc392b`。按 36 km 格点冻结，开发、复核与评价组互斥。此次检查不具备盲测条件。

2016-06-09 23:00 至次日 00:00 UTC 共 1,261 行，1,145 站合格，7 站在域外，无站点发生坐标变更。1,138 个域内站中，开发 654 站、491 格，复核 248 站、165 格，其余前一小时留出格数据不进入校正或复核。后一个完整小时只看留出格的原方案，[237 站、178 格](public2016_heldout.csv)，偏差 +4.953、MAE 9.606、RMSE 12.185 ppb。得州子集仅 8 站、7 格。没有生成、选择或运行校正候选。缺少起报前一小时的原生均值背景或经科学复核的时间转换方法，不能把历史小时平均直接写入起报瞬时场。

### 复现

新运行用 `master-repro`，本机证据用 `master05`。以下脚本可单独运行，输出目录及探测文件均须新建。完整观测行只保存在本地。分组目录中只为开发与复核保留前一小时，只为留出评价保留后一小时。复核人按 `scope.json` 中的 SHA-256 检验各组 CSV 和原运行收据。

```powershell
$Run = "$Camx/public740/runs/master-repro"
$Archive = "$Camx/checks/hourly_44201_2016.zip"
if (-not (Test-Path -LiteralPath $Archive)) {
    New-Item -ItemType Directory -Path "$Camx/checks" -Force | Out-Null
    Invoke-WebRequest -Uri 'https://aqs.epa.gov/aqsweb/airdata/hourly_44201_2016.zip' -OutFile $Archive
}
& $Python -B tools/downstream/camx_aqs2016.py --run $Run --archive $Archive --output "$Run/aqs"
& $Python -B tools/downstream/camx_aqs2016.py --run $Run --archive $Archive --prior-split --output "$Run/predefined"
& $Python -B tools/downstream/camx_probe_initial.py --run $Run --output "$Run/platform_initial.json"
& $Python -B -m pytest -q -p no:cacheprovider -o addopts='' tests/test_camx_mechanism_variants.py
```

## 初始场平台预检

[只读探测工具](../../../../tools/downstream/camx_probe_initial.py)通过工程检查接口重新核对控制与全部依赖的哈希，核验两份官方化学表，并将原件与自身交给完整替换流检查。CSV 空表头只探测机制判断顺序，缺少完整字段配置时预期拒绝，不是候选场试验。探测不启动平台求解器。

### 原版本记录

在工作树的适配器修正前，`master05/platform_initial.json` 记录 16 份原始输入通过平台依赖检查。平台登记的 Linux 求解器路径不存在，哈希与本机便携程序不同。本次原生计算使用独立运行脚本。原版 `tests/test_camx_mechanism_variants.py` 为 6 项失败、12 项通过，见数据目录 `pytest-camx-variants.log`。初始场、边界及网格排放在两种投影的 COMPLX 测试均受限。

- 对[官方 7.40 版本包](https://www.camx.com/getmedia/v7.40.specific.inputs.260801.tgz)逐行比对。`CB6r5_CF3_SIMPLE_NoEvap` 的 CHEMPARAM 哈希为 `e83131c8ca7dc5c7fcc636740577ba4e36eee813f627c977eb328aaf05a76854`，`CB6r5_CF3_COMPLX` 为 `281afaab09021fd6c500844254ed683c131e6305c5b0b54a9aec54dceb219f36`。各有 384 行，只有第 5、6 行的有机颗粒物化学开关及说明不同。98 种气体和 18 种气溶胶记录顺序相同且与适配器集合一致。可为这两个名称共用格式核验，转换报告应保留输入实际机制。不能以格式相同为由替换物理机制。
- 未改动的初始文件 `icbc/ic.36km.20160610.nc` 哈希为 `93f57e7af295b031f67ae6973789ced8bfb3cd607a2c6b57c0610d76c271d7df`。原版 `compatible_netcdf` 用该原件与自身比较就报“替换流含缺失、非有限或负值：X”。X、Y 单位 km，最小值分别为 −2,538 和 −1,854.00012，经度也有负值。坐标、时标、层高和地形应逐值保持原样。浓度仍须拒绝负值、缺测及无穷值。
- 原件 65 个变量。`VAR-LIST` 的 57 项含 4 维层高 z、表内 38 种气体与 7 种颗粒物，以及 `BNZA CH4 HCN ISP MECN POA SOA3 SOA4 TOLA TRP XYLA` 共 11 项表外字段。完整替换不能删掉、补零或凭名称重新分配这些字段。
- O₃ 的形状为 1 × 20 × 91 × 158。时标从 2016162 的 00:00 至 06:00，变量属性写作 `mol hr-1` 和 `O3 emissions`，与 7.40 源码 `IO_NCF/ncf_readcnc.f` 中的气相浓度读取约定存在冲突。保留原值和原单位，未推断可写单位。需工程方确认初始量定义、映射与历史时段约束方法，再由独立复核确认可接入的组分。格式预检通过本身不足以放行校正。

### 格式修正后复测

本轮适配器与完整流检查修正后，`master05/platform_initial_recheck.json` 记录相同的 16 份原始依赖。COMPLX 不再因机制名被拒绝。仅提供表头的探针继续因缺少 source 元数据停止，符合预期。原件与自身比对通过，56 项浮点数据字段，0 项改变。分别在独立测试副本中把 X、z 或 O₃ 的首元素加 0.01，前两项因网格坐标或层高变化而被拒绝，O₃ 因原单位 `mol hr-1` 未获核验而被拒绝。原件哈希未变。测试副本未接入模型。

三个下游测试文件与原有 `test_camx_mechanism_variants.py` 合跑共 46 项通过（28 项下游，18 项机制），日志为 `pytest-camx-recheck.log`。可选 `pseudonetcdf` 插件因该 Python 环境缺少 `unittest.makeSuite` 发出一条警告，所用 NetCDF 数据已正常读出。这里只确认了格式与拦截行为。未将此前提及的表外字段自动映射成已登记物种，未确认可交付的校正初始场。


### 2016 年起报时刻、网格和臭氧物质量复核

对已完成的 master05 运行及冻结 AQS 分组执行以下命令。输出目录须为新目录。该步骤只读取旧运行，保留原件，并生成单独的诊断文件。

```powershell
python tools/downstream/camx_initial_audit.py --run <master05路径> --output <诊断目录>
```

- **时刻**　核对 16 份依赖的哈希、控制文件、各物种的起止标记及原生执行日志。CAMx 在 2016-06-10 00:00 UTC 读入瞬时初值。06:00 是记录区间的结束标记。开发 654 站、复核 248 站是前一小时平均，评价 237 站是后一小时平均。只有后一组能与同一小时输出直接比较。三组均不能直接写成起报瞬时观测。
- **网格**　36 km 主网格有 14,378 个格点。初始文件的辅助经纬度有 14,220 个格点与投影中心相差超过 10 米。同刻气象和首小时原生输出的超差数均为 0。初始文件的投影 X、Y 与气象和输出相差小于 1 米，20 层高度与起报气象一致。诊断文件按模型实际使用的行列位置附上气象经纬度，不能据此证明原始生产程序的空间插值正确。
- **单位**　按 CAMx 7.40 气体读取、投影面积修正、气象和层厚重算内圈起报 O₃ 物质的量。以 ppmv 解释得到 297,333,058,929 mol，按输出精度舍入后与原生质量收支首项 2.9733E+11 mol 一致。这能核实求解器的数值解释。生产文件仍声明 mol hr-1，且标记为 MOZART2CAMx 4.0。[公开转换工具](https://www.camx.com/download/support-software/) 的 4.2 版本无法独立证明旧版转换过程。原工程可继续核验，存在单位、时刻或网格冲突的臭氧初值禁止更换。
- **产物**　evidence.json 保存诊断证据。solver_ozone.nc 逐值保持原始 O₃，包含核验后的主网格坐标和瞬时时标，无原生 INITIAL 标识。该副本仅供检查，不可作为已验证的融合输入。

[得州 2019 官方工程入口](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/tx2019) 的 Release 3 资料需要另行取得。本次访问官方数据服务器时 TLS 连接中断，尚未取得完整的运行控制、初边界条件、气象和排放。2016 年诊断不计入 2019 年融合实验。

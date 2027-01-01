# 本机便携 WRF 环境

[Windows 启动脚本](../../../../tools/downstream/wrf_portable.py)复用已核验的 D 盘环境，支持单源运行和 REAL 之后两套 SST 输入的回算。它需要已可用的 WHPX 和本机资料目录，未安装系统服务、WSL 或容器引擎。其他主机可用 [Linux 命令](native.md)。

在仓库根目录打开 PowerShell。先指定已有 Python 和资料目录。下面的临时目录、绘图缓存与执行结果都在资料盘上，官方工程入口在本机离线处理，限制数值库线程以控制 Windows 提交内存。

```powershell
$python = 'D:/Codex/EcoDataEngine-7/EcoDataEngine/.venv/Scripts/python.exe'
$weather = 'D:/Codex/EcoDataEngine-7/work/downstream-data-20261224/wrf'
$native = "$weather/native"
$env:TEMP = $weather
$env:TMP = $weather
$env:TMPDIR = $weather
$env:MPLCONFIGDIR = "$weather/mpl"
$env:XDG_CACHE_HOME = "$weather/cache"
$env:PYTHONPATH = 'src;integrations/existing_air'
$env:ECODATA_DS_MAX_CALLS = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
& $python -B tools/downstream/wrf_portable.py check $native
```

`check` 校验[环境清单](portable.json)。清单包括 QEMU 目录内文件的相对路径与内容 SHA256 合并散列、Debian 内核、启动盘、模块、程序归档和本地虚拟磁盘。检查通过只表示相应文件未变，实际运行还需要 Windows 虚拟化、内存和空间。清单中的 `work.qcow2` 保存地理资料、表、程序、库和此前开发过程的中间文件。脚本只读挂载它，仅引用地理目录、运行表和程序库。运行时的气象驱动、初始场和边界从本次输入包送入全新的工作盘。

首轮 W23 回算的两个变体经本脚本独立重跑，结果保存在 `native/portable01`。核对[首次运行的散列](retrospective.json)，两路的 `namelist.input`、`wrfinput_d01`、`wrfbdy_d01` 和两帧 `wrfout` 文件都与首次逐字节一致。

本机 QEMU 日志提示无法启用嵌套虚拟化。本次来宾仅运行 Linux 程序，无嵌套需求。另有 xarray 枚举可选 `pseudonetcdf` 读取器时提示 Python `unittest.makeSuite` 缺失。实际 WRF 文件经 netCDF4 回读，平台入口及输出复核均完成。本次没有更换全局 Python 或系统组件。

完整单源复跑 `portable02` 使用 2.5 GiB 私有工作盘。ungrib 报告完成后，中间文件核验未通过，未运行 metgrid。ungrib 先写入 PFILE，再生成 FILE，清理前两类文件可能同时存在。扩至 4 GiB 后，`portable03` 的两份 FILE 各为 714,349,024 字节，五阶段全部通过。两个参数文件、地理场、两份 met_em、初始场、边界和预报输出与 [cycle02](single.json) 逐字节相同，详见[重跑核对清单](repeated.json)。两次失败都保留原始归档和日志，无法仅凭日志断定唯一失败原因。

指定起报日。原有开发过程可选 20230331、20230630、20230930。20231231 单独用于[起报前海温检验](asof.md)，不要把它混入开发选型。每次重跑都新建输出目录。对于已有资料直接使用本地副本。缺失的 GFS 和 OISST 文件可以用 [GFS 脚本](../../../../tools/downstream/wrf_gfs.py)和[海温脚本](../../../../tools/downstream/wrf_oisst.py)获取，站点文件见[资料说明](README.md)。

```powershell
$env:EDE_WRF_DAY = '20230331'
$day = $env:EDE_WRF_DAY
$previous = [datetime]::ParseExact($day,'yyyyMMdd',$null).AddDays(-1).ToString('yyyyMMdd')
$source = if ($day -eq '20230331') { $native } else { "$native/$day" }
$result = "$native/repeat-$day-$([guid]::NewGuid().ToString('N'))"
function Invoke-WrfStep {
    & $python -B @args
    if ($LASTEXITCODE -ne 0) { throw 'WRF step stopped. Check the log and retained files.' }
}
Invoke-WrfStep tools/downstream/wrf_portable.py single $native $source "$result/single"
Invoke-WrfStep tools/downstream/wrf_baseline.py "$result/single/run.tar" $weather "$result/baseline"
Invoke-WrfStep tools/downstream/wrf_retro.py prepare "$result/single/run.tar" "$weather/oisst-avhrr-v02r01.$previous.nc" "$source/oisst-avhrr-v02r01.$day.nc" "$result/inputs"
Invoke-WrfStep tools/downstream/wrf_portable.py retro $native "$result/inputs" "$result/retro"
Invoke-WrfStep tools/downstream/wrf_retro.py score "$result/single/run.tar" "$result/inputs" "$result/retro/run.tar" $weather "$result/metrics"
```

如需复现[第四辅助流物理诊断](physics.md)，继续使用同一份基线。以下步骤单独记账，不改动平台工程。

```powershell
Invoke-WrfStep tools/downstream/wrf_update.py seed "$result/single/run.tar" "$result/inputs" "$result/updated"
Invoke-WrfStep tools/downstream/wrf_portable.py update $native "$result/updated" "$result/updated/model"
Invoke-WrfStep tools/downstream/wrf_update.py verify "$result/single/run.tar" "$result/inputs" "$result/updated/model/run.tar" $weather "$result/updated/metrics"
```

单源与回算串行运行。每次先检查本机可用物理及提交内存均至少 3 GiB，结果盘剩余空间至少 6 GiB。程序核对 GFS 两时效的循环、清单、消息数量和散列，回算只读取两个变体的初始、边界和参数文件。可选参数 `--wait-resources 480` 在内存不足时最多等待 480 秒，每 5 秒复查。默认不等待，两次内存检查的标准均不变。每次使用 2 个虚拟 CPU 和 768 MiB 内存。来宾无网卡或主机目录共享，不传入物理设备。工作盘与交换盘均为本次新建的临时文件。退出后保留独立 `run.log` 和 `run.tar`，请检查日志中的 `GUEST_EXIT=0` 和回读脚本的各阶段记录。按[回算限制](retrospective.md)解释结果。

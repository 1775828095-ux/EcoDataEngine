# WRF 起报前海温试验预注册

在读取 12 月驱动和配对观测前固定。开发过程为 2023-03-31、06-30、09-30，新增检验过程为 2023-12-31。沿用美国东海岸单域 WPS，00 UTC 起报，+3 h 对同一批沿海站点按原有三类质量码分别评分。气温为主指标，10 m 风速为辅助指标。各周期独立报告，缺文件、缺测或求解失败均不得用其他日期替代。

三路均启用 SST_UPDATE=1，SST_SKIN=0，使用第四辅助流。只改变海温，保留原始 WPS、边界和陆海掩膜，按原有物理复核检查 REAL、辅助流和输出。按第 16 个先行 UTC 日的 NOAA OISST 最终版，核实覆盖结束、生产和最后修改时间均早于起报，不推断其实际公开发布时间。固定一条海温持久性假设，将这份历史观测维持至 +3 h，不改源时间。三路分别是 GFS、与历史海温等权融合、历史海温替换。后两路只处理相同无冰海洋有效格点。不得按站点误差挑选或更换权重。海温场传递、近地层响应和预报精度分开评定。

此项可检查起报后信息泄漏和下游响应。OISST 的实际分发时间、站点在上游同化中的独立性、平台自主选型和正式预报泛化仍需另行举证。独立检验只有一个天气过程，不能据此声称普遍有效。

## 保留原标准后的结果

四次均完成三路求解，辅助流在两个时刻的支持区域海温与各自目标逐格一致，边界变量没有改变。表中每项误差依次为 **GFS 对照 / 固定各半 / 持续海温替换**。只列原有完整通过码的 6 个站，均为 +3 h。格数为固定各半相对同配置 GFS 的变化数量。

| 起报日 UTC | 海温变化格数 | 气温响应格数 | 气温 RMSE（°C） | 风速 RMSE（m/s） |
|---|---:|---:|---:|---:|
| 2023-03-31 | 2234 | 3493 | 2.37356 / 2.32435 / 2.33594 | 1.58120 / 1.59398 / 1.62282 |
| 2023-06-30 | 2234 | 3555 | 2.10152 / 2.12161 / 2.14673 | 1.51861 / 1.46209 / 1.43808 |
| 2023-09-30 | 2234 | 3563 | 1.91541 / 1.91632 / 1.91389 | 1.23959 / 1.25357 / 1.27204 |
| 2023-12-31 | 2233 | 3580 | 2.73726 / 2.73282 / 2.73174 | 0.61880 / 0.62662 / 0.63273 |

12 月有 2,234 个可配对海格，其中一个在写入精度下两源值相同，实际改变 2,233 个。固定各半在这次留出过程中让气温 RMSE 降低 0.00444 °C，风速 RMSE 增加 0.00782 m/s。6 月则气温变差、风速改善。两项指标对海温都有响应，改善方向随天气过程变化。保留全部结果，不因检验期表现重选方案。未计入平台正式交付验收。

[全部质量组与响应格数](asof_metrics.csv) · [起报、输入和输出证据](asof_runs.json)。三路逐站核对了相同站号、时刻、观测、网格位置，并用逐站配对重新计算两项误差。不同质量组允许观测重叠，不能合并计数。

## 复现

使用[便携环境](portable.md)的 PowerShell 环境变量和 `Invoke-WrfStep`。先准备同一组 6 份 NOAA GHCNh 2023 年站点文件。每个起报日只运行下面的步骤，避免误调用开发阶段的同日海温分支。

```powershell
$root = "$weather/asof-$([guid]::NewGuid().ToString('N'))"
foreach ($day in @('20230331','20230630','20230930','20231231')) {
    $env:EDE_WRF_DAY = $day
    $out = "$root/$day"
    $date = [datetime]::ParseExact($day,'yyyyMMdd',$null).AddDays(-16).ToString('yyyyMMdd')
    $sst = "$root/oisst/oisst-avhrr-v02r01.$date.nc"
    Invoke-WrfStep tools/downstream/wrf_asof.py fetch "$root/oisst"
    Invoke-WrfStep tools/downstream/wrf_gfs.py "$out/forcing"
    Invoke-WrfStep tools/downstream/wrf_portable.py single $native "$out/forcing" "$out/single" --wait-resources 480
    $source = "$out/single/run.tar"
    Invoke-WrfStep tools/downstream/wrf_asof.py prepare $source $sst $out
    Invoke-WrfStep tools/downstream/wrf_portable.py update $native "$out/updated" "$out/model" --wait-resources 480
    Invoke-WrfStep tools/downstream/wrf_asof.py verify $source $sst $out $weather
}
Invoke-WrfStep tools/downstream/wrf_asof.py report $root "$root/asof_metrics.csv"
```

本轮前三期复用原始单源 WPS 产物，12 月从 NOAA GFS 的预报时效 0 和 3 小时文件各选取 171 条 GRIB2 消息，运行完整五阶段。12 月两份筛选后驱动文件 SHA256 分别为 `ce9c3640c2f971c84a5730edcd7ba21885bf3e2d7fe0fb6ff6197bf37f3b124a`、`d0767480306dbf0fe30ae0b9159bde4ed41e90b66e756d212c638c4426a30d87`。每个过程的三路对照都在 metgrid 产物的副本上分别运行 REAL 和 WRF。

[来源清单](oisst_asof_sources.json)固定 NOAA 海温地址、字节数、SHA256 和服务器 Last-Modified。缺失、时区不明、起报后修订或散列不符都会中止。源文件保留原日期。只有符合条件的海格才更新，缺值、陆地、湖泊和海冰位置保留原值。只对相同配置的三路作比较，站点观测在模型运行后读取，三路复用同一份质控结果。每个过程的 `metrics/asof.json` 保存来源时间、是否产生物理响应及评分文件散列，`metrics/update.json` 保存有效参数、边界和海温传递证据，`metrics/update_pairs.csv` 保存逐站配对。汇总要求四个过程、三路和全部三类质量组齐全，空质量组也保留。

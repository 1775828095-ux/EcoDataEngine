# WRF 季初追加过程与两批汇总

**两批合计预先指定 5 个新起报，3 个完成，2 个海温版本预检失败。** 原来的 3 个过程仅补跑未采用候选，另列为配对诊断。全部完成过程的实际交付都回退到 GFS。相对单源，三个新过程的气温、风速各 3 次持平。没有证据表明平台已交付的融合海温改善了预报。

[首批结果](trial.md) · [追加试验约定](trial_extra_protocol.md) · [来源版本](trial_extra_origins.json) · [GFS 报文核查](trial_extra_inputs.json) · [追加过程清单](trial_extra_cases.csv) · [原生求解和回读证据](trial_extra_runs.json)

## 三次新过程的结果

5 月 17 日来自首批。另两个日期在看到首批成绩后按季初日期固定，未改评分规则、风险容限或海温候选。表中三项数值依次为 **GFS（与平台默认一致）／固定各半／未采用的 75% GFS 试用候选**。四路分别运行 REAL 和 WRF，逐格确认默认与 GFS 在海温、近地气温与风场完全一致。按天气过程等权统计，只用预定 6 站完整通过码。其余质控组单列。

| 起报日 00 UTC | 浮标数 | 初始海温 RMSE（K） | +3 h 气温 RMSE（°C） | +3 h 风速 RMSE（m/s） |
|---|---:|---|---|---|
| 2023-05-17 | 23 | 0.59466 / 1.27374 / 0.84945 | 2.16502 / 2.18058 / 2.17040 | 2.93135 / 2.92219 / 2.91344 |
| 2023-09-01 | 24 | 0.48233 / 1.38647 / 0.79979 | 1.98677 / 1.97600 / 1.98122 | 1.29143 / 1.27844 / 1.28576 |
| 2023-12-01 | 23 | 1.66313 / 1.61690 / 1.52181 | 2.62958 / 2.63722 / 2.63577 | 1.36226 / 1.39674 / 1.38247 |

[分层汇总](trial_combined_summary.csv)里只有 `new_weather_process` 为本轮新起报，`paired_diagnostic` 对应已知三路成绩的过程。下表只列 3 个新过程，依次为改善／持平／退化的过程数与平均 RMSE 差，负值为误差降低。指标沿用五位小数的逐过程 RMSE。

| 比较 | 初始海温（K） | 气温（°C） | 风速（m/s） |
|---|---|---|---|
| 实际交付相对 GFS | 0/3/0，0 | 0/3/0，0 | 0/3/0，0 |
| 实际交付相对固定 | 2/0/1，−0.51233 | 2/0/1，−0.00414 | 1/0/2，−0.00411 |
| 试用相对 GFS | 1/0/2，+0.14364 | 1/0/2，+0.00201 | 2/0/1，−0.00112 |
| 试用相对固定 | 3/0/0，−0.36869 | 2/0/1，−0.00214 | 2/0/1，−0.00523 |

9 月的候选海温误差比 GFS 高 0.31746 K，气温和风速误差却降低了 0.00555 °C 和 0.00567 m/s。固定各半的气温和风速误差更小，因此如实记录平台默认相对固定的两项退化。12 月候选海温误差比 GFS 低 0.14132 K，气温和风速误差反而增加 0.00619 °C 和 0.02021 m/s。海温误差方向无法单独预测站点误差方向。这个区域只有一个年份与 +3 h 时效，不宜推断跨期稳定效果，浮标与上游同化的独立性尚未完全核实。

[追加两例逐站气象](trial_extra_pairs.csv) · [浮标与 REAL 逐对海温](trial_extra_sst_pairs.csv) · [质量组和缺测](trial_extra_metrics.csv) · [逐过程差值](trial_extra_deltas.csv) · [追加两例统计](trial_extra_summary.csv)

![追加两次起报的误差方向](trial_extra_rmse.svg)

![W23_0901 预报场与六站同色标误差](trial_extra_fields.svg)

## 原生证据与失败

9 月和 12 月各跑 1 条完整的原始五阶段基线，然后对 4 路同配置海温输入分别执行 REAL 和 WRF。合计新增 10 对 REAL 和 WRF 求解，连同首批共 18 对。原 WPS 不含独立 SST。试用只改变 met_em 副本的海温，不改默认工程。两个试用都实际改变 2,234 个格点，海陆、湖泊、海冰掩膜及边界未变。REAL、辅助流、起报帧与 +3 h 支持区海温对目标误差均为 0 K。+3 h 气温分别有 3,556 和 3,554 格响应。所有阶段都有退出状态和完成标志。多路求解、站点与浮标均不增加独立过程计数。

2023-06-01 起报需要的 5 月 16 日 OISST 服务器修订于 6 月 3 日 00:18:22 UTC，晚于起报。与首批 8 月 17 日同样保留为版本预检失败，未进入求解和评分。未替换日期，未据结果更改权重或是否采用候选。

## 运行与复查

沿用[首轮运行环境与资料盘](trial.md#复现)。使用相同的 WRF 4.3.3、WPS 4.3.1、GHCNh 2023 年六站数据和 NDBC 2023 年浮标清单。每个虚机独立使用 2 个虚拟 CPU、768 MiB 内存、只读基础盘和新建工作盘。禁用外网与主机目录共享。所有数值库线程设为 1，`ECODATA_DS_MAX_CALLS=0`。3 个预定日期的海温、4 个通过时间检查的 GFS 时效共 684 条报文均逐文件核对。完整 GRIB2 字节范围、输入、日志、默认工程包和场文件留在资料盘。运行流程中原有的可选 pseudonetcdf 引擎提示仍可见，实际回读采用 netCDF4。

在仓库根目录执行下列 PowerShell。先按[首轮说明](trial.md#复现)设置 `$weather`、`$python`、`$native`、`$prev`、`$work`、环境变量与 `Invoke-WrfStep`。原始输出目录为 `D:/Codex/EcoDataEngine-7/outputs/collab-followup/wrf`，复跑请使用新目录。相同起报的三路对照与未采用候选均保留各自的文件，严禁把试用海温写进实际交付工程。

```powershell
$env:EDE_WRF_DAY = '20230901'
Invoke-WrfStep tools/downstream/wrf_trial.py fetch $work --extra
foreach ($day in @('20230901','20231201')) {
    $env:EDE_WRF_DAY = $day
    Invoke-WrfStep tools/downstream/wrf_gfs.py "$work/$day/forcing"
}
Invoke-WrfStep tools/downstream/wrf_trial.py extra-inputs $work "$work/extra_inputs.json"
foreach ($day in @('20230901','20231201')) {
    $env:EDE_WRF_DAY = $day
    $dest = "$work/$day"
    $source = "$dest/single/run.tar"
    $stamp = [datetime]::ParseExact($day,'yyyyMMdd',$null).AddDays(-16).ToString('yyyyMMdd')
    $sst = "$work/sst/oisst-avhrr-v02r01.$stamp.nc"
    $folder = "$dest/review"
    $trial = "$dest/trial"
    Invoke-WrfStep tools/downstream/wrf_portable.py single $native "$dest/forcing" "$dest/single" --wait-resources 480
    Invoke-WrfStep tools/downstream/wrf_reviewed.py prepare $source $sst $folder
    Invoke-WrfStep tools/downstream/wrf_trial.py prepare $work $trial
    Invoke-WrfStep tools/downstream/wrf_portable.py review $native "$folder/inputs" "$folder/model" --wait-resources 480
    Invoke-WrfStep tools/downstream/wrf_portable.py trial $native "$trial/inputs" "$trial/model" --wait-resources 480
    Invoke-WrfStep tools/downstream/wrf_reviewed.py verify $source $sst $folder $weather
    Invoke-WrfStep tools/downstream/wrf_trial.py verify $work $trial $weather $prev
}
Invoke-WrfStep tools/downstream/wrf_trial_report.py $work "$work/extra-report" --extra
```

只有仓库文件时，可运行 `python -m pytest tests/test_downstream_wrf_trial.py`，由逐站配对复算海温、气温和风速 RMSE 并检查案例分层。该测试不替代原生求解。

# WRF 未采用候选的原生诊断与新过程

**新增 1 个可评分过程，另 1 个未通过时间预检。** 2023 年 5 月 17 日 00 UTC 起报的 WRF 默认交付仍为 GFS。相对单源，气温与风速均持平。相对固定各半，+3 h 六站气温 RMSE 降低 0.01556 °C，风速 RMSE 增加 0.00916 m/s。试用候选相对 GFS 使气温 RMSE 增加 0.00538 °C、风速 RMSE 降低 0.01791 m/s。起报前第 16 日的 8 月海温版本在 8 月 22 日 18:16:35 UTC 修订，晚于 8 月 17 日起报。保留失败，不计持平。

另为[原来的三个过程](platform_protocol.md)补齐未采用候选的 REAL 和 WRF 原生求解。原有三路归档经散列与站点逐对核验，未作为新过程计数。原文的“试用文件没有送入求解器”仅描述原批次。本轮的四个过程均未采用融合。所有试用输入都独立运行，无一回写默认工程。

[预先约定](trial_protocol.md) · [原复核记录](platform_review.json) · [起报版本](trial_origins.json) · [过程清单](trial_cases.csv) · [原生证据](trial_runs.json) · [追加季初结果与新三例汇总](trial_extra.md)

## 结果

下表列出每次起报的浮标数和三类 RMSE。每格依次为 **GFS（与默认交付完全相同）／固定各半／未采用的试用候选**。候选固定为 75% GFS 和 25% 持续海温。气温主指标和风速辅助指标都按原完整通过码的 6 个站评分，含边界站。各质量组不相加。浮标海温可能与上游分析共享资料，仅用来诊断输入变化。站点没有参与海温选型或复核，尚未排除上游同化的影响。

| 2023 年起报 | 类型 | 浮标数 | 初始海温（K） | +3 h 气温（°C） | +3 h 风速（m/s） |
|---|---|---:|---|---|---|
| 05-17 | 新过程 | 23 | 0.59466 / 1.27374 / 0.84945 | 2.16502 / 2.18058 / 2.17040 | 2.93135 / 2.92219 / 2.91344 |
| 04-17 | 补跑 | 24 | 0.42730 / 1.48590 / 0.87971 | 1.76568 / 1.80685 / 1.79091 | 1.07608 / 1.07642 / 1.08614 |
| 10-17 | 补跑 | 22 | 0.94714 / 0.98968 / 0.81227 | 2.16959 / 2.17412 / 2.17194 | 1.75346 / 1.76437 / 1.75824 |
| 11-17 | 补跑 | 23 | 1.19242 / 1.48943 / 1.14722 | 2.21769 / 2.24415 / 2.23122 | 0.94742 / 0.88460 / 0.88076 |

三个补跑过程的候选气温 RMSE 比单源均高，平均高 0.01370 °C，比固定各半均低，平均低 0.01035 °C。相对单源，候选风速 1 次改善、2 次退化，平均降低 0.01727 m/s。10 月候选海温 RMSE 降低 0.13487 K，气温和风速 RMSE 却分别增加 0.00235 °C 和 0.00478 m/s。11 月海温和风速改善，气温仍退化。在 11 月的 USW00013748 站，观测风速为 4.1 m/s，试用将预报从 2.884 提至 3.311 m/s，同站气温观测为 16.7 °C，预报从 16.463 升至 17.090 °C，绝对误差反而增大。可以确认输入和下游误差方向有时不一致。样本量与时效不足以判断长期收益，也不能把默认回退等同于已采用融合的效果。

[逐站气象配对](trial_pairs.csv) · [浮标与 REAL 海温](trial_sst_pairs.csv) · [各质量组指标](trial_metrics.csv) · [逐过程差值](trial_deltas.csv) · [分层计数与幅度](trial_summary.csv)。差值按原脚本五位小数的 RMSE 相减，负值表示改善。幅度按过程等权。未做显著性判断。

![四过程的输入和近地面误差变化](trial_rmse.svg)

5 月新过程的 USW00013748 站气温实测 23.9 °C，GFS 低估至 22.051 °C，候选进一步降至 21.999 °C。USW00013737 站风速实测 8.8 m/s，GFS 仅报 2.244 m/s，候选升至 2.296 m/s。两例分别展示原有低估如何被加重或部分抵消。下图按变量共用色标，圆点位于实际配对格，原站与格点坐标、距站偏差和观测时差均在逐站表内。

![W23_0517 同色标预报场与六站模拟减观测误差](trial_fields.svg)

## 从复核决定到原生结果

1. 平台历史候选在选型和独立确认中出现局部误差增加。沿用 `UNASSESSED_TOLERANCE` 与 `TRIAL_AVAILABLE`，候选没有交付资格。复核与实际交付工程沿用既有组件服务。回读 `project.zip`、`reviewed_sst.nc`、原 GFS 与独立 `trial_only_sst.nc`，确认每份海温及坐标。未触发在线推荐。
2. 5 月两帧 GFS 各核验 171 条 GRIB2 消息，独立执行 geogrid、ungrib、metgrid、REAL、WRF。其余对照只对同一次 WPS 的 met_em 副本添加 SST。原 WPS 气象场没有独立海温字段。四路均为 SST_UPDATE=1、SST_SKIN=0。新例含一条未开启海温更新的原始基线，用于工程核查，未混入四路同设置评分。
3. 四个过程合计新增 8 对 REAL 与 WRF 执行。每次均核验退出码、完成标志、字段单位、时刻和网格。试用海温在 5、4、10、11 月分别改变 2,233、2,234、2,234、2,234 格。REAL、第四辅助流及两个输出时刻的支持区海温均与目标逐格一致，边界和掩膜不变。REAL 的 SST、TMN、TSK、TSLB 随更新变化，第四辅助流只改变 SST。+3 h T2 分别有 3,530、3,552、3,545、3,543 格响应。默认交付相对单源的 SST、TSK、T2、U10、V10 变化格数全为 0。由此可排除“候选未读入”导致本次试用退化的解释。
4. 版本为 [WPS 4.3.1、WRF 4.3.3](native.md)。本机保留每次独立运行的 `run.log`、`run.tar`、输入、配置和配对明细。归档中含原生控制台与逐阶段日志。xarray 可选 pseudonetcdf 插件加载警告未影响 netCDF4 回读。原始运行环境见[便携清单](portable.json)。

## 复现

仓库根目录按[便携环境](portable.md)准备 Python 和 `Invoke-WrfStep`，将 TEMP、TMP、TMPDIR、MPLCONFIGDIR 与缓存指向新的资料盘目录，设置 `ECODATA_DS_MAX_CALLS=0`。[原批次](platform_protocol.md)及其 2023 年浮标资料在 `D:/Codex/EcoDataEngine-7/outputs/Bilingual/wrf-next`。下文 `$work` 的本轮实际位置是 `D:/Codex/EcoDataEngine-7/outputs/collab-followup/wrf`。在新目录复跑。旧三例要求原始归档散列完全匹配，缺失时可以从仓库的逐对数据复核报告，不能将另一次运行冒充原归档。

```powershell
$prev = 'D:/Codex/EcoDataEngine-7/outputs/Bilingual/wrf-next'
$work = "$weather/trial-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Path $work
$env:TEMP = $env:TMP = $env:TMPDIR = $work
$env:MPLCONFIGDIR = "$work/mpl"
$env:XDG_CACHE_HOME = "$work/cache"
$env:ECODATA_DS_MAX_CALLS = '0'
$env:PYTHONPATH = '.;src;integrations/existing_air'
$env:EDE_WRF_DAY = '20230517'
Invoke-WrfStep tools/downstream/wrf_trial.py fetch $work
$dest = "$work/20230517"
$source = "$dest/single/run.tar"
$sst = "$work/sst/oisst-avhrr-v02r01.20230501.nc"
$folder = "$dest/review"
Invoke-WrfStep tools/downstream/wrf_gfs.py "$dest/forcing"
Invoke-WrfStep tools/downstream/wrf_portable.py single $native "$dest/forcing" "$dest/single" --wait-resources 480
Invoke-WrfStep tools/downstream/wrf_reviewed.py prepare $source $sst $folder
Invoke-WrfStep tools/downstream/wrf_portable.py review $native "$folder/inputs" "$folder/model" --wait-resources 480
Invoke-WrfStep tools/downstream/wrf_reviewed.py verify $source $sst $folder $weather
foreach ($day in @('20230417','20231017','20231117','20230517')) {
    $env:EDE_WRF_DAY = $day
    $inputRoot = if ($day -eq '20230517') { $work } else { $prev }
    $trial = "$work/$day/trial"
    Invoke-WrfStep tools/downstream/wrf_trial.py prepare $inputRoot $trial
    Invoke-WrfStep tools/downstream/wrf_portable.py trial $native "$trial/inputs" "$trial/model" --wait-resources 480
    Invoke-WrfStep tools/downstream/wrf_trial.py verify $inputRoot $trial $weather $prev
}
Invoke-WrfStep tools/downstream/wrf_trial_report.py $work "$work/report"
```

[试用输入及校验脚本](../../../../tools/downstream/wrf_trial.py) · [分层汇总和绘图脚本](../../../../tools/downstream/wrf_trial_report.py)。生成报告时再次检查求解和指标凭据、原站点配对与误差重算。

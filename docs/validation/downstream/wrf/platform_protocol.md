# WRF 海温平台复核与交付试验约定

扩样前单列三个新的 UTC 起报，2023-04-17、10-17、11-17 00 时，各检验 +3 小时。按资料版本和日期指定，指定时未读取新过程的气温与风速评分。7 月 17 日拟用海温的 NOAA 服务器最后修改时间为 7 月 17 日 11:17:48 UTC，晚于起报，登记为时间预检失败。保留 3、6、9、12 月的结果，仅用于开发排错。试验均为历史重放，GFS 在起报后实际分发，不能据此声称准实时可用。

- 复用 [W23](asof.md) 环境、区域和六站质控规则。原 GFS、固定各半、平台复核交付单独留痕，同一物理设置，检查同一份 WPS 气象场。辅助源为起报前第 16 个 UTC 日的 NOAA OISST 最终版，检查覆盖、生产、修订和服务器版本，不改源时刻。若平台未批准，就保留原始海温并核对逐格相等，不复制一份成绩充当已采用的融合。
- 海温历史开发与独立确认均不读取 GHCNh。选型为 2022-09-17 至 09-28，确认期为 2022-10-17 至 10-28，各日 00 UTC。历史海洋格的 GFS 表面温度与相同先行日数的 OISST 在 NDBC 浮标处对照。用平台分块复核，确认期仅检验选型期锁定的一条方案，原有误差、局部风险、分块样本与质量要求不变。浮标标签、空间和时刻按有效性固定，同一批数据比较各方案。浮标资料可能与海温分析上游同源，不宣称独立真值。
- 采用平台注册的主辅加权算子，主源权重候选 0.25、0.5、0.75、0.9 和 0.95，按平台等块 RMSE 选型。原 GFS 和历史持续海温分别作为单源对照。候选需同时优于原 GFS 和开发期较优单源。历史权重迁移到 WRF 海格是待检验假设。不得使用新过程的观测确定参数。海温工程写回、求解成功、模拟误差下降分别统计。
- 上述海温评分只检验本地加权候选在历史样本的效果。最终考核仍使用固定六站与三类质量码，主指标气温 RMSE，辅助指标风速 RMSE。保留失败、回退、退化和缺数据过程，按天气过程计数。
- 过程海温误差为额外诊断项。另取事先登记的 45 个 NDBC 浮标编号的 2023 年海温，匹配各起报 00 UTC 前后 10 分钟内最近的观测，时间差相同优先较早记录。仅保留最近 WRF 格为两源有实值的共同海格，距离至多 24 km。用求解器实际读取的 SST 计算逐站差和 RMSE。此项只在平台复核决定锁定后统计，不用于筛选案例、改变风险容差或择优。不把同一来源体系中的浮标视为完全独立的外部参考。

## 选型、确认和默认交付

本轮使用 `a9fa4b5` 上的复核和组件写回服务，补入 WRF 专用试验入口。只调用本地算子，未调用在线推荐。NDBC 2022 年 45 个编号中，35 个文件可取得，25 站同时满足区域、海格和有效温度要求。按空间分块和地理坐标固定站号，再将前后两个时间段分开。2022-10-20 因海温版本在起报后修订未用，所有候选采用相同配对。评判指标为各时空块 RMSE 的等权均值。

| 海温阶段 | 站数 | 可用日数 | 有效配对 | GFS（K） | 75% GFS + 25% 历史海温（K） | 局部指标变差 |
|---|---:|---:|---:|---:|---:|---:|
| 选型 | 13 | 12 | 149 | 0.54761 | 0.36506 | 1/12 块 |
| 确认 | 12 | 11 | 120 | 0.68253 | 0.45576 | 2/12 块 |

平均误差在两个阶段都降低，但部分块的 RMSE 或 MAE 增大。确认期单块最大增幅分别为 0.04732 K 和 0.09925 K。任务事先没有定义可容忍的局部损失，原复核给出 `UNASSESSED_TOLERANCE`，最终为 `TRIAL_AVAILABLE`。这次没有用下游成绩设容差或更换候选。条件重采样区间只说明在这些时间块上的稳定性，无法证明外推到其他月份同样有效。

每个起报保留独立的 `trial_only_sst.nc`。平台默认海温经组件服务写入 `project.zip`，回读其 `wrfinput_d01` 与处理结果逐格比较。只将实际默认海温转送到 WPS 之后的 `met_em` 副本，三个对照统一开启 `SST_UPDATE=1`、关闭 `SST_SKIN`。对照原 WPS 的非海温变量、边界、海陆及冰掩膜，复核 REAL 初始场、第四辅助流、起报帧和 +3 小时温度。默认回退要求三种近地面气象量也与单源完全一致。平台复核只覆盖这一海温权重试验，未使用气温和风速标签拟合海温。

旧四个起报逐文件核验 WPS 驱动、参数和固定对照输入。确认平台输入与旧单源输入完全相同时复用对应求解结果，表中 `platform_score_arm=single`，未将相同结果重复计为一次运行。旧四例每例 21–25 个同站海温配对，固定各半的输入 RMSE 均较 GFS 增大，但 3 月和 12 月气温 RMSE 略低。12 月已用于上轮检验，只作重放核查。

## 复现步骤

在[便携环境](portable.md)设置好 `$python`、`$weather`、`$native` 和 `Invoke-WrfStep`，准备 6 份 2023 年 GHCNh 站点文件。海温历史读取另外使用 rasterio，绘图使用 matplotlib。沿用[前一轮四次起报](asof.md)生成的原始工程、输入包和求解记录。下面的 `$previous` 指向按前一轮说明完整重建的目录。所有输出都写入新的资料盘目录。

```powershell
$previous = "$weather/asof-reproduction"
$root = "$weather/review-$([guid]::NewGuid().ToString('N'))"
$env:EDE_WRF_DAY = '20230331'
$source = "$previous/20230331/single/run.tar"
Invoke-WrfStep tools/downstream/wrf_sst_history.py "$root/review"
Invoke-WrfStep tools/downstream/wrf_reviewed.py calibrate $source "$root/review" "$root/decision.json"
$hash = (Get-FileHash "$root/decision.json" -Algorithm SHA256).Hash
if ($hash -ne 'd8d61e6370b0d928080ec36f9862802d119e83cad5cb13057f023cf351e80790') {
    throw 'The SST review changed. Keep this reproduction separate.'
}
Invoke-WrfStep tools/downstream/wrf_input_audit.py fetch $root

foreach ($day in @('20230331','20230630','20230930','20231231','20230417','20231017','20231117')) {
    $env:EDE_WRF_DAY = $day
    $d = [datetime]::ParseExact($day,'yyyyMMdd',$null).AddDays(-16).ToString('yyyyMMdd')
    $folder = "$root/$day/review"
    $prior = @()
    if ($day -in @('20230417','20231017','20231117')) {
        Invoke-WrfStep tools/downstream/wrf_gfs.py "$root/$day/forcing"
        Invoke-WrfStep tools/downstream/wrf_portable.py single $native "$root/$day/forcing" "$root/$day/single" --wait-resources 900
        $source = "$root/$day/single/run.tar"
        $sst = "$root/review/sst/oisst-avhrr-v02r01.$d.nc"
    } else {
        $source = "$previous/$day/single/run.tar"
        $sst = "$previous/oisst/oisst-avhrr-v02r01.$d.nc"
        $prior = @('--previous', "$previous/$day")
    }
    Invoke-WrfStep tools/downstream/wrf_reviewed.py prepare $source $sst $folder
    if (!$prior.Count) {
        Invoke-WrfStep tools/downstream/wrf_portable.py review $native "$folder/inputs" "$folder/model" --wait-resources 900
    }
    Invoke-WrfStep tools/downstream/wrf_reviewed.py verify $source $sst $folder $weather @prior
}
Invoke-WrfStep tools/downstream/wrf_reviewed_report.py $root "$root/summary"
Invoke-WrfStep tools/downstream/wrf_input_audit.py score $root $previous "$root/summary"
```

[历史来源清单](platform_history.json)保留海温、浮标和 GFS 报文切片的版本及散列。[试验海温版本](platform_origins.json)记录了每个起报的预先选定来源。历史原始资料或评判依据有变就停止复现。原始大文件、试用文件、平台工程包和模拟场只留在资料盘。权重、分块复核或输入来源如需改变，应另立试验和新的未见天气过程。

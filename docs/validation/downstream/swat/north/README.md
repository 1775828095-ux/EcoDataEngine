# 明尼苏达州三处测站的独立流量对照

本批使用 3 个新工程和 3 个新测站，继续用 2019 年作评价年。使用 [首批流程](../README.md)的候选、复核门槛和单源对照。测站流量只用于模型评估。没有按流量成绩重选方案，未使用线上推荐。两个州共享同一年，不能据此推断跨年效果。

## 交付后到底改变了什么

| HUC8 / USGS | 有效日 | 原降水 | 固定方法 | 统一方案 | 复核前候选 | 实际交付 | 交付值来源 |
|---|---:|---:|---:|---:|---:|---:|---|
| 07010207 / 05286000 | 243 | 28.4323 | 28.0057 | 28.5111 | 28.5212 | 28.4323 | 测站上游范围外的动态融合 |
| 07020002 / 05294000 | 264 | 13.9380 | 14.0310 | 14.0560 | 14.0377 | 13.9396 | 测站上游按季节分组订正和融合 |
| 07020003 / 05300000 | 138 | 33.6714 | 34.6356 | 32.8019 | 33.6813 | 33.6293 | 测站上游历史比例订正 |

表中为各测站共同有效日期的日流量 RMSE，单位 m³/s。相对单源，1 例降低、1 例相同、1 例升高。相对固定方法，2 例降低、1 例升高。保留小差异，不推断统计显著性。参见[全指标](metrics.csv)、[交付差值](differences.csv)、[实际贡献](exposure.csv)、[逐月分解](months.csv)。

![流量误差变化](rmse_changes.svg)

### 07010207　有融合写入，测站流量却没变

Rum River 的 40 个气象分区中，`070102070707` 采用按干湿判断的加权融合。全年 126 日有当日辅助雨量直接贡献。该分区不在测站 05286000 对应的 927 河段上游，模型在该测站的 365 个日流量值全部与单源相同。测站位置按预定的 USGS 绑定保留。此例用于说明测站覆盖范围的影响，不计入上游融合成效。

### 07020002　降水代理误差下降，测站流量轻微退化

Pomme de Terre River 的 24 个分区中，`070200020103` 采用固定分层。183 天使用历史比例，92 天按两源分歧收缩，90 天按降水发生条件加权。在 126 个实际变化日中，67 日有当日辅助雨量直接贡献。上游降水代理 RMSE 从 3.06337 降至 3.06205 mm，断面全年有 269 天流量值改变。流量 RMSE 比单源增加 0.00163 m³/s，低于复核前候选约 0.09814 m³/s。

[按月分解](months.csv)显示 4、6、7、11 月误差增加，其中 4 月平方误差和增加约 8.87 (m³/s)²。7 月 20 日的实测、单源及交付模拟流量分别为 12.83、16.74、17.84 m³/s，原有高估在该日加重。模拟峰值仍晚 54 天。这个诊断没有用于改动分组，无法仅凭同日降水将误差归因于某个降水过程。

### 07020003　历史订正改善部分指标

Lac qui Parle River 的 33 个分区中，仅 `070200030404` 获准，使用历史观测拟合的比例订正。138 日降水变化，当日辅助雨量直接贡献为 0 日。全年模拟流量改变 357 日。流量 RMSE 下降 0.04208 m³/s，NSE 从 0.51933 升至 0.52053。KGE 从 0.45736 降到 0.45637，日峰值低估从 115.36 扩大到 115.80 m³/s。此例仅支持历史观测订正的检验。

![三个流域的实测和五种模拟流量](hydrographs.svg)

## 样本与证据边界

- [河段核验](cases.csv)采用站号、NLDI 河段、工程 `cha.key`、汇水面积和上游来水条件。三站 HUC12 与工程一致，汇水面积差分别约 +2.70%、−4.97%、+0.05%，站点距对应河段线约 26、13、8 m。保留这种空间差异。07010202 对应的 05270500 站面积差 +37.01%，[站点资料](https://waterdata.usgs.gov/monitoring-location/USGS-05270500/)未给出可消除差异的另一面积，暂不纳入。07020001 工程的两条外来水序列只覆盖到 2018 年，未将其外推到 2019 年。
- 1,095 个 USGS 日历记录中 645 个合格。05286000 排除 122 个估算日。05294000 排除 101 个含估算标记的日记录。05300000 排除 120 个含估算标记的日记录和 107 个带 REVISED 标记的日记录，后者由于首批沿用的无附加标记规则被排除。该站 1、2、7、8、9 月没有合格日，12 月仅 1 天。只报告共同有效日峰值，不将其当作全年洪峰。数据日历和各方案配对明细存在本地。
- [气象分区复核](weather_review.csv)采用当地 07:00 报告日，2015 年拟合、2016–2017 年开发与验证、2018 年独立复核，未补造时间窗口。筛选范围为北纬 43°–49.5°、西经 98.5°–91°，包含周边跨州辅助站。97 个分区中 13 个缺 30 km 内的合格代理站，5 个缺 3 个满足距离条件的辅助站。18 个分区均在所有对照保留原值，不计代理评分。其余 79 个分区中 65 个没有合格日方案，10 个分组审核失败，1 个仅可试用，3 个默认写入。主源缺失、日期或单位等异常仍会阻止运行。
- [上游雨量](upstream_proxy.csv)按连通分区日合并。代理站逐分区留出，同一站可在其他分区作辅助源。代理站与工程数据可能同源，代理误差不能代表真实面雨量。连通性根据工程河段、水库和出口有向连接追溯，只用于定位测站上游分区。直接贡献只计算固定决策分支后，去掉当天辅助源雨量项会改变实际入模值的日子。
- [运行记录](runs.csv)、[输入和输出校验](evidence.csv)与[原生完成日志摘录](07010207-native.log.txt)分别标明原工程和五组求解。每组先检查共同预热流量，再核对模型水量平衡输出和同一河段 48 个月的月流量。各组 35,405 个分区日，共计 177,025 次模型读入核验。运行目录、旧输出隔离、散列和评价定义沿用[第一批](../README.md)。仅调整实验脚本对无观测支持分区的处理，平台复核和评分不变。

## 在项目环境复现

使用 [原始 NAM 工程](https://doi.org/10.5281/zenodo.12750127)、[USGS](https://waterdata.usgs.gov/) 和[同一份 GHCN 日降水整理包](../../../environment_review/README.md)。脚本固定第一固实流的 71 个 8 MiB 分段，解码时跳过 32 字节文件头。校验沿途成员 CRC 及目标 ZIP 散列。本次从公开分段缓存只读复核，未核验整个 7z。默认命令只恢复所选工程。已有缓存时可加 `--offline --verify-only` 只读复查。

在仓库根目录开 PowerShell，使用包含依赖的项目环境。新目录需要足够空间存放每次原生求解输出。启动前核实工程来源和求解器版本。

```powershell
$Work = "D:/swat-north-new"
$Data = "D:/swat+ test plus/swat+ test plus/GHCN_precipitation_2007_2024.parquet"
$Out = "D:/swat-downstream-new/summary/north"
$env:PYTHONPATH = "$PWD/src"
$env:ECODATA_DS_MAX_CALLS = "0"
$env:PYTHONUTF8 = "1"
$basins = "07010207", "07020002", "07020003"
function Invoke-NorthernPilot {
    python @args
    if ($LASTEXITCODE -ne 0) { throw "Downstream step failed" }
}
Invoke-NorthernPilot tools/downstream/nam_fetch.py --region mn --work $Work
Invoke-NorthernPilot tools/downstream/usgs_discharge.py --work "$Work/usgs" --start 2019-01-01 --end 2019-12-31 05286000 05294000 05300000
Invoke-NorthernPilot tools/downstream/usgs_reach.py --work "$Work/usgs" --basins "$Work/basins" --year 2019 05286000 05294000 05300000
Invoke-NorthernPilot tools/downstream/swat_weather.py $Data "$Work/mn.parquet" --region mn
foreach ($h in $basins) {
    Invoke-NorthernPilot tools/downstream/swat_native.py "$Work/basins/$h.zip" "$Work/swat"
    Invoke-NorthernPilot tools/downstream/swat_arms.py $Work $h single
    Invoke-NorthernPilot tools/downstream/swat_policy.py $Work $h
    foreach ($arm in "fixed", "uniform", "candidate", "delivered") {
        Invoke-NorthernPilot tools/downstream/swat_arms.py $Work $h $arm
    }
}
foreach ($s in "swat_diagnostics", "swat_results", "swat_receipts", "swat_impact") {
    Invoke-NorthernPilot "tools/downstream/$s.py" --work $Work --out $Out --region mn
}
Invoke-NorthernPilot tools/downstream/swat_plot.py --work $Work --out $Out
```

本机工作目录为 `D:/Codex/EcoDataEngine-7/work/downstream-data-20261224`。原始观测、完整日志、模型输入及每日配对表留在本地，未上传。复跑会生成新的日志时间。单次结果以同版本、同输入、同日期的指标和实际读入值为准。

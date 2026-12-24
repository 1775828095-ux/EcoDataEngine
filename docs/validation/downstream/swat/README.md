# SWAT+ · 降水交付与 USGS 日流量

查看[30 个流域的合并对照与证据](expanded/README.md)。本页保留最初三例和两批共六例的复现步骤。

[两批共六个流域的结论](../README.md) · [明尼苏达州第二批](north/README.md) · [跨流域对比与复现](#两批汇总)

## 密苏里州首批

**三套真实工程在 2019 年留出时段的结果**　一个流域实际改变了测站上游降水，日流量 RMSE 比单源下降约 0.13%。另外两个流域复核后保留单源。未根据流量结果重新挑选输入。三个流域都在密苏里州，经历同一年度天气，不能当作三个独立年份或跨区域验证。

## 五组对照

表中为同一测站同一批有效日的流量 RMSE，单位 m³/s，越小越好。编号保留前导零。每个 HUC8 工程只计一次，比较位置为测站对应河段的出口，未必是整个 HUC8 的总出口。

| HUC8 | USGS | 有效日 | 单源 | 固定 | 统一 | 复核前候选 | 最终交付 | 交付动作 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 07110005 | 05502300 | 350 | 20.8724 | 20.8987 | 21.2608 | 20.7969 | 20.8724 | 保留单源 |
| 07110006 | 05506350 | 353 | 19.9924 | 20.1309 | 19.9595 | 19.9470 | 19.9673 | 4 个气象分区采用增强，1 个在该站上游 |
| 07110008 | 05514500 | 359 | 51.0434 | 51.1805 | 50.6478 | 50.9044 | 51.0434 | 保留单源 |

[各项指标](metrics.csv) · [交付减去各对照](differences.csv) · [实测断面与工程绑定](cases.csv)

![日流量 RMSE 相对两种对照的变化](rmse_changes.svg)

- **相对单源**，最终交付 1 改善、2 持平、0 退化。07110006 的 NSE 从 0.64021 增至 0.64111，KGE 从 0.70405 增至 0.70423，水量偏差从 +9.36% 降至 +9.16%。日峰值绝对误差从 4.490 降至 4.340 m³/s，模拟峰值仍提前一天。变动很小，未做显著性推断。
- **相对固定方法**，三例 RMSE 分别降低 0.0263、0.1636、0.1372 m³/s。其中两例来自回退。三例的 KGE 均低于固定方法，绝对水量偏差均更大。
- **相对复核前候选**，最终交付三例 RMSE 分别增加 0.0755、0.0203、0.1389 m³/s，后两例洪峰绝对误差分别减小 0.3372、2.0100 m³/s。复核只看输入端证据，未使用下游流量。这批结果不能说明复核必然提高下游精度。
- **输入误差与流量误差可能反向变化**。07110005 的固定方法让上游雨量代理 RMSE 从 4.500 降至 4.470 mm，流量 RMSE 却增加 0.0263 m³/s，日峰值绝对误差从 55.81 增至 66.13 m³/s。07110006 的统一方案让上游代理 RMSE 从 4.147 降至 3.856 mm，流量 RMSE 也略降，但日峰值绝对误差升至 18.543 m³/s。代理来自附近雨量站，不能当作分区真实面雨量。

![三个断面逐日实测与五组模拟流量](hydrographs.svg)

## 从输入到模型的核验

1. **选工程和断面**　[Zenodo NAM 上密西西比河工程](https://doi.org/10.5281/zenodo.12750127)共 132 份。按 [USGS NLDI](https://api.water.usgs.gov/docs/nldi) 的测站与河段 COMID 关联，再核对 `cha.key`、`chandeg.con`、汇水面积、站点距河线距离和外部来水。三例面积差依次为 −0.83%、+0.19%、+2.97%，距河线约 19、160、195 m。05502300 的两个 HUC12 不同，工程键含 `huc12_dual` 跨区连接。05514500 的测站坐标与索引点约差 279 m，采用同 COMID 的 1479 河段，在所有对照中只增添该河段的输出请求。均保留空间代表性风险。三例的 recall 均为本地点源，未发现外部上游输入。另试的 07010108 工程缺少可靠匹配，候选断面汇水面积差约 13.1%，未纳入对照。
2. **校准期和时段**　[上密西西比河并行校准说明第 14 页](https://swat.tamu.edu/media/o4dnigsh/c3-2-2024-swat-conference-jg-parallel-calibration.pdf#page=14)列出 1997–1999 预热、2000–2018 校准。资料描述的工程数与发布包略有差异，无法逐站证明上游资料完全独立。先核对原版 2000–2018 运行。另设五组共同的 2016–2018 预热及 2019 年评价，核对大气、日雨量、气温和点源的时间覆盖，未外推 2019 年后的大气输入。各组预热流量逐日完全相同，模型参数不变。评价站的 2019 流量没有用于标定、选型或复核。
3. **气象输入**　原工程日雨量与 [NOAA GHCN 日降水](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily)按报告日配对。限定记录为当地 07:00、站址稳定、日期不重复、2015–2017 每年最少 240 天。以 30 km 内最近站作代理参考，另外取 60 km 内距参考站超过 1 km 的 3–4 个近邻，按距离平方倒数加权，最小距离取 1 km。当日少于两个有效辅助站时，五组都使用背景。原工程可能与 GHCN 同源，报告日期也无法证明两个累积窗口完全相同，未捏造起止时刻。2019 年代理参考在调用平台前遮蔽，只在计算输入诊断时使用。每个分区只留出本区代理站。该站可能在其他分区用作辅助源，故不能把代理误差视作全流域独立雨量验证。USGS 流量始终独立于降水选型。
4. **平台与对照**　使用 [paired_regimes.evaluate](../../../../src/ecodata/desktop/paired_regimes.py) 离线调用，2015 年拟合，2016–2017 年供开发及验证，2018 年独立复核。提供 IDW 与历史比例订正，复用平台降水算法、分组、剪枝和回退。未调用在线重荐，未调整验收标准。单源 `single` 为原雨量，固定 `fixed` 为背景和 IDW 各半，统一 `uniform` 为每区开发期选出的全时段同一算法，候选 `candidate` 为冻结复核前的树，交付 `delivered` 只使用平台批准并从 NetCDF 回读的结果，其他区保留原值。只修改 2019 年的 `.pcp`，保留 0.01 mm。
5. **复核和写入**　[91 个分区](weather_review.csv)中 74 个未选出合格日方案，5 个未通过分组审核，8 个仅可试用，4 个获准（2 动态、2 固定分层）。两个全回退流域各有 19、33 个无合格日方案，3、0 个分组审核失败和 2、1 个试用。07110006 获准的四区共改变 353 个分区日。按河段、出口和水库连接向上追溯，仅 `071100060204` 在该站上游。其 137 个改变日中，65 日有邻站当日雨量直接贡献，其余为比例订正。另三区仅改变订正值。直接贡献按分支与干湿判断不变、扣除辅助源雨量项后写入值是否变化计算。该断面 365 天中有 364 天流量变化，评分取其中与实测共同有效的日历。
6. **求解器读入**　清除旧结果的影响，在新目录从发布包提取输入并使用散列固定的 Windows SWAT+ Rev 2024.61.0。核对退出码、完成标记、逐年输出、模拟期间文件完整性。三个原工程加 13 次对照共 16 次原生求解，退出码均为 0。另两组交付的输入文件散列与各自单源逐一相同，复用单源求解。15 组记录按每种方案共 33,215 个分区日，逐行核对 `lsunit_wb_day.txt` 输出，共 166,075 次比较，最大差 0 mm，复用项没有增加样本数。用 `comid_*.out` 的日体积除以 86,400，还与 `channel_sd_mon.txt` 的月均 `flo_out` 核对了每组 48 个月，允许月报四位有效数字的舍入。
7. **实测评价**　[USGS 日流量](https://api.waterdata.usgs.gov/ogcapi/v1/openapi?f=html)选 `00060` 的日均 `00003`，仅保留 Approved、无附加限定的记录。五组共用相同日历，缺口不插补。主表比较 RMSE（m³/s），另报 NSE、KGE（2009，相关、标准差比、均值比）、PBIAS（模拟总量 / 实测总量减 1 的百分数，正为偏高）。峰值取共同有效日内的首次最大日均值，峰值误差、日期差均为模拟减实测。日均值不能替代瞬时洪峰。[上游代理汇总](upstream_proxy.csv)按河网连通的有参考分区日合并平方误差后开方，非面积加权。07110008 有两个连通分区缺全年代理值，未按零误差计入。

[实际运行清单](runs.csv) · [输入输出与日志 SHA256](evidence.csv) · [07110006 交付求解完成原文摘录](07110006-native.log.txt)

## 复现

在仓库根目录使用 Windows 64 位项目环境。本轮使用 Python 3.13、NumPy、pandas、PyArrow、xarray、h5netcdf、SciPy、scikit-learn、SliceLine 0.3.1、Matplotlib。数据为[同版 GHCN 整理包](../../environment_review/README.md)，SHA256 为 `97aee17e2d0008bc93f3b36a959c3f5298db8430fda2032cefe3782e164b1bce`，复现精确值需要同版整理包。下载脚本只取发布包中所需的分段，校验分段 SHA256、成员 CRC 和三个 ZIP 的 SHA256，未下载和校验整个 7z。已持有完整包可给 `nam_fetch.py` 传 `--archive`。运行前请核实工程来源，`swat_native.py` 会启动发布包中的指定程序。

```powershell
$Work = "D:/swat-downstream-new"
$Data = "D:/swat+ test plus/swat+ test plus/GHCN_precipitation_2007_2024.parquet"
$Out = "$Work/summary"
$env:PYTHONPATH = "$PWD/src"
$env:ECODATA_DS_MAX_CALLS = "0"
$env:PYTHONUTF8 = "1"
$basins = "07110005", "07110006", "07110008"
function Invoke-DownstreamScript {
    python @args
    if ($LASTEXITCODE -ne 0) { throw "Downstream step failed" }
}
Invoke-DownstreamScript tools/downstream/nam_fetch.py --work $Work
Invoke-DownstreamScript tools/downstream/usgs_discharge.py --work "$Work/usgs" --start 2007-01-01 --end 2024-12-31 05502300 05506350 05514500
Invoke-DownstreamScript tools/downstream/usgs_reach.py --work "$Work/usgs" --basins "$Work/basins" --year 2019 05502300 05506350 05514500
foreach ($h in $basins) {
    Invoke-DownstreamScript tools/downstream/swat_native.py "$Work/basins/$h.zip" "$Work/swat"
    Invoke-DownstreamScript tools/downstream/swat_arms.py $Work $h single
}
Invoke-DownstreamScript tools/downstream/swat_weather.py $Data "$Work/mo.parquet"
foreach ($h in $basins) {
    Invoke-DownstreamScript tools/downstream/swat_policy.py $Work $h
    foreach ($arm in "fixed", "uniform", "candidate", "delivered") {
        Invoke-DownstreamScript tools/downstream/swat_arms.py $Work $h $arm
    }
}
foreach ($s in "swat_diagnostics", "swat_results", "swat_receipts", "swat_impact", "swat_plot") {
    Invoke-DownstreamScript "tools/downstream/$s.py" --work $Work --out $Out
}
```

本轮本地工作目录为 `D:/Codex/EcoDataEngine-7/work/downstream-data-20261224`。站点坐标、原始响应及断面绑定在 `usgs/`。每个 `swat/<HUC8>/` 下有 `policy/decisions.json`、逐区 `audit.json`、批准的 `regime_product.nc`、各组输入清单、日志、工程、原生输出和逐日 `pairs.csv`。换数据、版本或参数请新建工作目录。首批策略缓存由 `da075dd` 版本生成，未记录后来增加的辅助站文件散列。当前脚本会拒用这批旧缓存，重新计算策略请使用新目录。已有逐日配对与结果表仍可用于生成报告。求解日志含系统时间，重跑时散列可能变化。审查时请比较输入、数值和运行完成状态。

## 两批汇总

从实测断面上溯，逐区检查批准记录、辅助源贡献和模型读入值。参见[密苏里州](exposure.csv)和[明尼苏达州](north/exposure.csv)的实际影响范围。每个流域按全年共同有效日的 RMSE 计一次。按月分解检验平方误差总和，空白月未计作持平。图中各单元的上行为交付 RMSE 减单源 RMSE，下行为共同有效日数。

![六个流域按月的误差差值与有效日数](monthly_comparison.svg)

先运行上面的密苏里州命令，再运行[明尼苏达州步骤](north/README.md)。使用默认目录时，第二批的汇总路径已指向第一批输出下的 `north` 子目录。最后在仓库根目录执行以下命令生成[四组对照计数](paired_counts.csv)、[六流域误差图](all_rmse_changes.svg)和上图。只需两批汇总文件，复核仓库已有表格时也可把 `--out` 指向 `docs/validation/downstream/swat`。

```powershell
python tools/downstream/swat_comparison.py --out "D:/swat-downstream-new/summary"
```

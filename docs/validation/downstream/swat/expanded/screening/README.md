# SWAT+ 扩样选站记录

2026 年 12 月 24 日，第 24 个新增流域完成登记后停止选站。每个流域取一个 USGS 流量站。加上前两批 6 个流域，合计 30 个不同的 HUC8。原生求解和模拟精度另行检验。

[工程清单](projects.csv)列出 [NAM 发布包](https://doi.org/10.5281/zenodo.12750127)的 132 个工程。[候选测站](stations.csv)列出进入逐站核验的 97 个站。请将 HUC、站号和 COMID 作为文本导入，保留前导零及完整站号。

| 工程结果 | 数量 | 判定依据 |
|---|---:|---|
| `selected` | 24 | 本次入选，与原生运行登记逐条核对 |
| `prior_pilot` | 6 | 首批和北部批次已有记录，未重复计入 |
| `nonlocal_input` | 40 | 项目含上游来水、跨流域调水或其他非本地点源。原始输入名保存在 reason 列 |
| `no_series` | 4 | 未找到可能覆盖 2019 年、有正汇水面积的 USGS 河流日均流量序列 |
| `no_spatial_match` | 4 | 没有站点同时通过河段、面积和距离核查 |
| `no_qualified_calendar` | 0 | 有空间匹配，但没有站点满足日历和合格日数要求 |
| `pending` | 3 | 07140106 遇到 USGS 限流。该流域与 07140201、07140203 共 18 个空间合格站点截至封样仍缺日值，保留待核 |
| `not_screened` | 50 | 达到 24 个新增流域时尚未进入本轮筛选，后续取得工程也不追溯改变样本 |
| `outside_region` | 1 | 10300200 在本轮 07 水文区范围外 |

## 判定顺序

1. 以工程为单位核对 `recall.rec` 和 `recall.con`，只接收本 HUC 的年度点源。按流域工程恢复和站点核验完成顺序分批登记，未以模拟流量或成绩决定站点。工程清单中的 order 是登记次序。
2. 从 [USGS 水文 API](https://api.waterdata.usgs.gov/docs/agents/) 按 HUC4 读取 `monitoring-locations`，限定 USGS 河流站、有正汇水面积，再查 `time-series-metadata` 的日均流量（参数 00060、统计量 00003）。排除已知时段完全在 2019 年外的序列。起讫日期未知时继续查实际记录。
3. 使用 [NLDI](https://api.water.usgs.gov/docs/nldi) 的站点和河段标识核对 `cha.key`、`chandeg.con`。要求测站有完整 12 位水文编码、前 8 位一致、COMID 唯一对应项目河段。工程汇水面积相对测站面积的绝对偏差不超过 10%，站点距河线不超过 250 米。站点代表对应河段出口，可能位于工程总出口上游。07120002 预先请求了六个断面的模型输出，其中三站的官方编码仅有 8 位，未进入最终选站。
4. 空间通过后按流域合并请求 `daily`，核对站号、序列、坐标、单位、日期与每日唯一性。2019 年必须返回 365 个日期，保留被标记的日记录。只有 Approved、数值有限且非负、无附加标记的日均值合格。至少 120 个合格日，缺口不补。任何候选未取完时整流域待核。
5. 在每个流域内依次按合格日数降序、绝对汇水面积偏差升序、完整站号升序取第一站。24 个入选站合计 7,504 个合格站日，站日只用于评价，样本计数仍按流域。

97 个候选站中，24 个入选（`selected`），38 个合格但排序靠后（`qualified`），17 个未通过核验，18 个待核。`missing_huc12`、`area_mismatch`、`too_far` 分别对应缺完整水文编码、面积偏差超限和距河线超限。`no_daily_records`、`incomplete_calendar`、`too_few_eligible_days` 分别指没有日值、日期不全、合格日不足。空白表示未进入该步或资料尚缺。流域待核时不计入合格或淘汰。

## 复核与复现

[批量筛选脚本](../../../../../../tools/downstream/usgs_batch.py)与[清单核查脚本](../../../../../../tools/downstream/usgs_screening.py)均只依赖 Python 标准库。原始响应、入选站归一化表和河段绑定留在工作目录的 `usgs/` 中。`usgs/batch/` 保存区域站表、分组请求页、筛选状态及每个入选流域的 `.selection.json`。多站请求保留整页响应，年度 CSV 仅含目标站。筛选过程不读取求解输出。

在仓库根目录用项目 Python 执行。以下命令使用本轮本地快照，仅重新核验已入选的 24 个流域，然后检查完整的筛选登记并将复核表写到单独目录。

```powershell
$Work = "D:/Codex/EcoDataEngine-7/work/downstream-data-20261224"
$env:PYTHONPATH = "$PWD/src"
$Screen = "docs/validation/downstream/swat/expanded/screening"
$Chosen = @(Import-Csv "$Screen/projects.csv" | Where-Object outcome -eq "selected" | Select-Object -ExpandProperty huc)
python -B tools/downstream/usgs_batch.py --work $Work --offline --huc @Chosen
if ($LASTEXITCODE) { throw "USGS screen failed" }
python -B tools/downstream/usgs_screening.py --work $Work --out "$Work/screening-review"
if ($LASTEXITCODE) { throw "Roster verification failed" }
python -B -m pytest -q tests/test_downstream_usgs.py tests/test_downstream_usgs_batch.py
```

在新目录复跑时，先用 [NAM 下载脚本](../../../../../../tools/downstream/nam_expand.py) 准备 `basins/<HUC8>.zip`。去掉 `--offline` 可从 USGS 获取资料。指定 `--huc` 只更新列出的流域，省略时扫描已恢复的 07 水文区工程。`--spatial-only` 只筛河段，`--cached-daily` 允许更新几何但只使用本地日值。未取完时退出码为 2，查看 `status.csv` 和 `candidates.csv`，按服务提示间隔重试。线上记录可能修订，复核原结论需保留原快照。全表导出还需要同批 `expand/locked`、`expand/requests` 和 `expand.parquet`。

本次复查核对了 24 个流域的候选排序、站号、COMID、河段号、合格日数和登记顺序，并检查项目、气象资料、站点元数据、日值与河段请求的 SHA256。离线重跑 24 个流域后，两份清单与首次导出的 CSV 逐字节一致。USGS 专项测试 18 项通过，覆盖分组下载、分页、缺失数据、限流、离线重放和冻结记录冲突。

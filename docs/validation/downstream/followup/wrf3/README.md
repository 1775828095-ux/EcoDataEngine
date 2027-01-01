# WRF 沿海预报跨年复核

**2024 年三个预定日期均完成原生四路求解。** 加上[2023 年已有过程](../../wrf/expand.md)，共有 33 个不同起报。30 个按事前约定扩样，3 个历史诊断单列。没有一次采用融合海温。默认与原 GFS 的气温、风速和海温 RMSE 全部持平。所有过程共用同一份历史复核决定，不能解释为 33 次独立选型。

## 2024 年三次起报

下表每格按 **GFS（等于实际默认）／固定各半／未采用试用（75% GFS）** 排列。气温和风速取原六站 +3 h，海温取 REAL 初始场。四路分别执行，按每次起报等权。

| 起报 UTC | 浮标 | 海温 RMSE（K） | 2 m 气温 RMSE（°C） | 10 m 风速 RMSE（m/s） |
|---|---:|---|---|---|
| 2024-01-17 | 21 | 0.87276 / 1.17212 / 0.96769 | 2.08161 / 2.08583 / 2.08405 | 2.13259 / 2.13365 / 2.12952 |
| 2024-04-17 | 23 | 0.95754 / 1.81513 / 1.32411 | 1.62894 / 1.63716 / 1.62655 | 0.63447 / 0.63024 / 0.61959 |
| 2024-07-17 | 23 | 1.18870 / 1.51832 / 1.32327 | 1.64724 / 1.64914 / 1.64820 | 1.68467 / 1.68576 / 1.68548 |

两组气象站各配齐 18 个站时，共 67 个浮标配对。相对固定各半，默认方案在原站的气温三次都改善，平均降低 0.00478 °C。迁移站气温三次都退化，平均增加 0.00088 °C。试用海温相对 GFS 的浮标 RMSE 三次都上升。原站气温 1 次改善、2 次退化，风速 2 次改善、1 次退化。迁移站气温三次都改善，但平均只降低 0.00040 °C。

**同一次起报，在不同站点可以得到不同结论。** 1 月 17 日，试用相对 GFS 在原六站的气温 RMSE 增加 0.00244 °C，迁移六站降低 0.00104 °C。原站 USW00013748 实测 4.4 °C，GFS 已低估到 1.26986 °C，试用进一步降到 1.26513 °C。迁移站 USW00013722 实测 −1.7 °C，预报由 −4.99021 °C 变为 −4.98725 °C，低估略减。4 月 17 日，试用使浮标海温 RMSE 增加 0.36657 K，原站气温与风速 RMSE 却分别降低 0.00239 °C 与 0.01488 m/s。它们是未采用候选的原生响应，无法证明实际交付受益。

[原站变化](expand_deltas.csv) · [原站汇总](expand_summary.csv) · [迁移站变化](extra_deltas.csv) · [迁移站汇总](extra_summary.csv)。差值用各路保留五位小数的 RMSE 相减，负值代表改善，未设额外容差。

![本轮三次起报相对 GFS 和固定各半的输入及预报误差变化](expand_rmse.svg)

## 两年结果

[30 个预定过程汇总](prospective.csv)仅合并 2023 年 27 个新过程和 2024 年 3 个过程。表内依次为改善、持平、退化次数及平均 RMSE 差。左列方案减右列对照。三次历史诊断保留在[全量逐过程对照](changes.csv)，不计入本表。

| 比较 | 海温（K） | 气温（°C） | 风速（m/s） |
|---|---|---|---|
| 默认与 GFS | 0 / 30 / 0，0 | 0 / 30 / 0，0 | 0 / 30 / 0，0 |
| 默认与固定各半 | 24 / 0 / 6，−0.3487143 | 21 / 0 / 9，−0.0092760 | 15 / 0 / 15，+0.0011700 |
| 试用与 GFS | 15 / 0 / 15，+0.0705770 | 11 / 0 / 19，+0.0048463 | 16 / 0 / 14，−0.0026573 |
| 试用与固定各半 | 28 / 0 / 2，−0.2781373 | 23 / 0 / 7，−0.0044297 | 19 / 0 / 11，−0.0014873 |

30 个预定过程共 689 个浮标配对。原站 180 个站时配齐，迁移站 179 个，沿用此前 2023 年 1 月 10 日的缺测。试用相对 GFS 有 15 次海温改善，其中原站气温 7 次改善、8 次退化，原站风速 5 次改善、10 次退化。若还要求迁移站同方向改善，气温仅 4 次，风速仅 3 次。站点、格点和多路计算不能增加天气过程数。第二年只增加三次起报，区域相同，仍只检验 +3 h。不能据此判断统计显著性、跨区域推广或更长时效的预报收益。

![全量 33 个起报的误差变化，末三行为历史诊断](changes.svg)

## 如何核对实际写入和模型响应

[预先约定](protocol.md)沿用[原复核决定](../../wrf/platform_review.json)。2022 年确认期的 12 块中有 2 块局部误差增大。未预先给定可承受的局部损失，复核状态为 `UNASSESSED_TOLERANCE`。候选能生成，状态为 `TRIAL_AVAILABLE`，没有通过交付。三次起报复用同一判定，没有用 2024 年资料重选海温或调参。

- [平台和原生记录](native.csv)分别保留写入校验、原始输入与交付摘要、实际采用状态、基线和四路求解数。交付阶段 `native_writeback_verified=true` 指工程文件通过核验。后面的求解由隔离虚机单独完成。每次原始工程先跑 geogrid、ungrib、metgrid、REAL、WRF 五段。原始基线不计入四路 RMSE。
- [原生输出回读](expand_runs.json)保留每一份 GFS 的时效、清单和选定报文散列，各路主机日志与归档散列，实际海温传递、边界变动、首尾响应以及退出码。三次试用各改变 2,234 个海格，末帧 T2 分别有 3,539、3,492、3,490 格响应。WPS 原始 `met_em` 没有独立 SST，四路在副本中采用相同 `SST_UPDATE=1`、`SST_SKIN=0`。逐变量核对除海温外的驱动、掩膜和边界。REAL、第四辅助流、起报与末帧在共同支持区的海温偏差均为 0 K。默认与 GFS 的 SST、TSK、T2、U10、V10 一致。
- [海温来源和筛选](origins.json)保留 12 个 2024 年候选。10 月 17 日的先行海温服务器修订时间为同日 02:15:35 UTC，晚于 00 UTC 起报，拒绝。其余 11 个中按预定顺序取前三个，另 8 个不计入过程数。[逐日状态](expand_cases.csv)保留备用日期。GFS 实际发布晚于标称时刻，只能解释为历史重放。
- [天气观测清单](weather.json)包括 12 个 NOAA GHCNh 2024 年档。两组站号互斥，原六站用于主评估，另六站沿用[迁移复核](../README.md)的站号，仅作站点敏感性诊断。匹配起报后 3 小时，时间差不超过 10 分钟，陆格距离不超过 24 km。只用 `passed` 组计入主辅评分。原站其余质控组也在[全组指标](expand_metrics.csv)和[原站配对](expand_pairs.csv)中留存。另见[迁移组配对](extra_pairs.csv)、[指标](extra_metrics.csv)和[站次覆盖](sites.csv)。
- [浮标年档清单](inventory.json)沿用 45 个 NDBC 站号。34 个年档可用，11 个返回 404。以起报前后 10 分钟及 24 km 限制核对 REAL 实际 SST。见[逐站去向](buoy_coverage.csv)和[观测及四路海温](expand_sst_pairs.csv)。海温与浮标可能同源，两组气象站均未参与选型，但无法排除上游同化。

另见 [4 月 17 日](fields_20240417.svg)和 [7 月 17 日](fields_20240717.svg)的同色标场。每个变量在同一次起报的三个面板共用色标，跨日期色标独立。

![1 月 17 日气温和风速同色标场，圆点显示原六站预报减实测](expand_fields.svg)

## 复算和重放

本次使用 Python 3.13.9。从仓库根目录运行以下命令。脚本按现有项目环境加载 NumPy、netCDF4、requests 和 Matplotlib。仓库复算只需要已发布的明细。第二条还核对两年逐次差值表。

```powershell
python -B tools/downstream/wrf_round3_audit.py
python -B tools/downstream/wrf_round3_figures.py docs/validation/downstream/followup/wrf3 --check
```

使用本机[已核验便携环境](../../wrf/portable.md)，本轮工作目录为 `D:/Codex/EcoDataEngine-7/outputs/collab-followup/round3-wrf`。每次只启动一台无网络 WHPX 虚机，2 vCPU、768 MiB。启动阶段前要求物理及提交内存余量均至少 4 GiB，磁盘剩余至少 32 GiB。GFS 逐时次核对 171 条 GRIB2，累计下载额度为 700 次请求和 2 GiB 预留容量，账本为 `requests.jsonl`，不含先行海温、浮标和气象站年度档案。

本次队列共 15 对 REAL 与 WRF，含下载 GFS 与原生回读，用时 22 分 40 秒。GFS 账本合计 433 次请求、781,552,336 字节预留量。原生运行日志有 WHPX 的嵌套虚拟化提示，项目写入阶段也有 xarray 的可选 pseudonetcdf 后端加载警告。实际使用 netCDF4 回读，全部原生退出、物理一致性及站点复配核验通过。

输入资料已在本机时，从下列命令中略去 `screen`、`labels` 两行。下载到新目录时应先新建空目录并将 `$work` 改为该路径。归档版本变化、修订时间变化或资料缺失会阻止复用本批指纹，应保留现场。下列脚本不更新仓库明细。回读与图表输出到新建的报告目录。

```powershell
$base = 'D:/Codex/EcoDataEngine-7'
$work = "$base/outputs/collab-followup/round3-wrf"
$native = "$base/work/downstream-data-20261224/wrf/native"
$py = "$base/EcoDataEngine/.venv/Scripts/python.exe"
$env:TEMP = $env:TMP = $env:TMPDIR = $work
$env:MPLCONFIGDIR = "$work/mpl"
$env:XDG_CACHE_HOME = "$work/cache"
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:ECODATA_DS_MAX_CALLS = '0'
$env:PYTHONUTF8 = '1'
$env:MPLBACKEND = 'Agg'
$report = "$work/reports/$([guid]::NewGuid().ToString('N'))"

& $py -B tools/downstream/wrf_round3_sources.py screen $work
& $py -B tools/downstream/wrf_round3_sources.py labels $work
& $py -B tools/downstream/wrf_round3.py run $work $native --until 3
& $py -B tools/downstream/wrf_round3.py report $work $native --report $report
& $py -B tools/downstream/wrf_round3_audit.py $report --native-root $work
& $py -B tools/downstream/wrf_round3_figures.py $report --native-root $work
```

[年度数据](../../../../../tools/downstream/wrf_round3_sources.py)与[顺序队列](../../../../../tools/downstream/wrf_round3.py)分开执行。运行时在 `runner/` 下创建原脚本的独立副本，调整日期白名单、年度标识、来源清单和指纹、运行路径及批次预算。[模板指纹](templates.json)记录原始与实际脚本。评分、物理设置、站点规则、海温选型及复核逻辑不变。年度脚本保留原命名，目录中的 `expand_protocol.md` 指本批约定。队列的工作副本嵌入本机仓库路径，其散列会随绝对路径改变。

`queue.jsonl` 记录命令、UTC 起止、耗时与状态，`console.log` 汇集阶段输出。每个日期下的 `single/`、`review/model/` 和 `trial/model/` 各有 `run.log` 及 `run.tar`，原生工程、候选、决策与写入记录在 `review/` 中。创建空文件 `STOP` 可在下一阶段前停止。移走停止标记并解决实际中断原因后重跑同一命令，先复核已有完整起报。保留未完成的归档另查，不能算作成功。复核入口见[原生与站点](../../../../../tools/downstream/wrf_round3_audit.py)、[两年逐过程结果](../../../../../tools/downstream/wrf_round3_figures.py)和[回归测试](../../../../../tests/test_downstream_wrf_round3.py)。

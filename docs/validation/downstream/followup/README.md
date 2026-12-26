# 局部替代与下游复核 · 第二轮

本轮保留原评分、复核阈值与留出规则。用 `python tools/downstream/verify_followup.py` 从入库明细重算三份汇总。原始工程、气象档案和二进制输出留在 D 盘。未改论文。

## 审查入口

- **分组与安全回退**　下文给出 47 个 PM10 站的跨年复核。[PM₂.₅ 七组对照](pm25/README.md)展示 64 个目标站、128 个辅助站的分离方式、候选与默认产物的差别。
- **真实模型**　下文列出 SWAT+、WRF 的原有案例复核。另见 [CAMx 臭氧重启](window/README.md)与 [MODFLOW 6 真实工程基线](groundwater/README.md)。
- **数据和交付**　[六次示踪释放的时空覆盖](captex.md) · [大网格桌面复验与下载](desktop_replay.md) · [版本与运行核查](reproduction.md)。
- **论文结论**　[观点、证据和仍缺的实验](../../environment_review/论文证据清单.md)。同一批样本重复执行不增加独立案例数。所有本轮复跑均未调用在线推荐。

## 局部方案能否改变实际交付

当全局单源领先时，SliceLine 仍可寻找局部优势。要求同一替代方案在开发块的前后两段都显示收益，再提议分组。补样仅影响接收新样本的组。合并后重新检查替代方案，风险未通过的组保留基准。原独立确认规则不变。

用相同脚本对比 e228712 和本轮代码。[逐站修改前](before_sites.csv)与[修改后](after_sites.csv)包含自动搜索、指定决策树、分层和随机抽样结果。下表只列自动搜索全开发期，误差单位为微克每立方米。

| EPA PM10 年份 | 目标站 | 有 SliceLine 提案的站数，改前→改后 | 单源 RMSE | 候选 RMSE | 候选严重退化站日 | 通过交付 |
|---|---:|---:|---:|---:|---:|---:|
| 2024 | 16 | 4→4 | 11.7480 | 11.7139 | 0 | 0 |
| 2025 | 16 | 7→8 | 10.9244 | 11.0969 | 2 | 0 |
| 2022 追加回顾 | 10 | 2→4 | 6.7480 | 6.5604 | 8 | 0 |

42 个目标站共 2,520 个留出站日。提案覆盖扩大，候选严重退化和默认交付均未改变。不能据此声称精度提高。用 [EPA 日值](https://aqs.epa.gov/aqsweb/airdata/download_files.html)按下列顺序执行，2023 用于排除旧站。两版均用本轮脚本，仅切换 src 路径。

```
python tools/check_air_opportunity.py daily_81102_2023.zip daily_81102_2024.zip daily_81102_2025.zip daily_81102_2022.zip --dest NEW_DIRECTORY
```

### 哪一步没通过

[按站复核](air_transfer.csv)显示，自动全开发期共有 39 个站退到统一方案、2 个保留全局默认、1 个未通过分组复核。新增的 3 个提案中，2025 年第 9 站和 2022 年第 5 站未过边界连续性检查，2022 年第 4 站两组胜者相同。三处均维持原验收决定。

另用合成反例复现了三个独立问题，修复前测试失败，修复后通过。分组同名时内部用树路径区分边界，界面保留显示名。非降水变量的额外风险样本也能触发局部替代，不能充当拟合证据。这些修正未改变前述 42 站的逐站输出。[复跑记录](newest_report.json)与首轮方案使用同一份逐站表。

按[追加约定](air_extra_plan.md)引入 2021、2020、2019 年的 1、3、1 个新目标站及 10 个新辅助站。5 站共 300 个外推站日，自动全开发期 4 站两侧胜者相同，1 站验证收益不足。每站都执行了 7 种对照，默认均保留单源。2021 年分层抽样的候选在外推期改变 5 天，RMSE 从 14.47066 降到 13.60351，但未通过交付，不能视为实际增益。追加样本有限，无法证明替换与回退有稳定优势。

- [修改前](before-extra_sites.csv) · [修改后](updated-extra_sites.csv) · [原始版本清单](before-extra_report.json) · [本轮版本清单](updated-extra_report.json)
- 复现时在前述四个文件后追加 2021、2020、2019 年同名格式文件，另传入 `--extra` 并指定新输出目录。按同样顺序排除站号与坐标，处理两版时保持一致。

## 跨站与跨年复核

![两批气象站及两年流量的配对结果](transfer.svg)

[WRF 配对](wrf_transfer.csv)中，27 个新过程的原站与新站两批都改善的气温有 7 例、风速有 6 例。15 个海温改善的过程里，新站的气温改善 6 例、风速改善 7 例。每个天气过程仍只计一次。上下游误差是否同时下降取决于指标和评价站点。

[SWAT+ 配对](swat_transfer.csv)中，26 个两年都能评价的流域里，5 个流域两年的日流量 RMSE 都降低，其中 3 个流域两年都伴随峰值绝对误差上升。9 个流域两年都持平。年度分别使用相应的历史数据学习，结果只说明年度表现是否一致。[4 个缺站复查](usgs_missing.json)按原站号和 2014 年全年重新查询 USGS 日均流量，返回记录均为 0。

运行 `python tools/downstream/transfer_checks.py` 交叉核验配对表，`python tools/downstream/transfer_figure.py` 重建图。测试入口为 `tests/test_downstream_followup.py`。

## SWAT+ 流量与洪峰

重新核对 2014、2019 年共 56 个流域年度的五组输出。相对单源，交付流量 RMSE 有 19 例下降、31 例持平、6 例上升。其中 11 个改善案例的峰值绝对误差反而增大，峰日均未改变。对[这 11 例](swat_summary.csv)单看高流量日，6 例平方误差和下降，5 例上升。平均误差不能代替洪峰表现。

本轮单独重新求解 [2019 年 07020005 的交付方案](native_receipts.csv)，其余四组沿用已核验的存档。核对[流量明细](native_flow.csv)，交付相对单源 RMSE 从 30.99462 降至 30.92596 m³/s，峰值绝对误差从 41.54990 增至 43.12739 m³/s，两者模拟峰日均晚 173 天。重放使用 swat_calendar.py，汇总用 swat_calendar_report.py 与 swat_calendar_effects.py。缺失沉降资料的 2020 年未填造记录。

## WRF 站点迁移

复用已验证的 30 个天气过程与原生输出，新增 6 个 [NOAA 站点](sources.json)，179/180 个站次符合原配对条件。USW00013881 在 2023 年 1 月 10 日缺合格记录。按天气过程计数，旧的 3 个诊断过程单列。另 27 个过程中，试用方案相对单源气温 14 改善、13 退化，风速 11 改善、2 持平、14 退化。冻结的海温复核未通过，实际交付仍为 GFS。新增的是检验站点，未增加天气过程或重新求解。

- [站次配对](new_pairs.csv) · [过程清单](new_ledger.csv) · [分组误差](new_metrics.csv) · [相对两种对照汇总](wrf_summary.csv)
- 运行 `python tools/downstream/wrf_new_sites.py FOLLOWUP_ROOT NOAA_STATION_DIR NEW_OUTPUT HISTORIC_ROOT`。前者包含 wrf、wrf-expand 两批原生存档，末项为首批诊断对照。站点文件示例见 [GHCNh 2023](https://noaa-ghcnh-pds.s3.us-east-1.amazonaws.com/hourly/access/by-year/2023/psv/GHCNh_USW00013881_2023.psv)。

## CAMx 与大文件

复查 2016 年单小时重启以及 48 小时基准配对。另用 camx_point_stream.py 分块读取 point.camx.othpt.POA_OP.20160611.nc，核对 [53 个排放字段](inventory.json)的 454,958,784 个值。文件吞吐验证不计入融合收益。得州 2019 完整工程尚未获得。

Windows 源码版对符合条件的大网格逐点计算与复验启用本地检查点，重启时验证输入和已完成块。适用范围限于支持分块且磁盘空间足够的任务。较早一批相关测试 365 项通过。后续另做[桌面复验与实际下载核对](desktop_replay.md)，最新测试范围见[复现记录](reproduction.md)。

## SWAT+ 两年逐值复跑

本轮修复后的版本 e272b3f 在两个年份分别重建 30 个流域的日降水。每年均比较单源、固定、统一、复核前候选、交付五列。核查时同时比较分区集合、气象来源、站点、日期和实际交付值。

| 年度 | 分区数 | 通过 | 试用 | 交付相对单源改值的分区日 | 新旧输入不同的值 |
|---|---:|---:|---:|---:|---:|
| [2014](repeat_2014.csv) | 1,161 | 43 | 69 | 4,038 | 0 / 2,118,825 |
| [2019](repeat_2019.csv) | 1,161 | 45 | 70 | 4,269 | 0 / 2,118,825 |

60 份分区决策文件的摘要全部一致。分区日计数包括订正等实际数值变化，不能等同于第二源直接供值的天数。复用已核验的流量统计，不把重复求解计作新增案例。

另选密苏里州 Bourbeuse 河 07140103 流域（USGS 07016500），复核两年结果方向相反的案例。2014 年重新求解全部五组，350 天可评价，交付相对单源的 RMSE 增加 0.01282 m³/s。2019 年重跑候选和交付，其他三组复用输入相同的已核验结果，365 天可评价，RMSE 降低 0.06920 m³/s。7 次新增求解全部正常退出。两年的逐日配对文件和评分表分别与历史版本逐字节相同。运行日志摘要因运行时间等信息而变化。2014 年属于工程校准期，只作历史诊断。

- 2014 年 [求解记录](rerun_2014_model_audit.csv) · [逐日配对](rerun_2014_pairs.csv)
- 2019 年 [求解记录](rerun_2019_model_audit.csv) · [逐日配对](rerun_2019_pairs.csv)

沿用[原始工程及观测目录约定](../swat/calendar/README.md)。ARCHIVE 为原工程，OLD 为历史两年目录父级，NEW14、NEW19 为两个独立的新目录。逐一指定 --basins 加流域编号与一次处理完整队列等价。2014 年原生复跑前，将原 2014 年 usgs 目录内对应站的清单和清单引用的观测文件放入 NEW14/usgs。

```text
python tools/downstream/swat_replay_daily.py ARCHIVE NEW19
python tools/downstream/swat_replay_daily.py ARCHIVE NEW14 --independent OLD/inputs
python tools/downstream/swat_policy_repeat.py OLD/replay NEW19 2019 repeat_2019.csv
python tools/downstream/swat_policy_repeat.py OLD/independent NEW14 2014 repeat_2014.csv
python tools/downstream/swat_calendar.py ARCHIVE NEW19 2019 --hucs 07140103 --workers 1
python tools/downstream/swat_calendar.py ARCHIVE NEW14 2014 --hucs 07140103 --workers 1
```

## SWAT+ 哪些分区的结论依赖单日

对 2019 年获准的 45 个分区和 2020 年冻结重放，逐一核对方案、气象来源、参考站与实际五组日值。45 个分区共用 35 个参考站。这里的单位是分区，跨年使用相同规则，没有新增流域。每个有观测的改值日都计算交付与单源的平方误差差。分区全年改善时，另算去掉贡献最大一天的全年 RMSE 差。全年退化时，另算去掉损失最大一天的差。该诊断不参与原来任何评分、交付或重选。

| 年度和范围 | 可评价 | 交付优于单源 | 去掉最大收益日后不再改善 | 交付劣于单源 | 去掉最大损失日后不再退化 | 优于固定各半 | 优于统一方案 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2019 年全部获准分区 | 42 | 37 | 4 | 5 | 1 | 13 | 14 |
| 其中采用动态分组 | 32 | 28 | 2 | 4 | 1 | 10 | 12 |
| 2020 年全部冻结分区 | 40 | 31 | 3 | 8 | 6 | 18 | 18 |
| 其中采用动态分组 | 31 | 25 | 3 | 5 | 4 | 13 | 15 |

2020 年有一个有参考分区保持原值。该年 3,282 个改值分区日中 2,249 个有同期参考，未给其余日期填造真值。2019 年和 2020 年动态分组的改善数都是相对单源计算，优于固定方法和统一方案的分区更少。此结论限于已获准分区的降水，不能推断流量改善。另见[年度和方法汇总](edit_impact.csv)与[逐区影响日期及各方案误差](edit_zones.csv)。without_best 和 without_worst 为排除对应单日后交付减单源的降水 RMSE，单位 mm。用原工程目录 DATA 和含 replay、holdout、inputs 的归档 ARCHIVE，设置 PYTHONPATH 含 src、tools/downstream，运行 `python tools/downstream/swat_edit_sensitivity.py DATA ARCHIVE NEW_OUTPUT`。

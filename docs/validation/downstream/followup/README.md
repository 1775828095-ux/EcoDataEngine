# 局部替代与下游复核 · 第二轮

本轮保留原评分、复核阈值与留出规则。用 `python tools/downstream/verify_followup.py` 从入库明细重算三份汇总。原始工程、气象档案和二进制输出留在 D 盘。未改论文。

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

## SWAT+ 流量与洪峰

重新核对 2014、2019 年共 56 个流域年度的五组输出。相对单源，交付流量 RMSE 有 19 例下降、31 例持平、6 例上升。其中 11 个改善案例的峰值绝对误差反而增大，峰日均未改变。对[这 11 例](swat_summary.csv)单看高流量日，6 例平方误差和下降，5 例上升。平均误差不能代替洪峰表现。

本轮单独重新求解 [2019 年 07020005 的交付方案](native_receipts.csv)，其余四组沿用已核验的存档。核对[流量明细](native_flow.csv)，交付相对单源 RMSE 从 30.99462 降至 30.92596 m³/s，峰值绝对误差从 41.54990 增至 43.12739 m³/s，两者模拟峰日均晚 173 天。重放使用 swat_calendar.py，汇总用 swat_calendar_report.py 与 swat_calendar_effects.py。缺失沉降资料的 2020 年未填造记录。

## WRF 站点迁移

复用已验证的 30 个天气过程与原生输出，新增 6 个 [NOAA 站点](sources.json)，179/180 个站次符合原配对条件。USW00013881 在 2023 年 1 月 10 日缺合格记录。按天气过程计数，旧的 3 个诊断过程单列。另 27 个过程中，试用方案相对单源气温 14 改善、13 退化，风速 11 改善、2 持平、14 退化。冻结的海温复核未通过，实际交付仍为 GFS。新增的是检验站点，未增加天气过程或重新求解。

- [站次配对](new_pairs.csv) · [过程清单](new_ledger.csv) · [分组误差](new_metrics.csv) · [相对两种对照汇总](wrf_summary.csv)
- 运行 `python tools/downstream/wrf_new_sites.py FOLLOWUP_ROOT NOAA_STATION_DIR NEW_OUTPUT HISTORIC_ROOT`。前者包含 wrf、wrf-expand 两批原生存档，末项为首批诊断对照。站点文件示例见 [GHCNh 2023](https://noaa-ghcnh-pds.s3.us-east-1.amazonaws.com/hourly/access/by-year/2023/psv/GHCNh_USW00013881_2023.psv)。

## CAMx 与大文件

复查 2016 年单小时重启以及 48 小时基准配对。另用 camx_point_stream.py 分块读取 point.camx.othpt.POA_OP.20160611.nc，核对 [53 个排放字段](inventory.json)的 454,958,784 个值。文件吞吐验证不计入融合收益。得州 2019 完整工程尚未获得。

Windows 源码版对符合条件的大网格逐点计算与复验启用本地检查点，重启时验证输入和已完成块。适用范围限于支持分块且磁盘空间足够的任务。本轮相关测试 365 项通过，两项依赖弃用警告。

# 下游实测验证 · 流量、近地层气象和臭氧

## 追加验证

[第二轮复核与逐站明细](followup/README.md)汇总实际交付与候选的差异。[论文证据清单](../environment_review/论文证据清单.md)列出可采用的表述和样本限制。[复现记录](followup/reproduction.md)列出修复版本和测试范围。

| 新增核查 | 结果 |
|---|---|
| [SWAT+ 两年重放](followup/README.md)与[逐区敏感性](followup/edit_impact.csv) | 两年共 4,237,650 个日值与原记录一致。2020 年 40 个有实测的冻结分区中，31 个降水误差下降，8 个上升，1 个持平。未把降水误差当成流量误差 |
| [WRF 换站复核](followup/wrf_transfer.csv) | 27 个新过程里，试用气温在两批站同时改善 7 例，风速 6 例。平台仍交付 GFS |
| [CAMx 原生复跑与逐小时配对](followup/window/README.md) | 同一过程 4 次重启，后续 11 小时试用臭氧误差下降、峰时误差上升。默认保持原场 |
| [PM₂.₅ 逐站对照](followup/pm25/README.md) | 新站 32 个，2 个统一方案从漏审改为完整复核，均未获准。保留其余对照的改善和退化 |
| [MODFLOW 6](followup/groundwater/README.md) · [CALPUFF 前置数据](followup/captex.md) · [CMAQ 读入](followup/reproduction.md) | 分别完成一个真实基线、六次释放的时空覆盖核查、输入及读写验证。尚无这些实际工程的独立融合精度结论 |
| [桌面大网格](followup/desktop_replay.md) | 原始文件逆序、缓存损坏、摘要错误及下载回读测试。有效结果与独立计算逐值一致，错误记录不发布 |

| 记录 | 可以核实的内容 |
|---|---|
| [SWAT+ 六站 2015 年](swat/calendar/2015/README.md) | 30 次新增原生求解，1,843 有效站日。交付相对单源 2 改善、4 退化，相对固定 3 改善、3 退化。工程校准期数据，只作诊断，不加入独立样本。[132 个工程](swat/calendar/2020/forcing.md)均缺 2020 年有效沉降记录 |
| [WRF 新天气过程](wrf/expand.md) | 第三批完成 24 例，加原 6 例共 30 例，全部配齐六站。共用一次冻结复核，均保留 GFS。27 个新过程里，试用海温改善的 15 例中气温同步改善 7 例、风速同步改善 5 例。可用[独立核查脚本](../../../tools/downstream/wrf_published_audit.py)逐站重算，核对[有效站数](wrf/paired_coverage.csv)及[相对两种对照的差值](wrf/paired_effects.csv) |
| [CAMx 48 小时基线与峰值](camx/reference48.md) | 138 个完整留站，6,624 个站时，日峰值 MAE 10.3059 ppb。12 km 格点不合规，未评分。双网格官方结果只说明基线误差，不说明本地订正收益 |
| [PM10 跨年复核](../environment_review/air_2025/README.md) | 与本系列前两批无重合的 48 站。常规交付未变，差值特征试验仅 1 个目标站通过，剔除该站后总体收益消失 |
| [大网格中断续算](../environment_review/grid_transfer.md) | 恢复 99 块、发现 1 块损坏并补算，全部 135,334,401 个值与独立进程从头执行相同 |

## 前一阶段核验

[论文观点与证据缺口](../environment_review/论文证据清单.md) · [界面登记与求解日志](inspection/README.md) · [复现工具](../../../tools/downstream/)

| 模型 | 比较单位 | 平台实际交付相对单源 | 解释与限制 |
|---|---|---|---|
| [SWAT+](swat/calendar/README.md) | 30 个不同流域，2014 年有 26 个可评分，2019 年有 30 个 | 日流量 RMSE 在 2014 年有 8 个改善、14 个持平、4 个退化，在 2019 年有 11 个改善、17 个持平、2 个退化 | [2014 洪峰](swat/calendar/2014/peaks.csv)与[2019 洪峰](swat/calendar/2019/peaks.csv)显示全年误差下降的 19 个流域年中，11 个洪峰误差增加。[2020 年迁移](swat/calendar/2020/transfer.csv)仅核验降水 |
| [WRF](wrf/trial_extra.md) | 本轮 5 个新起报中有 3 个完成，2 个未通过海温版本预检。[旧 3 例](wrf/trial.md)单列 | 6 个已评分过程均保留 GFS，近地气温和风速持平 | 新例对固定各半，气温 2 个改善、1 个退化，风速 1 个改善、2 个退化。试用候选已实际送入模型，见[分层结果](wrf/trial_combined_summary.csv) |
| [CAMx](camx/restart_experiment.md) | 2016 年同一过程的下一小时，237 个留出站 | 默认回退，O₃ RMSE 同原场 13.29187 ppb，比固定各半高 0.90649 ppb | [四种输入与默认值](camx/restart_metrics.csv)中，试用候选为 12.10345 ppb，75 站绝对误差增加。只在离线脚本完成，得州 2019 未运行 |

## 修复范围与版本

基线为本机工作树 `e8c8695`，含队友 `main@624a36f`。以下为本地协作分支的分项提交。原生工程、模型安装、完整日志和原始资料留在本机。新一轮复算目录为 `D:/Codex/EcoDataEngine-7/outputs/collab-followup`。没有修改论文、线上推荐额度、评分或风险门槛。

| 提交 | 问题和处理 | 验证依据 |
|---|---|---|
| `565e0a4` | SWAT+ 无有效雨量参照曾被当作持平。区分缺参照，回验冻结归档 | 55 项定向测试。280 条方案记录对应 253 次不同原生求解，降水回读最大差 0 mm。没有重复启动已成功的运行 |
| `1e91fa2` | CAMx 首时初值单位与时间对应未确认。另开有收支证据的重启研究 | 78 项测试。四种不同输入、两小时连续积分均完成，默认复用相同的原场。详见[数值告警与限制](camx/restart_experiment.md) |
| `23cd29f` | 分组合并可能恢复被否决的父方案。修正相同替代结果合并和嵌套回退 | [原版与修复版的 PM10 对照](../environment_review/air_transfer.md)，复核前后通过全部配对统计检查 |
| `84cd806` | 分块中断后遗留半成品，旧回执可能被覆盖，时间标签可能误配 | [36 GiB 核验](../environment_review/grid_transfer.md)及移动场三种块长对照，见[故障测试](../../../tests/test_frozen_publication.py) |
| `fe2e91e` | WRF 已冻结海温候选未执行，无法比较未采用的输入 | 69 项测试。新增 18 对 REAL、WRF 求解，按过程计数，见[逐例记录](wrf/trial_extra.md) |

分组、分块和数值图执行回归共 128 项通过、1 项未通过。`tests/test_numerical_dag.py::test_existing_pool_not_expanded` 依赖历史文件 `output/capability_final_acceptance/frozen_generic_pool.json`。本机和队友主分支均缺该清单，上游验收记录也缺失，没有用当前算法注册表反推历史的 34 项。GOLEM 0.5.0 在隔离目录运行，图端口绑定测试已过。xarray 加载可选的 pseudonetcdf 时出现警告，已用可用的 NetCDF 后端回读数据。

下文按时间保留早期记录。各批次有重合，不能把不同年份的同一流域或同一起报的不同方案累加为独立案例。

## 前期复核

- [SWAT+ 跨年核验](swat/calendar/README.md)覆盖同一批 30 个流域。2019 年获准增强的分区由 35 个增加到 45 个，32 个实际使用了当日第二源。2014 年单独检验留出时段，2020 年只做冻结规则迁移。各年份的降水验证和原生流量验证分别列出。
- [WRF 平台海温复核约定](wrf/platform_protocol.md)列出独立的开发、确认和下游评价时段。[历史决策](wrf/platform_review.json)记录了海温权重选择和最终回退依据。
- [CAMx 重启场核查](camx/restart01.md)说明 01 UTC 瞬时重启场的物质收支，以及它和整小时观测、00 UTC 初始场的区别。

## 原批次验证

**平台交付对下游模拟的影响需要逐步核对。** 30 个 SWAT+ 流域有 8 个在测站上游实际改写了降水。这 8 个流域的上游雨量代理误差都略有下降，日流量 RMSE 却有 2 个升高。WRF 还发现海温写入成功后，近地层气温和风速可能完全不变。CAMx 已能读入真实工程并求解，原始初始场的浓度单位仍限制订正。

按[协作需求](../../../协作需求.md)执行。采用队友的 `main@624a36f` 和分组复核 `f15b5f6` 的集成版本 `4e2c2f0`，保留首批和北部批次的冻结结果。沿用评分和交付规则，未改论文。实验使用本地候选，`ECODATA_DS_MAX_CALLS=0`，未调用在线推荐或上传原始数据。仅在本轮工程和数据范围内核验。

## SWAT+ · 同一流域五组配对

[30 个流域的完整结果与复现](swat/expanded/README.md) · [逐例指标](swat/expanded/metrics.csv) · [原生求解记录](swat/expanded/runs.csv) · [流量过程线](swat/expanded/README.md#怎样复核这批结果)

每个 HUC8 只统计一个 USGS 测站的河段出口，共 30 个不同流域，2019 年有 9,211 个合格站日。经核验的 150 条方案记录中，133 次实际求解、17 次同输入复用。各方案在 2019 年以外的输入一致。未按流量结果重选方案。

| 交付相对各对照 | RMSE 降低 | 持平 | 升高 | 交付减对照的范围（m³/s） |
|---|---:|---:|---:|---:|
| 原始单源 | 6 | 22 | 2 | −0.04208 至 +0.00163 |
| 固定方法（原降水和邻站 IDW 各半） | 13 | 3 | 14 | −3.07313 至 +3.36552 |
| 统一方案 | 10 | 3 | 17 | −3.90870 至 +6.20113 |
| 复核前候选 | 7 | 3 | 20 | −0.55134 至 +0.86462 |

- **22 例持平的原因**　14 例保留原雨量，8 例的降水改动全部在测站上游范围以外。[河网影响](swat/expanded/exposure.csv)按实际写入和连通关系统计。
- **直接贡献与历史订正**　7 个流域的测站上游直接采用当日辅助雨量，5 例改善、2 例退化。另 1 例仅使用历史订正，日流量改善。6 例日流量改善中有 5 例的峰值绝对误差增大。[雨量与流量](swat/expanded/rain_vs_flow.csv)列出同一断面、同一方案的两类差值。
- **复核的影响**　复核前候选相对单源 20 例改善、3 例持平、7 例退化。复核后交付减少了下游退化，也失去了部分改善。[逐例对照](swat/expanded/vs_single.csv)仅作归因诊断。对同一批 2019 年标签重新选图将失去留出评价的意义。

[误差分布](swat/expanded/rmse_changes.svg) · [逐月误差与合格日](swat/expanded/monthly_comparison.svg) · [筛选过程](swat/expanded/screening/README.md) · [早期密苏里州](swat/README.md)和[明尼苏达州](swat/north/README.md)各 3 例已计入合计。

## WRF · 同域三个天气过程

已在 [D 盘便携 Linux 环境](wrf/portable.md)运行 WPS 4.3.1 和 WRF 4.3.3。2023 年 3 月 31 日、6 月 30 日、9 月 30 日分别用原 GFS 路径、原海温与同日 OISST 各半、平台同日海温替换做 3 小时回算。每次起报的前一天资料在起报前一秒截止，平台均拒绝写入。同日资料覆盖起报之后的时段，以下均属开发诊断，正式融合验证 0 例。

[原始配置](wrf/retrospective.md)的三次起报各改动 2,186 个海温格点，回读确认改动保留至 +3 小时。但在 `sst_update=0` 和 `sst_skin=0` 下，近地层气温和风速均未改变。[物理响应图](wrf/feedback.svg)展示同一海温改动在几种物理设置下的差异。

另用 [海温更新诊断](wrf/physics.md)固定 `sst_update=1`，在同一配置内比较三路方案。下表依次给出原始、固定各半、同日替换三路 +3 小时 RMSE。每次仅有 6 个站各一个时次。

| 起报日 | 2 m 气温（°C） | 10 m 风速（m/s） |
|---|---|---|
| [3 月 31 日](wrf/update_metrics.csv) | 2.37356 / 2.37393 / 2.37212 | 1.58120 / 1.57822 / 1.57409 |
| [6 月 30 日](wrf/20230630/update_metrics.csv) | 2.10152 / 2.09912 / 2.09771 | 1.51861 / 1.51939 / 1.51879 |
| [9 月 30 日](wrf/20230930/update_metrics.csv) | 1.91541 / 1.91618 / 1.91716 | 1.23959 / 1.23975 / 1.24004 |

同日替换相对该组原始路径，3 月两项误差均略降，6 月气温略降而风速略升，9 月两项均略升。原配置 9 次、海温更新 9 次、3 月另测皮温 3 次，共 21 个求解配置，仅计 3 个天气过程。

[扩样记录](wrf/expansion.md)保留三个过程的对照。开关改变会影响控制场，不能跨配置选优。实际预报仍需核验起报时可获得的海温产品、平台复核和独立留出时段。

## CAMx · 首小时求解和外部站点核对

[公开工程与复现步骤](camx/public740.md) · [分区结果](camx/public2016_regions.csv) · [站点留出诊断](camx/public2016_heldout.csv) · [得州 2019 目标工程](camx/README.md)

在 D 盘编译 CAMx 7.20 和 7.40。使用官方 7.40 的 2016 年 6 月 10 日基准，36 km 主网格完成首小时求解，退出码 0。14,378 个表层格点与 EPA AQS 00–01 UTC 时段对位，1,144 站覆盖 837 个单元，臭氧 RMSE 12.716 ppb。得州 56 站的 RMSE 为 12.844 ppb。回顾性分组另有 237 个留出站，属于同一次模拟，不另计过程。尚未评估峰值或融合增益。

两套经核实的化学机制支持原名转换，保留物种、单位检查和原有数值。初始场允许原样保留带符号的投影坐标，改动坐标或层高会被拒绝。官方初始场 O₃ 标为 `mol hr-1`，无法直接用浓度观测替换，前一小时平均至起报瞬时的对应关系也未经确认。本轮保留原文件。得州 2019 Release 3 的分发域名未能解析，缺少匹配的工程配置和驱动。2016 年基准不能替代这项验证。

## 论文适用范围和复核

- 论文可列出站点上游写入、日流量响应、洪峰误差与气象物理设置的差异。仍缺跨水文年、跨天气过程的预先留出确认，以及空气质量多方案对照。尚无证据表明多源融合能普遍提高下游模拟精度。详见[论文证据清单](../environment_review/论文证据清单.md)。
- 选做项维持原范围。CMAQ 缺 EPA 2018 工程和匹配的 I/O API 环境。MODFLOW 6 保留[既有合成对照](../environment_review/下游复核.md)，缺同含水层辅助源和独立井水位。CALPUFF 尚无 DATEM 释放与 CALMET、CALPUFF、CALPOST 三段对应的运行记录。
- [复现工具](../../../tools/downstream/)与汇总表、SVG 已随代码保存。模型程序、原始输入、逐条观测和完整运行日志留在本机 `D:/Codex/EcoDataEngine-7/work/downstream-data-20261224`。本轮通过命令行运行，尚无桌面端操作截图。

本轮相关测试 202 项通过，8 条警告来自 pandas 日期属性弃用和 xarray 可选的 pseudonetcdf 读取器。原生输出由 netCDF4 成功读取。请在仓库根目录运行以下命令。将 `$Work` 设置为本地资料目录，两个 CAMx 环境变量指向官方样例。

```powershell
$env:CAMX_TEST_DATA = "$Work/camx"
$env:CAMX_PUBLIC_DATA = $env:CAMX_TEST_DATA
$checks = (Get-ChildItem tests/test_downstream_*.py).FullName
python -B -m pytest -p no:cacheprovider -o addopts='' -q @checks tests/test_registered_conversion.py tests/test_camx_mechanism_variants.py tests/test_camx_initial.py tests/test_camx_emissions.py tests/test_camx_boundary.py
python -B tools/downstream/swat_rollup.py --out docs/validation/downstream/swat/expanded --audit
```

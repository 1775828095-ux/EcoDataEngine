# CAMx 7.40 在 01 UTC 重启后的臭氧对照

**原规则保留原场，下一小时相对原样持平，比固定各半高 0.90649 ppb。** 在 237 个预留站，未采用的试用候选将 RMSE 从 13.29187 降到 12.10345 ppb，但有 75 站的绝对误差变大。全量 O₃ 对照的 RMSE 为 11.94601 ppb。此例说明回退可能错过平均改善，同时也避免了部分站点退化。候选结果不计为平台交付收益。

本试验沿用 [2016 年公开样例](public740.md) 同一污染过程。新增独立过程 0 个，得州 2019 求解仍为 0 个。没有改动 00 UTC 的 INITIAL 文件、平台算法、复核标准或界面。[原 00 UTC 约定](initial_review_2016.md) 的单位、网格冲突和历史时间支持问题依然存在。

## 为什么改从 01 UTC 开始

[重启核查](restart01.md) 已验证 01 UTC 的 116 个物种、20 层、36 km 网格和 O₃ 物质量。首小时结束后已有两种可对齐的量，即前一小时的模拟均值和相同小时的 AQS 均值。两者之差用于估计残差，假设该残差可短时延续到 01 UTC。这里只检验这个假设对下一小时模拟的影响，不能把小时均值当瞬时真值，也不能据此估算 01 UTC 的真实输入误差。

[先定方案](restart_protocol.md)（换行统一为 LF 后的 SHA-256 为 `48ce7dd593542969f371759c9eab5ad015c69a9e4fd364c423d7f68d845ec13d`）。在读取 01–02 UTC 评价值之前，按 00–01 UTC 已归档配对、原始格点分组和平台复核结果固定各路输入。最早的基线已经看过 00–01 UTC 全站结果，属于回顾性重放。AQS 档案不保证起报当时实时可用，上游工程是否曾用这些站校准不明。

| 分组 | 站 | 36 km 格点 | 用途 |
|---|---:|---:|---|
| 增量来源 | 456 | 337 | 同格前一小时平均残差，三个格距内按距离平方倒数插值 |
| 选型 | 202 | 157 | 在前一小时对原场权重 0.25、0.5、0.75、0.9、0.95 按空间等块 RMSE 选型 |
| 复核 | 249 | 165 | 在前一小时对选定权重一次复核 |
| 预留 | 237 | 178 | 只对下一小时仍同址且合格的站评分 |

各组格点和站号互斥。选型和复核阶段均用前一小时的空间样本，未在多个时间段检验残差持续性。邻近站空间相关，同格多个站也不能当作独立过程。

## 平台复核

[冻结决定](restart_decision.json) 的 SHA-256 为 `eeb0e81e834b3c7f7f4b5b041957e29ae1a187cd70e709323a1a29c626f013e3`。沿用工作副本 `e8c8695` 的 `fusion.primary_weighted_mean`、各半混合算子、质量检查、空间分块及 `blocked_confirmation_v2_aggregate_risk`。原场权重 0.25 入选。16 个空间块等权 RMSE 如下，单位 ppb。

| 00–01 UTC | 原场 | 全量辅助估计 | 入选候选 |
|---|---:|---:|---:|
| 选型 | 11.02048 | 7.97204 | 7.80791 |
| 复核 | 12.09006 | 8.76277 | 8.78186 |

相对原场，候选复核等块 RMSE 降低 3.30820 ppb，但 2 块 RMSE 或 MAE 变差，局部风险容限未指定，状态为 `TRIAL_AVAILABLE`。相对选型较优端点即全量估计，复核等块 RMSE 增加 0.01909 ppb，状态为 `CONFIRMATION_FAILED`。两个比较均未获得推荐。平台规则默认保留原场，候选只作为事先登记的研究对照。不得凭下一小时结果改选。

## 原生读入和范围

原始和默认两份重启文件均与 master05 的 `.inst` 逐字节相同，只做一次实际求解。固定各半、全量 O₃ 和候选三路各改 4,154 个地表格点，负值截断未触发。只在副本改动第一层 O₃ 的大端单精度数据区，前后全部字节、边缘和未涉及的格点保持原样。按同一时刻气温、气压在 ppb 和 μmol/m³ 间换算，重启文件回读最大绝对差低于 0.000004 ppb。CAMx 7.40 的 `IO_bin/readcnc.f` 在重启时直接读取内部浓度。核查原生日志中 01 UTC 重启路径、读取记录、收支起始 O₃ 物质的量、正常完成和原生逐时平均结果。收支核对仅验证全域总量，尚未对求解器内存逐格采样。

平台 [CAMx 工程入口](../../../../src/ecodata/interface/camx_external_project.py) 仍只接非重启控制。本试验用原有平台数值和复核模块决定输入，另用离线研究脚本写重启副本并驱动原生求解器。它没有证明 GUI、转换服务或注册求解器支持重启。固定、全量和试用方案均非默认交付。

## 下一小时同站评价

2016 年 6 月 10 日 01–02 UTC，237 个预留站全部符合原质量和位置要求，分布于 178 个格点。缺测、质控不合格或位置不一致合计 0 站。各路用同一批站点等权计算，单位为 ppb。偏差为模拟减观测，RMSE 差为该路减对应对照。逐站变化按绝对误差相对原样分别列出降低、持平和增加的站数。末列为全网格模拟浓度相对原样发生变化的格点数。

| 方案 | RMSE | MAE | 偏差 | RMSE 差对原样 | RMSE 差对各半 | 逐站降低 / 平 / 增加 | 输出变化格数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原样重启 | 13.2919 | 10.2606 | +5.2928 | 0.0000 | +0.9065 | 0 / 237 / 0 | 0 |
| 固定各半 | 12.3854 | 9.4946 | +4.2687 | -0.9065 | 0.0000 | 163 / 2 / 72 | 7391 |
| 全量订正 O₃ | 11.9460 | 9.0429 | +3.2514 | -1.3459 | -0.4394 | 160 / 2 / 75 | 7499 |
| 试用候选 | 12.1035 | 9.2357 | +3.7598 | -1.1884 | -0.2819 | 160 / 2 / 75 | 7466 |
| 默认回退 | 13.2919 | 10.2606 | +5.2928 | 0.0000 | +0.9065 | 0 / 237 / 0 | 0 |

4 路不同重启输入和另 1 路连续积分的原生退出码均为 0。连续积分从原 00 UTC 初值直接运行到 02 UTC，其第一小时与 master05 逐格相同，第二小时与原样重启在 13,883 格存在差异，第二小时逐格 RMSE 为 0.016709 ppb，最大绝对差为 0.24379 ppb。重启本身产生了小幅数值差异，原因尚未单独分解。全部订正均以同一原样重启为对照。

[站点指标](restart_metrics.csv) · [输入与实跑摘要](restart_runs.json) · 同批逐站数据、地理位置和时段保留于本地 `result/pairs.csv`。

![同站误差、RMSE 与绝对误差累计分布](restart_errors.png)

![原样在起始时刻和评价小时的场，以及全量订正相对原样的差值](restart_response.png)

## 验证记录

[新增测试](../../../../tests/test_camx_restart_experiment.py)覆盖冻结分组、留站泄漏、错时、残差插值、重启外圈、权重和整套实跑证据。首轮一个合成插值断言逐位比较 10 与 10.000000000000002，改为只容许 1e-14 的浮点绝对误差。未改生产算法、评分或录用条件。连同原有重启、初始场、公开工程、提取、观测和机制变体，开启真实数据检查后 78 项通过。保留本地 `pytest-run.log` 和 `pytest-run2.log`。可选 `pseudonetcdf` 因 Python 不提供 `unittest.makeSuite` 发出一项警告，读取采用可用的 NetCDF 后端。

## 运行保护与告警

最初尝试连续积分和固定对照时，物理可用内存与可提交额分别为 5,617 / 2,914 MiB 和 5,227 / 4,719 MiB。两次均被既有 5,120 MiB 启动门槛拦截，未启动求解器。本地分别保留 `continuous-failed01/run.json`、`fixed-failed01/run.json`。后续改为在启动前最多等待 900 秒，不修改保护阈值。运行期间仍按原来的 2,048 MiB 门槛监控。

第二次连续积分在可提交额降至 2,040 MiB 时按保护中断，退出码 1，详见 `continuous-failed02/run.json`。这次结果不参与检验。固定对照的一次等待进程在启动求解器前停止（`fixed-waiting02/preflight_stop.json`）。将预检环境的数学库线程数设为 1 后，预检进程私有内存提交从约 2.38 GB 降至 0.16 GB。连续积分不再加载无关的重启核验模块。保留原生单进程设置和保护阈值。只用前一小时的记录复核，单线程重放的选型分数、复核分数和决定与原结果一致。

沿用原工程 `Ignore_Emission_Dates=.true.`，三份点源排放时标并非全部同日。保留原程序关于下垫面未提供淡水覆盖、启用内联卤素排放时会应用于所有水体的警告，以及标准输出末尾的 IEEE_INVALID_FLAG、IEEE_UNDERFLOW_FLAG、IEEE_DENORMAL 提示。只核查表层 O₃ 全场的有限性、时次、单位和质量收支，不能从该检查排除其他物种或中间计算的数值问题。

## 得州 2019 资料

本机复查 [TCEQ 工程说明](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/tx2019) 得到 HTTP 200，页面为 175,537 字节。[Release 3 目录](https://amdaftp.tceq.texas.gov/TXO3/camx/dfw_hgb_fy26_s08/) 和备用域名 `amdaftp1.tceq.texas.gov` 均在 DNS 阶段报 11001。公开可检索的[项目编译清单](https://amdaftp.tceq.texas.gov/TXO3/camx/dfw_hgb_fy26_s08/camx_code/)只列出 Makefile、参数头和说明。[官方建模技术支持文档第 6 节](https://www.tceq.texas.gov/downloads/air-quality/sip/ozone/dfw/naaqs-2008/23107sip_2008dfw_sev_ad_appa_tsd_pro.pdf/%40%40download/file/23107SIP_2008DFW_Sev_AD_AppA_TSD_pro.pdf#page=128)指向同一资料站并提供另行索取气象资料的渠道。未找到可直接取得该完整工程的官方替代镜像。无注册、对外邮件或在线推荐请求。探测日志在本地 `tceq-direct.log`。

## 复现

使用 [master05 归档、便携求解器和 AQS](public740.md)，包括原运行收据、`aqs/pairs.csv` 和 `predefined`。三个脚本核对本地原归档指纹，其他构建或重建的时间戳不同会停止，不能直接替代本次冻结归档。输出与数据目录置于同一盘。保留本机 5120 MiB 启动门槛和 2048 MiB 运行保护。原始资料、站点逐时配对、完整输入、控制、命令、日志和模型输出均在资料盘保存。本次工作路径为 `D:/Codex/EcoDataEngine-7/outputs/collab-followup/camx`，复现时另建目录。

```powershell
$python = 'D:/Codex/EcoDataEngine-7/EcoDataEngine/.venv/Scripts/python.exe'
$camx = 'D:/Codex/EcoDataEngine-7/work/downstream-data-20261224/camx'
$work = "D:/Codex/EcoDataEngine-7/outputs/collab-followup/camx/replica-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Path $work | Out-Null
$env:TEMP = $env:TMP = $env:TMPDIR = $env:MPLCONFIGDIR = $work
$env:ECODATA_DS_MAX_CALLS = '0'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONPATH = 'src'
$env:CAMX_PUBLIC_DATA = $env:CAMX_TEST_DATA = $camx
$env:CAMX_RESTART_DATA = $work
& $python -B tools/downstream/camx_restart_review.py $camx $work
if ($LASTEXITCODE) { throw 'Review did not complete' }
foreach ($arm in @('original','full','trial','fixed','continuous')) {
    & $python -B tools/downstream/camx_restart_native.py $camx $work $arm
    if ($LASTEXITCODE) { throw "CAMx failed for $arm" }
}
& $python -B tools/downstream/camx_restart_score.py $camx $work "$work/result"
& $python -B -m pytest -q -p no:cacheprovider -o addopts='' tests/test_camx_restart_experiment.py tests/test_camx_restart_audit.py tests/test_camx_initial_contract.py tests/test_downstream_camx_public.py tests/test_downstream_camx_extract.py tests/test_downstream_camx_ozone.py tests/test_camx_mechanism_variants.py
```

[复核与重启文件回读](../../../../tools/downstream/camx_restart_review.py) · [原生运行](../../../../tools/downstream/camx_restart_native.py) · [同站配对、计分和作图](../../../../tools/downstream/camx_restart_score.py)

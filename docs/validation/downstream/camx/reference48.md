# CAMx 公开基线的 48 小时臭氧评价与重启试验局部损失

**138 个留站有连续 48 小时合格观测，主网格逐时 RMSE 为 13.1471 ppb。** 两天的逐时偏差从 +4.8645 降至 +1.1495 ppb，日峰值 MAE 却从 9.2899 升至 11.3218 ppb。两天共用同一过程，不能将逐日、逐站或逐时记录当作独立案例。

## 资料和评价边界

[预先写下的规则](reference48_plan.md)固定 2016-06-10 00 UTC 至 06-12 00 UTC、[原先分组](initial_review_2016.md)中的 237 个留站、全时段共同站和逐 UTC 日峰值。采用 [CAMx 7.40 官方双网格测试](https://www.camx.com/download/camx-test-case/)的归档平均输出与配套日志。两天均有完成标记，主网格步数分别为 120 和 142，次日使用重启文件。本轮核对的是发布方已经运行的结果，没有新增本机原生求解或独立污染过程。

此前的[本机研究](restart_experiment.md)只跑单主网格，且已查看最早两个小时。不能把两小时结果拼进双网格官方输出或把官方峰值当作订正效果。迄今没有任何订正方案的 24 小时求解证据。档案中点源并非全部与模拟同日，历史校准是否曾使用这些站点也未确认。

[AQS 2016 年逐时臭氧](https://aqs.epa.gov/aqsweb/airdata/hourly_44201_2016.zip)按 [master05 相同清洗规则](public740.md)处理。从 237 个预留站取得 11,126 个符合条件的站时，位置或基准有变的站为 0 个，99 站缺至少一小时。其余 138 站位于 109 个 36 km 格点，共 6,624 个站时与 276 个完整站日。未补值，未按误差删站。每个 UTC 日取实测和模拟最高一小时均值，持平取最早。峰时误差按小时直接相减，不跨日折返。下表偏差为模拟减实测，浓度单位为 ppb。

| UTC 日期 | 逐时 RMSE | 逐时 MAE | 逐时偏差 | 峰值 MAE | 峰值偏差 | 峰时 MAE（小时） |
|---|---:|---:|---:|---:|---:|---:|
| 6 月 10 日 | 13.1239 | 9.9723 | +4.8645 | 9.2899 | −2.7367 | 6.8551 |
| 6 月 11 日 | 13.1703 | 10.1847 | +1.1495 | 11.3218 | −7.5976 | 6.7101 |
| 两日合计 | 13.1471 | 10.0785 | +3.0070 | 10.3059 | −5.1672 | 6.7826 |

[完整指标](reference48_metrics.csv) · [原生文件与配对指纹](reference48.json)。上图逐时画相同站群的均值，下图画各站日峰值绝对误差的累积分布，后者使用各站自己的峰值时刻。

![官方主网格逐时臭氧与日峰值偏差](reference48.png)

## 被拦截的子网格

沿用平台下游提取的 6,370 km 球面 Lambert 投影和单轴 10 m 中心偏差上限。主网格两天均为 0 / 14,378 格超限。12 km 内嵌网格两天均有 14,992 / 22,050 格超限，两个方向的最大绝对偏差分别为 12.54 和 24.59 m。辅助 X 轴首个值首日为 −2,502 km、次日为 486 km，与网格原点 468 km 加半格所得 474 km 均不一致。原检查在 `grid_cells` 抛出 `Inconsistent CAMx X grid centres`，保留初次失败记录，后续只跳过不合格的网格。没有用其他文件的坐标覆盖，不作 12 km 误差或分辨率收益比较。

## 既有 01–02 UTC 重启研究的损失分布

以下是独立于上表的事后描述，沿用 [既有重启研究](restart_protocol.md)的 237 个留站和已锁定的方案。计算各站的绝对误差减去原样重启的绝对误差，正数表示退化。没有按这些值重选方案或修改风险阈值。

| 方案 | 改善 / 平 / 退化 | 平均变化 ppb | 第 95 百分位 ppb | 最大损失 ppb |
|---|---:|---:|---:|---:|
| 固定各半 | 163 / 2 / 72 | −0.7660 | +1.6658 | +9.2191 |
| 全量 | 160 / 2 / 75 | −1.2177 | +3.4302 | +18.2715 |
| 试用候选 | 160 / 2 / 75 | −1.0249 | +2.4877 | +13.7633 |
| 默认回退 | 0 / 237 / 0 | 0 | 0 | 0 |

[损失明细汇总](restart_losses.csv)显示，178 个留出格点中有 46 个格点包含多个站。固定各半有 9 格出现同一格内部分站改善、部分站退化。全量和候选各有 10 格。三路订正各自的最大改善与最大损失都出现在同格的不同站。模型给同格各站的预测完全相同，而实测有差异，单个格点的改动可能对它们产生相反影响。仅根据一个网格的平均表现无法判断每个站是否获益。

## 当前可复现的重启范围

[原有离线复核](../../../../tools/downstream/camx_restart_review.py)重新生成五份重启文件。与上轮真实求解输入逐份核对 SHA-256，原样与默认回退共用一份，固定、全量、试用各有一份。决定文件指纹与[原决定](restart_decision.json)完全相同。真实 01 UTC 控制文件交给 [现有工程入口](../../../../src/ecodata/interface/camx_external_project.py)时，由非重启条件明确拦截。该入口还把重启引用标记为非活动，并要求在模型日志中找到 INITIAL 文件。仅移除重启判定会把初始条件和重启混在一起。要支持这类输入，须按 `Restart` 选择活动依赖，核查时间、网格、化学物种顺序、原生浓度单位和边界字节，分开保管研究组与实际交付组，再验证日志中的实际读取和首项物质量。此次未改产品源码。

[得州 2019 官方说明](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/tx2019)本轮 HTTP 200。访问 [Release 3 工程目录](https://amdaftp.tceq.texas.gov/TXO3/camx/dfw_hgb_fy26_s08/)、初边界目录与备用域名时，本机均报告 TLS 连接意外结束。未获得完整的官方替代工程。没有注册、发信或使用在线推荐。

## 复现和检查

使用 `1b86ade` 上的 [master05、官方结果和 AQS 归档](public740.md)，以及原重启实验留存的 `result/pairs.csv`、控制和输入。下方命令从仓库根目录执行，输出目录需新建。本机完整配对与逐站峰值分别在 `D:/Codex/EcoDataEngine-7/outputs/collab-followup/camx-next/final/pairs48.csv`、`peaks48.csv`，初次坐标失败记录 `48.log` 和本次访问记录 `official_probe.log` 在其父目录，均不入库。

```powershell
$python = 'D:/Codex/EcoDataEngine-7/EcoDataEngine/.venv/Scripts/python.exe'
$camx = 'D:/Codex/EcoDataEngine-7/work/downstream-data-20261224/camx'
$old = 'D:/Codex/EcoDataEngine-7/outputs/collab-followup/camx'
$new = "D:/Codex/EcoDataEngine-7/outputs/collab-followup/camx-next/recheck-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Path $new | Out-Null
$env:PYTHONPATH = 'src'
$env:ECODATA_DS_MAX_CALLS = '0'
$env:TEMP = $env:TMP = $env:TMPDIR = $env:MPLCONFIGDIR = $new
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:CAMX_PUBLIC_DATA = $env:CAMX_TEST_DATA = $camx
$env:CAMX_RESTART_DATA = $old
$env:CAMX_FOLLOWUP_DATA = $new
& $python -B tools/downstream/camx_reference48.py $camx $old "$new/final"
& $python -B tools/downstream/camx_restart_review.py $camx "$new/reproduction"
& $python -B -m pytest -q -p no:cacheprovider -o addopts='' tests/test_camx_reference48.py tests/test_camx_restart_audit.py tests/test_camx_restart_experiment.py tests/test_downstream_camx_public.py tests/test_camx_initial_contract.py tests/test_downstream_camx_extract.py tests/test_downstream_camx_ozone.py tests/test_camx_mechanism_variants.py
```

[配对、计分、作图和重启损失统计脚本](../../../../tools/downstream/camx_reference48.py) · [测试](../../../../tests/test_camx_reference48.py)。开启实文件后八个测试文件共 87 项通过。可选 pseudonetcdf 插件仍报 unittest.makeSuite 兼容性警告，已正常读取全部所用的 NetCDF 文件。

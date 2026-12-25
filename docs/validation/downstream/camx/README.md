# CAMx · 得州 2019 逐时臭氧

**得州 2019 已准备观测，原生求解 0 例，可评价的模拟过程 0 例。** [计划窗口表](cases.csv)中的三个编号用于准备独立污染过程。运行前需要核实起报时刻、网格、历史校准和实际输入。不能把站点数、小时数或通过程序测试的数量当成案例数。另备的[公开 2016 工程和便携编译环境](public740.md)已完成 36 km 主网格首小时原生求解和 1,144 站实测配对，该小时仅有原始方案。[下一小时的重启试验](restart_experiment.md)另跑了原样、固定各半、全量和试用候选。平台复核规则保留原场，237 个留站的 RMSE 与原样持平，比固定各半高 0.90649 ppb。该试验属于同一过程，不增加独立案例。

## 场景与能否运行

- [得州环境质量委员会 2019 年工程](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/tx2019)选用 2019 基准年度 Release 3，5、7、9 月的 `bc19_19xxx.release3`，要求 CAMx 7.20、CB6 r5。网站列出的输入与控制文件分发目录是 `/TXO3/camx/dfw_hgb_fy26_s08`。本次访问 `amdaftp.tceq.texas.gov` 未能解析域名。官方批量 SFTP 要求注册。
- D 盘原有的 `cmax big test` 含 2022-06-10 起 48 小时的两幅 air_temperature 网格和一份 TMP 气温表，缺臭氧初始场、边界、排放、气象全套文件和控制文件。平台登记的 CAMx 7.40 求解器和工程路径不存在。本机没有已安装的 WSL 发行版。得州工程未运行，无退出码、模型日志或模拟结果。未调用 DeepSeek，未计算任何模拟精度。
- 平台[外部工程入口](../../../../src/ecodata/interface/camx_external_project.py)要求 7.40 化学参数、非重启和 1 至 60 分钟的积分。不得改版本头或截短时段。后续应在有对应 [CAMx 7.20](https://www.camx.com/download/source/) 和完整原工程的 Linux 环境中，先用该工程原配置跑单源基线。

## 观测与冻结规则

[美国 EPA AQS](https://aqs.epa.gov/aqsweb/airdata/download_files.html) 的 [2019 年逐时臭氧压缩包](https://aqs.epa.gov/aqsweb/airdata/hourly_44201_2019.zip)和[字段定义](https://aqs.epa.gov/aqsweb/airdata/FileFormats.html)用于本次准备。站号来自州、县、站码，时次取 GMT 开始时间。每行指一个连续小时的平均值，ppm 乘 1,000 得 ppb。保留得州代码 48、44201、POC 1、FEM 或 FRM、无备注的有限值，以及经纬度在得州外接范围内、坐标基准为 NAD83 或 WGS84 的站点。剔除同站同小时重复键和位置有变动的站。该筛选规则只限定实验样本，不代替官方质量认证。

原始压缩包共 69,524,611 字节，CRC 通过，SHA-256 为 `04b98a2622acc718bd41d9d2d3830d23e0d4d765d252d80dc759088dc4e8c44e`。全国 9,156,542 条，得州 615,714 条，筛选后 471,723 条，共 57 个站。开发 34 站，复核 14 站，独立留出 9 站。三个窗口合计 610 条独立区观测，其中 408 条来自 17 个完整站日。9 月只剩一个完整留出站，保留该窗口并标记覆盖不足，不据此推断全州效果。

| 编号 | 拟起报时刻 UTC | 前一小时开发站 | 前一小时复核站 | 留出站 | 留出观测条数 | 完整留出站日 |
|---|---|---:|---:|---:|---:|---:|
| TX19-0515 | 05-15 06:00 | 32 | 13 | 8 | 188 | 6 |
| TX19-0712 | 07-12 06:00 | 34 | 12 | 9 | 214 | 8 |
| TX19-0907 | 09-07 06:00 | 34 | 14 | 9 | 208 | 1 |

- 先按经纬各 0.25° 的格子固定用途。同一格同一用途，跨月不变。用格子索引的 SHA-256 模 5 分配 3 份开发、1 份复核、1 份独立留出。仍需向工程提供方核查站点是否参与原模型校准。未隔离开发区边界附近的空间相关性。
- 每月 4 至 24 日，在 06:00 UTC 的备选起点上向前看 24 小时，要求至少 8 个开发站具有完整数据。按各站小时峰值的中位数最高选 1 天，持平取最早。只用此前开发站的实测选日，独立留出站浓度不参与排序。这个设计关注高臭氧后的过程，不保证覆盖当月最高峰或代表全季。
- 每个窗口保存开发与复核站的前 30 天记录，以及独立站的后 24 小时，文件分目录并在本地记录哈希。起报前最后一个完整小时只可作为有时间支持说明的历史约束，不能视为瞬时浓度。若工程实际起点不符，应在任何评分前重设并重新冻结方案。
- 原始 ZIP、站点坐标及逐时数据只留本地。工作目录为 `downstream-data-20261224/camx`，本次平台整合版本为 `4e2c2f0`。工作区使用仓库的 Python 依赖。复现时新建独立输出目录。

```powershell
$Camx = 'D:/Codex/EcoDataEngine-7/work/downstream-data-20261224/camx'
python tools/downstream/camx_ozone.py prepare --archive "$Camx/checks/hourly_44201_2019.zip" --work "$Camx/replication"
python -m pytest -q tests/test_downstream_camx_ozone.py
```

## 求解条件具备后

1. 固定排放、气象、边界、参数和时段，保存各组原始工程配置、求解器版本、命令、输入哈希、实际加载的物种与数值、运行日志、退出状态以及时序结果。先检查重启状态是否绕过初始场。分开记录原始、固定方法、平台实际交付、全部订正四组，完整保留平台的拒绝及回退。通过独立站实测评分前，不得用其浓度参与选型、校准或复核。
2. 用 [camx_extract.py](../../../../tools/downstream/camx_extract.py) 从每组原生逐时平均结果提取相同站点的值。先核对冻结表哈希，只读站点信息和时间覆盖，不用浓度筛站。四组分别指定一个完整覆盖窗口的 NetCDF。下方文件名仅示意本地路径。脚本生成 `model.csv`、零基行列映射 `cells.csv` 和记录输入输出哈希、网格及单位的 `extraction.json`。
3. `compare` 只进行站点表数值核查。用同一批具备 24 个小时实测的站，逐项对齐所有方法。缺失、坐标不同、重复或时段长度不合格时停止。主指标为逐站逐时 RMSE，另报平均偏差与各站日内最高小时浓度的 MAE，单位 ppb。配对表和指标只保存在实验目录。此输出无法单独证明实际运行过模型，需与前述原生证据一起审查。

```powershell
$run = "$Camx/TX19-0515"
python tools/downstream/camx_extract.py --work "$Camx/replication" --case TX19-0515 --output "$run/extracted" `
  --original "$run/original.avrg.grd01.nc" --fixed "$run/fixed.avrg.grd01.nc" `
  --approved "$run/approved.avrg.grd01.nc" --all-corrected "$run/all_corrected.avrg.grd01.nc"
python tools/downstream/camx_ozone.py compare --work "$Camx/replication" --case TX19-0515 --model "$run/extracted/model.csv" --output "$Camx/TX19-0515-pairs"
```

### 原生格式与实文件检查

依据 [CAMx 7.20 官方源码](https://www.camx.com/getmedia/CAMx_v7.20.src.220430.tgz) 中的 `IO_NCF`、`CAMx/getznth.f` 和 `CAMx/lcpgeo.f90`。源码包 SHA-256 为 `68245b1588f5ca659d97cecef6ac0c3f7244de3ff0c0898ef9d7c5a9d0a21509`。

- 得州入口核对版本 7.20、CB6r5、`CAMx_NAME` 和 `FILEDESC` 均为 `AVERAGE`。要求所有变量的 `TFLAG`、`ETFLAG` 一致，按模型时间加 `ITZON` 小时得到 UTC，完整、连续且每段一小时。读取 `O3(TSTEP,LAY,ROW,COL)` 的模型第 1 层，ppmv 或 ppm 乘 1,000，ppbv 或 ppb 原值。质量浓度、瞬时场、缺测和负模拟值均停止处理。
- 仅接入 Lambert 正形圆锥投影。按 CAMx 半径 6,370 km 的球面投影原站经纬度，保留 NAD83/WGS84 标记，忽略两基准的细微角度差，边界附近应人工复核。用文件二维经纬度反查网格中心，允许单精度舍入误差至多 10 m 且不超过格距 1%。取站点所在单元，含西南边界、排除东北边界。越界直接报错，不裁剪或删站。四组需同网格、同层数、同化学配置标记。仍需另查实际层高、工程参数和运行证据。

[官方测试包](https://www.camx.com/download/camx-test-case/)中 `outputs/CAMx.v7.40.36.12.20160611.avrg.grd01.nc` 的 SHA-256 为 `f080bb8c42c46674552d87403831bb840113f55d3ecef878b8b64537f9a0b90b`。在原文件自身的 2016-06-11 UTC 时段测试，北纬 30°、西经 97.1° 落在第 21 行、第 70 列（零基），共 24 小时，首末值 38.766619、21.365074 ppb。用同一文件请求三个 2019 窗口均因日期不符被拒绝。这里只核验读取和错期拦截，四组提取至计分另用合成测试。尚无得州 7.20 的实际输出可验。

本地 `$Camx` 下保留源码、[官方输出归档](https://www.camx.com/getmedia/CAMx7-40-test_run-outputs-260801.tgz)（`740-stream.tgz`）、上述单个 NetCDF 和 `frozen` 观测目录。复现时把同名 NetCDF 放在该目录根部，用 `prepare` 生成 `frozen`，设置以下环境变量启用实文件测试。

```powershell
$env:CAMX_TEST_DATA = $Camx
python -B -m pytest -q -p no:cacheprovider -o addopts='' tests/test_downstream_camx_extract.py tests/test_downstream_camx_ozone.py
```

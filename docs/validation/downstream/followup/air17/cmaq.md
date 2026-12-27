# CMAQ 12US1 官方构建与四季起报核实

**已找到原方案配套的构建源码。四个目标起点仍没有直接可用的重启文件。** 沿用[原约定](../cmaq4/plan.md)，目标为 2018 年 1、4、7、10 月各 15 日 00 UTC 起的 24 小时。本轮核验目录和时标，未编译、运行或评分。

## 已核验的构建目录

[CMAS 数据字典](https://cmas-equates.s3.amazonaws.com/EQUATES_Data_Dictionary_for_CMAS_Data_Warehouses.html)将 12US1 版本标为 CMAQ v5.3.2.1。文件名里沿用 v532。[EQUATES 编译说明](https://github.com/lizadams/EQUATES_BENCHMARK)列出了相对 v5.3.2 的修复。直接用 v5.3.2 原版编译，不能据此宣称复现了相同版本。

- 从 [UNC Dataverse 数据集](https://doi.org/10.15139/S3/F2KJSK)取得 [EQUATES_CMAQv5321_12US1_bld.zip](https://dataverse.unc.edu/api/access/datafile/7519825)。下载 3,435,847 字节，摘要与官方 MD5 一致。SHA-256 为 `43cbb1f7403a28cfb81ae4d90b204147738b65ea02f16f2b0ee21880fefbd764`。
- 读取全部 294 个成员并核对压缩包完整性。目录为 `BLD_CCTM_v532_intel18.0_STAGE`。配置中确认 `cb6r3_ae7_aq`、`acm2_stage`、`depv/stage`，编译命令使用 mpiifort 和 icc。还需配齐 MPI、I/O API、NetCDF 等兼容依赖后编译和验证。归档内关键文件摘要和原始目录名见[核验记录](cmaq_build.json)。
- 另核查了 [EPA v5.3.2 小域说明](https://github.com/USEPA/CMAQ/blob/5.3.2/DOCS/Users_Guide/Tutorials/CMAQ_UG_tutorial_benchmark.md)和[三份官方示例目录项](https://drive.google.com/drive/folders/1jAKw1EeEzxLSsmalMplNwYtUv08pwUYk)。该样例可单独测试 2016 年 7 月 1–2 日美国东南部 100 × 80 × 35 小域运行环境。年份、区域和版本与本任务不同，未下载示例或计为本批验证。

## 起报时间与备选路径

[EPA 输入说明](https://www.epa.gov/cmaq/data-download-step-2)及 [2018 年重启目录](https://drive.google.com/drive/folders/1H9Nw88ZXGwCm2Iegx5UAI1V_17wApeJx)中可见 24 份 CGRID 文件，每月仅 1 日和 15 日。查验四个月的[八个实际文件头和第 1 层臭氧摘要](../cmaq7/restart.json)，重读 SDATE、STIME 和 TFLAG。文件名日期为模拟日，内部起报时刻属于次日。

- 各月 1 日文件从 2 日 00 UTC 开始。要到 15 日 00 UTC，必须先连续积分 312 小时。这是两时刻之差。EPA 同时建议新应用预热 2–4 周。若要求满足该建议，应从更早的同源状态继续积分。
- 各月 15 日文件从 16 日 00 UTC 开始，已晚 24 小时，不能回填前一天。未找到这四个月 14 日对应的公开同版重启文件。以前已经核验的地表小时对照缺少完整垂直层和化学状态，不能代替 CGRID。

仅为估计补验条件，对上述真实起报时刻做[留出站观测盘点](cmaq_starts.csv)。重读 2018 年 [EPA AQS 原包](https://aqs.epa.gov/aqsweb/airdata/hourly_44201_2018.zip)，复核原四个窗口的覆盖统计与存档一致后，再逐一统计八个备选时间的观测。沿用 9 个留出站，每个站须有 24 个连续小时。

| 起点，UTC | 1 月完整站日 | 4 月 | 7 月 | 10 月 | 合计完整站日 | 完整站日可评价站时上限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 日 00 时 | 6 | 9 | 8 | 9 | 32 | 768 |
| 16 日 00 时 | 7 | 7 | 7 | 8 | 29 | 696 |

优先保留 15 日原协议。若另开工程短时验证，可考虑各月 2 日。当天已有[气象、合并排放时标和侧边界起点抽查](../cmaq8/README.md)。16 日只有侧边界起点抽查，未核对该日全部气象和排放时标。两条路线都还需完整的三维重启、配套介质与土壤状态、气象、边界、排放文件和运行控制。表中仅表示实测可用性，不能算作已完成求解、独立工程数或精度提升。

## 复查

在仓库根目录运行。CACHE 仅保存公开源码压缩包及元数据，AQS 是 2018 年 EPA 原始 ZIP，IC 是[已核验的八组文件头与臭氧片段目录](../cmaq7/README.md)，OUT 使用新目录。首次运行加 `--fetch`，离线复核时去掉该参数。不会解压执行源码，也不会自动下载大型求解输入。

~~~powershell
$env:PYTHONPATH='src;.;tools;tools/downstream'
python tools/downstream/cmaq17_sources.py CACHE AQS IC OUT --fetch
python -m pytest tests/test_cmaq17_sources.py tests/test_cmaq7_restart.py tests/test_cmaq8_inputs.py
~~~

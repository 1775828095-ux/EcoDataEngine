# CMAQ 四季输入核验

固定 2018 年 1、4、7、10 月各 15 日 UTC 00 时起的 24 小时，沿用[原约定](../cmaq4/plan.md)。[上轮重启时标](../cmaq7/README.md)已证明，各月 1 日文件实际起始时间为 2 日 UTC 00 时。每月仍须从 2 日开始预热 312 小时。没有把 16 日资料倒填到 15 日。

## 本次补到哪一步

1. 从 [EPA EQUATES](https://www.epa.gov/cmaq/data-download-step-2) 的 [2018 输入](https://drive.google.com/drive/folders/1xlmNjqFjNx_TxghVdtABbcy6P_p-o3yW)获得 [63 个清单和归档编号](manifest.csv)。4 月 12 日气象清单由 [9 个 tar 成员头](april12.json)逐个补查。56 天每天列有 9 个 MCIP 文件、1 个 EPIC 文件和 1 个合并排放文件，[616 个成员](coverage.csv)合计 424,888,116,588 字节。该量是清单文件大小之和，并非下载量。
2. 从 METCRO3D 与合并排放归档中分别读取 [112 个实际文件](clocks.csv)的 tar 头、384 KiB HDF5 前缀和完整 TFLAG 数据块。核验投影、起点、12 km 格距、459 × 299、每日 25 个时间点（含次日零点）、每点 15 个气象和 63 个排放变量。共核对 109,200 对日期与时间，包含相邻文件共用的端点。检查失败会停止，不以文件名替代内部时标。未检验每小时的全部数值，也未证明点源与在线排放配置完整。
3. [侧边界文件](boundary.json)按月核验完整文件长度与头部，读取 2 日、15 日、16 日 UTC 00 时三个时刻的 258 个物种时间标记和 O₃ 浓度，共 12 × 35 × 1,520 = 638,400 个值。数值由 ppmV 换算成 ppbv，不作为独立观测。全时段边界场仍未逐值检查。
4. [层界面核对](vertical.json)表明四个早期重启、四个侧边界与 56 个 METCRO3D 的 36 个层界面及顶压相同。三类文件的 VGTYP 都是 -9999，仍须查模型配置确认垂直坐标定义。未据此宣称输入可完整互换。

**未运行本批 CCTM。** 还缺与 v5.3.2、CB6r3、AE7、STAGE 对应的完整工程、输入与可执行文件。分段校验摘要仅对应实际读取的区段。边界浓度、既有地表资料或其他版本的基准均未计作四季原生求解。

[公开 EQUATES 脚本](https://github.com/lizadams/EQUATES_BENCHMARK/blob/main/CCTM/scripts/run_cctm_2017_12US1_EQUATES.csh)可参考 STAGE 与输入路径的配置方式。该脚本标为 v5321，面向 2016 年 12 月至 2017 年 1 月，不能直接用作这里的 2018 年运行记录。

## 复查

需 Python、requests、NumPy、netCDF4 和 h5py。CACHE 和 IC 为两个空的本地缓存目录。首次运行加 `--fetch`，离线重验时去掉。先按[上轮方法](../cmaq7/README.md)在 IC 中核验重启头。以下命令从仓库根目录运行。

~~~powershell
$env:PYTHONPATH = 'src;.;tools;tools/downstream'
python tools/downstream/cmaq8_tar.py CACHE --fetch
python tools/downstream/cmaq8_inventory.py CACHE --fetch
python tools/downstream/cmaq8_boundary.py CACHE --fetch
python tools/downstream/cmaq8_clocks.py CACHE --fetch
python tools/downstream/cmaq8_vertical.py CACHE IC
python -m pytest -q tests/test_cmaq8_inputs.py
~~~

归档编号、成员偏移、文件大小和所读片段摘要保留在 CSV 中。脚本只读指定范围，旧缓存缺失或不匹配时须另建目录核对，不会自动改用另一版本。

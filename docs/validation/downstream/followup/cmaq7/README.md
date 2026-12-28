# CMAQ 四季起报时间与地表臭氧检查

目标为 2018 年 1、4、7、10 月各 15 日 UTC 00 时起的 24 小时，沿用[原计划](../cmaq4/inventory.md)。核对了 [EPA EQUATES](https://www.epa.gov/cmaq/data-download-step-2) 的 [2018 年 12US1 CGRID](https://drive.google.com/drive/folders/1H9Nw88ZXGwCm2Iegx5UAI1V_17wApeJx) 共 8 个对象。下表的臭氧值是起报场第 1 层的全网格算术平均值，只说明读到了实际浓度。

| 文件日期 | 内部 UTC 起报日期 | 与目标起点的关系 | 1 / 4 / 7 / 10 月平均臭氧（ppbv） |
|---|---|---|---|
| 各月 1 日 | 2 日 00 时 | 早 312 小时，须先连续积分 13 天 | 30.39 / 35.96 / 31.94 / 29.22 |
| 各月 15 日 | 16 日 00 时 | 晚 24 小时，禁止用于目标起报 | 31.44 / 37.50 / 33.19 / 30.95 |

## 平台用法

在安装了 NumPy、netCDF4、requests、SciPy 和 xarray 的平台环境运行[起报检查程序](../../../../../src/ecodata/models/cmaq7_restart.py)。目录可放置原名完整文件，或使用下列命令按需获取两个数据片段。离线复核时去掉 `--fetch`。导出地表数据时指定未占用的路径，省略 `--surface` 则只生成核对清单。

~~~powershell
$env:PYTHONPATH = 'src'
python -m ecodata.models.cmaq7_restart CACHE --fetch --surface CACHE/surface.nc
python -m pytest -q tests/test_cmaq7_restart.py
~~~

每个对象只读前 196,608 字节及 548,964 字节的第 1 层 O₃。核验对象长度、NetCDF 经典 64 位偏移格式、网格投影、层数、单位、224 个变量的 TFLAG、SDATE、STIME 及两段联合摘要。此读取器只适用于清单中的 8 个固定版本。实际时标决定起报时间。地表数据从 ppmV 换为 ppbv，以原投影下格心坐标导出。8 × 299 × 459 共 1,097,928 个数值及时间、坐标、单位已从新 NetCDF 读回比对。[逐文件结果](restart.json)保存原名、对象标识、时间差和两段摘要。

**尚不能用来启动原生求解。** 本次取得的片段不足以构造 35 层、全物种重启场。该批文件标识为 v5.3.2、CB6r3、AE7、STAGE。现有其他版本的基准、M3DRY 边界和不同化学机制的求解器不能直接混用。还需完整且配置相符的早期重启文件、必要的配套状态、连续 13 日预热和目标日的气象、排放、边界及可运行的 CCTM。未用 16 日数据回填 15 日，未将起报浓度当作独立观测计分。

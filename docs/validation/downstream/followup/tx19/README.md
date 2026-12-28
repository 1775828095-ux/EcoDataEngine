# 得州 2019 年 CAMx 臭氧独立观测预检

**三个候选窗口有 15 个完整留出站日，最多可配对 360 个站时。原生工程尚未取得，三个窗口都未启动 CAMx，也未评分。**

## 逐站核实

用 [EPA AQS 2019 年臭氧原始压缩包](https://aqs.epa.gov/aqsweb/airdata/hourly_44201_2019.zip)复跑原筛选流程。从全美 9,156,542 条记录中读取得州 615,714 条，保留 471,723 条。按原有 0.25° 经纬度网格划分开发、复核和独立评价，全年分别为 34、14 和 9 个站。只有开发站用于选择日期。开发和复核文件各取起点前 30 天，评价站取起点起的 24 小时。核对全部九份时序文件的摘要、时区、坐标和站点用途，原 ppm 换算为 ppb。详见[原始记录清单](manifest.json)。

| 拟起点，UTC | 有效站时 / 应有站时 | 缺行 | 满 24 小时的站 | 可用于完整日配对的站时上限 |
|---|---:|---:|---:|---:|
| 2019-05-15 06 时 | 188 / 216 | 28 | 6 | 144 |
| 2019-07-12 06 时 | 214 / 216 | 2 | 8 | 192 |
| 2019-09-07 06 时 | 208 / 216 | 8 | 1 | 24 |
| 合计 | 610 / 648 | 38 | 15 站日 | 360 |

[逐站明细](coverage.csv)按 UTC 起始小时列出缺口（如 0908T04 表示 9 月 8 日 04 时）。逐条返回原始表核对，38 个缺口均无对应行。5 月 TX-355-0026 整窗缺失，9 月有 8 站均缺 9 月 8 日 04 时。三个窗口均完整的只有 TX-245-0102。沿用完整站日规则，不插值，不因留出结果换日期。之后还要核实模式网格、起算时刻与四路模拟输出，实际可评价站日可能更少。

## 工程获取

[TCEQ 项目页](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/tx2019)可读。复查 Release 3 目录 `/TXO3/camx/dfw_hgb_fy26_s08/`，本次环境访问主、备文件主机及代码、气象、排放、初边值等路径时，均在 TLS 阶段中断。见[连接记录](access.json)。这只说明本次连接失败。尚未取得完整输入、重启或运行脚本。不得借用[2016 年现有工程](../camx3/README.md)代替 2019 年跨季节试验。

## 复现

在仓库根目录运行，ARCHIVE 为上述原始 ZIP，FRESH 为未创建的输出目录，OUT 为已创建的证据目录，CACHE 为网页缓存目录。仅第一个命令需要联网。

```text
python tools/downstream/tx19_access.py CACHE OUT/access.json
python tools/downstream/camx_ozone.py prepare --archive ARCHIVE --work FRESH
python tools/downstream/tx19_holdout.py ARCHIVE FRESH OUT
```

对比 FRESH 内的 manifest.json 和 OUT 内的 coverage.csv。若 EPA 更新原包，摘要不符会停止，需另建批次。

# 得州臭氧公开模拟档案与留出观测

**这次取得了可复核的跨季节历史基线。** 同一批 7 站、12 个完整站日上，CAMx 逐小时 RMSE 比 CMAQ 大 2.50 ppb，日峰值绝对误差却小 0.50 ppb。两者的网格、配置及发布时间不同，没有据此更换算法或认定融合提升。该对照没有新增本机原生求解。

![逐时误差及日峰值对照](ozone.png)

## 样本和结果

沿用[固定站点和日期](plan.md)与原来的误差算法。只对同一站 24 个连续小时都有实测、位置可比、模式结果完整的窗口计分。峰值并列取第一次，偏差为模拟减实测。共同窗口是 2019 年各自合格样本的交集，不能再加到总数中。

| 模式和范围 | 站数 | 站日 | 站时 | RMSE | MAE | 偏差 | 峰值绝对误差 | 峰时绝对误差（小时） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CMAQ 2018 | 8 | 16 | 384 | 9.59 | 8.36 | +0.51 | 6.75 | 5.81 |
| CMAQ 2019 | 8 | 13 | 312 | 10.49 | 8.36 | −3.65 | 7.80 | 2.23 |
| CMAQ 2019 共同窗口 | 7 | 12 | 288 | 10.70 | 8.47 | −4.54 | 8.13 | 2.33 |
| CAMx 2019 全部合格窗口均可配对 | 7 | 12 | 288 | 13.20 | 9.59 | +8.38 | 7.63 | 2.83 |

浓度单位均为 ppb。2018 年 1、4、7、10 月 15 日从 UTC 00 时开始。2019 年 5 月 15 日、7 月 12 日、9 月 7 日从 UTC 06 时开始，分别有 5、6、1 个共同站日。9 月不能代表整个秋季。查看[每窗统计](summary.csv)、[逐站误差](station.csv)、[逐时值](paired.csv)和[全部 90 组覆盖检查](coverage.csv)。

## 怎样核对位置和时间

1. 从 [EPA AirData](https://aqs.epa.gov/aqsweb/airdata/download_files.html) 的 44201 小时观测重新生成两年样本，逐站核对[原 2018 年](../cmaq4/aqs_hours.csv)和[原 2019 年](../tx19/coverage.csv)的留出时数。评分使用原实测。历史模式档案自带的观测只用来核对，不填补缺测。
2. [TCEQ 得州 2019 年资料](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/tx2019)中采用[逐站时序](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/ts)的 CAMx 7.20、CB6R5、4 km 双线性结果。[EPA EQUATES](https://cmas-equates.s3.amazonaws.com/equates-site-compare/readme.html)采用 CMAQ 5.3.2、12US1、12 km 小时站点结果。按 [sitecmp 的时间含义](https://github.com/USEPA/CMAQ/blob/main/POST/sitecmp/README.md)和得州这批站记录的 UTC−6 标准时对齐，未按夏令时平移。
3. 按[网格投影](https://www.epa.gov/system/files/documents/2024-02/2018_emismod_tsd_july2022.pdf#page=83)核对位置。TX-479-0016 的 CMAQ 站位相差约 1.39 km，落入不同列，两种模式均未采用该站。TX-245-1035 的 CMAQ 网格相同，CAMx 插值所用的四个邻格却有变化，故仅排除 CAMx。对比资料是事后空间核查，未按误差筛站。

## 原生复跑还缺什么

得州 [工程服务器](https://amdaftp.tceq.texas.gov/user/index.php)的[本轮访问记录](tx_access.json)显示在 TLS 连接阶段中断，尚未取得对应的 2019 年工程。CMAQ 的[全年清单和文件头](../cmaq4/inventory.md)能定位气象、排放和边界，缺四个时刻可兼容的起报状态和匹配的求解环境。[读取两份官方样例的起报场文件头](example_ic.json)，CAMx 父网格起点为 2016 年 6 月 10 日，CMAQ 起点为 2018 年 7 月 1 日，网格 100 列、105 行。两个文件均不对应指定窗口。核查覆盖起始头部 192 KiB，未据此判断整个工程文件完整性。历史输出不能用于给本地融合结果补分。

## 复算

保留[来源地址与摘要](archive.json)。从项目根目录运行，将 CACHE、OUT 替换为独立缓存、输出目录。两个观测 ZIP 需与原实验所用版本匹配。官方对象、观测样本或站点集合变化会中止原批复算，须另开批次。

~~~text
python tools/downstream/equates_hourly5.py CACHE/equates
python tools/downstream/tx19_series5.py CACHE/tx
python tools/downstream/air5_reference.py CACHE hourly_44201_2018.zip hourly_44201_2019.zip
python tools/downstream/air5_compare.py CACHE OUT
python tools/downstream/air5_verify.py OUT
python tools/downstream/air5_plot.py OUT
python tools/downstream/tx19_access.py CACHE/probe OUT/tx_access.json
python tools/downstream/air5_initial.py CMAQ_EXAMPLE.zip CAMX_EXAMPLE.zip OUT/example_ic.json
python -m pytest tests/test_air5_archive.py -q
~~~

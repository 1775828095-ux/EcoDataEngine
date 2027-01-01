# 得州 2019 年臭氧跨时段核验

**把原来的订正方法固定，再向后检验 58 天。** CAMx 地表小时 RMSE 从 10.453 降到 9.723 ppb。7 个有完整资料的站中，3 站改善、2 站保留原值、2 站退化。9 月虽然小时 RMSE 下降，日峰值误差却上升。本轮只检验已发布的站点结果，没有新增三维初始场写入或原生积分。

![全部站日误差变化和两组代表过程](transfer.png)

## 评价范围

1. 沿用[原有站点和档案](../air5/archive.json)，按[本轮约定](plan.md)把 5 月 15 日、7 月 12 日、9 月 7 日三个旧评价日排除。取每个评价日之后至月底的所有日期。实测只来自 [EPA AQS 小时臭氧](https://aqs.epa.gov/aqsweb/airdata/hourly_44201_2019.zip)。当地标准时固定为 UTC−6，小时以区间起点计。站日须连续 24 小时可配对，峰值并列取首次，误差按模拟减实测。
2. [原开发站订正规则](../camx8/plan.md)仅使用原起点前 30 日的实测。先按小时算好全部 9 个预留站的[订正表](frozen.csv)，再读取后续实测。旧评价日没有观测的 TX-355-0026 也保留在 5 月盘点中，使用同一站在 7、9 月登记的一致坐标并核对全年站址。没有使用后续实测拟合、调权或改门槛。
3. [TCEQ CAMx 7.20 Release 3](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/ts) 为 4 km 双线性站点值，[EQUATES CMAQ 5.3.2](https://cmas-equates.s3.amazonaws.com/equates-site-compare/readme.html) 为 12 km 站点值。对各模式分别复核站码、位置、时间和档案内附观测，保留全部缺口和不一致记录。每种模式各检查 522 个站日。两者共同完整的站日只有 286 个，合计 6,864 个站时。

## 哪些情况没有改善

| 时段 | 完整站日 | 小时 RMSE，原值 → 订正 | 峰值绝对误差，原值 → 订正 | 峰时误差，小时 | 改善 / 持平 / 退化站日 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 月 16–31 日 | 77 | 11.779 → 10.673 | 8.563 → 8.146 | 2.974 → 3.156 | 44 / 14 / 19 |
| 7 月 13–31 日 | 102 | 9.574 → 8.775 | 5.867 → 5.684 | 2.363 → 2.137 | 52 / 27 / 23 |
| 9 月 8–30 日 | 124 | 10.270 → 9.845 | 5.537 → 5.839 | 3.331 → 2.750 | 53 / 31 / 40 |
| 全部 | 303 | 10.453 → 9.723 | 6.417 → 6.373 | 2.914 → 2.647 | 149 / 72 / 82 |

浓度单位为 ppb。按站日的小时 RMSE 判断方向。CAMx 的 7,272 个站时中有 5,544 个具备足够邻站。TX-203-0002 和 TX-355-0026 在 150 km 内未找到 3 个合格开发站，对应 72 个完整站日保留原值并计分。

- TX-085-0005 的平均偏差从 +2.44 变成 −3.68，小时 RMSE 从 7.50 升至 8.00。TX-245-0102 的平均偏差从 +4.15 变成 −3.39，小时 RMSE 从 8.30 升至 8.74。固定订正可能使局部偏差反向，即使平均偏差的绝对值减小，逐时误差也可能扩大。
- 按距离旧起点的天数分段，1–7 天、8–14 天及第 15 天起的小时 RMSE 分别降低 1.35、0.26、0.61。每段包含的日期和站点不完全相同，不能据此推断统一的订正有效期。
- CMAQ 有 329 个完整站日。限于相同的 286 个站日，CAMx 原值、历史订正及 CMAQ 原值的小时 RMSE 依次为 10.179、9.465、8.687。模式和分辨率不同，不能把差异归因于单个算法。图中的两个案例分别取共同站日里最接近各自改善或退化组中位差值的站日。

[逐站日覆盖](coverage.csv) · [去重的 8,304 个站时及坐标](paired.csv) · [每日误差](days.csv) · [逐站归纳](sites.csv) · [全样本与共同站日汇总](scores.csv)

## 预检修正与复查

另见 [CMAQ 配套源码与四季起报核实](cmaq.md)。本轮从 UNC Dataverse 取得 12US1 官方构建目录，核验八个起报时刻，并逐一盘点可用于短时补验的观测覆盖。

- 历史订正的冻结函数会再次检查时间窗、小时长度、整点、缺失时刻和无效浓度。修复前，直接传入未知窗口、过早记录、非整小时、缺失结束时标、错位时刻或负哨兵时，可能得到错误的中位数。旧实验的上游文件已经过核验。修改后复算 [Air5](../air5/README.md) 和 [CAMx8](../camx8/README.md)，两套结果共 10 个文件的内容均与存档一致。
- 原来 CAMx 二进制主网格重启预检仅读取头部。现在按 CAMx 7.20 和 7.40 的 `IO_bin/wrtcon.f` 核对网格、物种表、重复时标、文件长度及各层记录边界。只读标签与记录标记，跳过大数组。截断、缺层、时间冲突、物种错序和损坏的尾标都能拦截。用已存 2016 年 7.40 工程[复核](inventory.json)得到 158 × 91 格、20 层、116 种物质，保留原排放日期警告。此检查不验证每个浓度的物理合理性。
- [得州工程说明页](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/tx2019)可以读取。本轮访问主备工程目录时均在建立 TLS 连接时中断，见[访问记录](access.json)。没有取得匹配的 2019 年三维输入和重启文件。CMAQ 原生复跑仍需要[同期工程和求解器](../cmaq8/README.md)。现有证据支持讨论历史订正的跨时段表现，不能证明平台写入初始场后提高了下游模拟精度。58 天使用原有预留站，不能按 58 个独立工程或新增站点统计。

## 复现

按 [Air5](../air5/README.md) 准备 CACHE 下的 tx 和 equates 文件夹，AQS 指向上文的 EPA 原始 ZIP。OUT 使用新目录。DATA 和 RESTART 分别为 [CAMx 2016 基准与已准备的重启输入目录](../camx7/README.md)。图形需要微软雅黑、思源系 Noto Sans CJK SC、黑体或等线。前两条实验命令不需要本地求解器。

~~~powershell
$env:PYTHONPATH='src;.;tools;tools/downstream'
python tools/downstream/camx17_transfer.py AQS CACHE OUT
python tools/downstream/camx17_plot.py OUT
python tools/downstream/camx7_verify.py DATA RESTART OUT/inventory.json
python tools/downstream/tx19_access.py PROBE OUT/access.json
python -m pytest tests/test_camx17_transfer.py tests/test_camx17_restart.py tests/test_camx8_history.py tests/test_air5_archive.py tests/test_camx7_windows.py
~~~

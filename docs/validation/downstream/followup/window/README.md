# CAMx 7.40 臭氧订正的持续时间

**同一次污染过程中的后续表现。** 2016 年 6 月 10 日在 36 km 主网格上从 01 UTC 重启。四套输入分别模拟至 13 UTC。模型正常退出、原生小时质量清单齐全，首个小时各自与原存档逐格相等。后续 11 小时未用于选权重或改交付。参见[预先约定](../camx_window.md)、[输入与求解摘要](verification.json)和[前次决策](../../camx/restart_protocol.md)。

[固定留站](coverage.csv)共 237 个。162 个站有全部 11 次合格观测，另有 66 个站缺 1 小时、8 个站缺 2 小时、1 个站缺 8 小时。所有方案均使用这 162 站的 1,782 个[配对站时](pairs.csv)。时刻按 UTC 小时起点记，平均浓度单位 ppb，坐标基准见 datum。以 02–13 UTC 内最大小时均值作为窗口峰值，同值取最早小时。

| 方案 | RMSE | MAE | 平均偏差 | 峰值 MAE | 峰时 MAE（小时） |
|---|---:|---:|---:|---:|---:|
| 原场重启，亦为默认交付 | 14.968 | 11.602 | +7.696 | 8.939 | 2.716 |
| 固定各半 | 14.821 | 11.468 | +7.550 | 8.632 | 2.778 |
| 全量订正臭氧 | 14.692 | 11.355 | +7.406 | 8.479 | 2.846 |
| 平台试用，原场占 25% | 14.754 | 11.407 | +7.478 | 8.552 | 2.802 |

试用组相对原场的站时 RMSE 降低 0.214 ppb，相对固定组降低 0.067 ppb。按站分别计算，试用组相对原场 123 站改善、39 站退化，相对固定组 122 站改善、40 站退化。默认与原场逐值相同，相对固定组 39 站改善、123 站退化。三种订正均使窗口峰值幅度更接近观测，峰时平均绝对误差却更大。不能将试用组记为实际交付，不能推出日峰值或跨季节效果。此次未新增独立污染过程，未检验 PM₂.₅。

![逐时误差、全站变化分布与两端站点过程线](ozone.png)

[全部指标](metrics.csv) · [逐小时](hourly.csv) · [逐站峰值](peaks.csv)。图中 C、D 为按试用相对原场 RMSE 变化排序的两个端点。各曲线在相同小时上计算。

## 复现

沿用[原单小时研究](../../camx/restart_protocol.md)的工程 ROOT 和存档 PRIOR。将 PRIOR/review 中的 decision.json 和对应的五份 inst 文件原样复制到新目录 WORK/review。逐组运行，OUT 为尚未创建的目录。原始工程、求解器和运行档案只在本地保留。输入版本由脚本核对，原生程序的命令及本地相对路径见各组 run.json。

```text
python tools/downstream/camx_restart_native.py ROOT WORK original --extended
python tools/downstream/camx_restart_native.py ROOT WORK fixed --extended
python tools/downstream/camx_restart_native.py ROOT WORK full --extended
python tools/downstream/camx_restart_native.py ROOT WORK trial --extended
python tools/downstream/camx_window.py ROOT WORK PRIOR OUT
python tools/downstream/camx_window_plot.py OUT
```

只复核入库统计可运行 tests/test_camx_window.py。设置 CAMX_PUBLIC_DATA、CAMX_WINDOW_DATA、CAMX_RESTART_DATA 分别指向 ROOT、WORK、PRIOR 时，另逐个验证原生输出。

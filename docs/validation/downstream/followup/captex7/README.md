# CAPTEX 1 与 3　首日三维联算

**新增一场独立释放，第一场由 13 小时延至 24 小时。** 两场共 329 个完整观测窗，较上次增加 219 个。原复核方案在第 3 次释放的 RMSE 和 MAE 略降，第 1 次均略升。尚无跨事件稳定提升的证据。

| 释放与范围 | 受体数 | 完整窗口 | 网格 RMSE / MAE | 等权融合 RMSE / MAE | 冻结复核 RMSE / MAE |
|---|---:|---:|---:|---:|---:|
| [1，首日](release1/audit.json) | 63 | 182 | 7413.392 / 1168.859 | 6999.866 / 1187.307 | 7416.283 / 1169.194 |
| 其中 1，新增窗口 | 62 | 72 | 3314.746 / 653.197 | 3262.041 / 647.899 | 3315.305 / 653.295 |
| [3，首日](release3/audit.json) | 61 | 147 | 4229.824 / 1181.119 | 4163.051 / 1161.608 | 4226.482 / 1180.352 |

误差单位均为 pg/m³。按每个实际 3 或 6 小时窗口内的小时均值计分，保留实测零值。首日最长可计分至最后一个完整窗口，新增窗口为第一行的子集，不另计。两次释放可能共用受体，不能累加为独立站数。第 1 次实测非零的 38 窗中三组模型各命中 12 窗。第 3 次实测非零的 41 窗中，网格、等权、冻结复核分别命中 12、13、12 窗。绝大多数实测非零窗口仍未命中。

## 控制和核验

- [NOAA 报告表 1](https://www.ready.noaa.gov/documents/Tutorial/captex/arl-142.pdf)与[固定试验清单](../captex.csv)给出第 1 次释放于 1983-09-18 17 UTC 在 39.80°N、84.05°W 开始，208 kg。第 3 次于 1983-10-02 19 UTC 在 39.90°N、84.22°W 开始，201 kg。均在 3 小时内释放。保持[原网格和体积源参数](../captex6/README.md)，按投影移动源点。排放表每天重复，运行限制在首个 24 小时，避免第二次误排放。未覆盖非整点起报或其他源区。
- 两次均采用[第 1 次的分字段复核结论](../captex5/review.json)。比较位置始终是 FFO 站。基准组在 FFO 使用原 AWRF 参考格值，固定组在该点等权融合风矢量与气温，冻结复核组保留网格风，仅等权融合气温。其余站数据相同。未用第 3 次受体浓度拟合或选择气象策略。各组均使用其他地面站和探空，基准仅指指定点指定字段。
- 逐小时核对 [AWRF 四个地面字段及摘要](../captex_surface.csv)，按原投影旋转到地理东、北风。三组气象输入均来自 25 个连续时刻。按原规则，用相邻两时刻均值表示时段量。CALMET 从释放当天 05 UTC 开始，5 个地面站分别连续覆盖 37、39 个整点。3 个探空站各用 5 个 12 小时剖面，两场分别为 223 和 227 层。含事后探空，仅供回算。
- 第 3 次预热期间，FFO 站 10 至 14 UTC 的 GF1 为 10，表示部分遮蔽。仅在这 5 个时刻，借用同一整点 CVG 与 CMH 两站一致的实测云量。两者不一致时停止。按 [NOAA ISD 格式](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf)解释人工天气码 MW1 的 10 和 45 为轻雾、雾，检查相应记录无非零降水报告。未用能见度反推云量。所有组采用相同处理，仍有空间代表性误差。
- 同事件三组使用相同控制文件、受体、探空与地表。每组重新计算三维气象场，核验 CALPUFF 实际读取 CMET.DAT 并逐时输出 PMCH。保留 [CALMET 的 BIAS 调整和地表限制](../captex6/README.md)。原始受体文件来自 [NOAA DATEM](https://github.com/noaa-oar-arl/hysplit_gmm/tree/4af3981b9f910278817c25b7316f026d71a04d69/Data)。第一场已对照原 110 个窗口，三组的实测和模拟均值逐项一致。
- 两个事件均在新目录复跑。两次的 audit.json 分别逐字节一致，其中记录控制文件、输入、气象场和浓度输出的 SHA-256。逐窗数据见第 1 次的[网格](release1/grid/paired.csv)、[等权](release1/blend/paired.csv)、[冻结复核](release1/reviewed/paired.csv)，第 3 次的[网格](release3/grid/paired.csv)、[等权](release3/blend/paired.csv)、[冻结复核](release3/reviewed/paired.csv)。

## 复现

Windows 环境按[前置核查](../captex.md)准备 DATEM 的 headers、surface 和受体文件，按[上轮步骤](../captex6/README.md)准备 REF（官方程序和模板）与 CACHE（ISD、IGRA、WPS 归档）。指定尚未创建的 RUN 与 PROOF 子目录。

~~~text
python tools/downstream/captex7_native.py 1 REF DATEM CACHE RUN/one PROOF/one
python tools/downstream/captex7_native.py 3 REF DATEM CACHE RUN/three PROOF/three
python -m pytest -q tests/test_captex7_native.py tests/test_captex6_native.py tests/test_captex5_peaks.py
~~~

最后一条只核对存档，无需本机求解器。温度使用 K，站点文件按上轮方式还原 NONE 填充和 Windows 换行后核对输入摘要。

# SWAT+ 2020 年沉降追溯与空间汇总敏感性

**同源验证仍缺 2020 年沉降。** 新增的交叉核查覆盖原库 132 个工程，另做 10 次原生求解，检验用分区面积替代单点、改变干沉降物种范围会不会改变流量结论。后者只涉及一个已有站年，单列为回顾性诊断，不增加正式样本量。

## 比对另一个公开归档

Thanh-Nhan-Duc Tran 发布的 [SWATrust v9](https://doi.org/10.6084/m9.figshare.35018494.v9)（CC BY 4.0）有 2,121 个 HUC8 工程。核查 [v9 发布文件](archive_inputs.csv)与 [NAM 原工程](https://doi.org/10.5281/zenodo.12750127)，得到以下证据。

1. 先按发布方 SHA-256 核对目录和两份清单。对原有 132 个工程，只把沉降文件首行说明换成 v9 的 `atmo_cli`，保留换行符、年份、数值和尾部。对照 v9 的文件清单，[132 个摘要全部相同](manifest_check.csv)，有路由增补包也没有替换这些文件。未将其余流域视为已核验。
2. 单独取出 07140103 的归档，校验压缩包及内部文件摘要。[实际回读](archive.json)显示，模拟时段写的是 1997–2025 年，沉降仍从 1960 年开始，只有 60 年。20 个分区共 80 个表外尾值均重复上一值，不能作为 2020 年输入。
3. 另查 [NAM 流量](https://zenodo.org/records/10625810)、[保护措施](https://zenodo.org/records/22084580)、[土地覆盖](https://zenodo.org/records/23964198)和 [USGS 情景数据](https://doi.org/10.5066/P1OBBNGG)的公开说明和目录。未找到可核对的原工程 2020 年沉降表或同源生成脚本。按[冻结协议](../../swat/calendar/protocol.json)继续排除 2020 年同源下游验证。

## 同站逐项改变沉降输入

沿用[第四轮](../swat4/README.md)中上游降水实际发生变化的 07140103 流域、USGS 07016500 测站。该站按已观测到的输入变化选取，不能推至其他流域。降水策略用 2015 年训练，2016–2017 年开发，2018 年确认，将 2019 年冻结策略用于 2020 年。沿用同一个站点观测文件、同一河段、相同五组降水和原评分方法。只在派生副本追加 2020 年沉降，各方案与原试验逐文件比较，仅允许 `atmo.cli` 变化。

- **点取颗粒态**（point_particle）回读原五组，按代表点提取 2020 年颗粒铵与硝酸盐干沉降。
- **面均颗粒态**（area_particle）在 [USGS WBD](https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer/6) 的 20 个 HUC12 分区，逐层求交，按格元与分区重叠面积平均。各图层原点不完全相同，在 EPSG:5070 下分别计算权重。拒绝缺格、无效值与覆盖不全。
- **面均总量**（area_total）保持面均湿沉降不变，仅将干沉降改为还原氮与氧化氮总量，包含更广的化学形态。这是强制改变物种范围的敏感性试验，不能证明与原字段化学含义等价。

采用 [EPA TDep](https://gaftp.epa.gov/castnet/tdep/CURRENT_grids/) 的 Output_v2026.01。对照 [TDep 资料](https://gaftp.epa.gov/castnet/tdep/Total_Deposition_Documentation_current.pdf)与 [SWAT+ 输入定义](https://swat.tamu.edu/media/116078/inputs_swatplus.pdf#page=41)，年湿沉降量（kg N/ha）乘 10 除以年降水（cm）得到雨水浓度（mg N/L），面均方案先分别汇总质量与降水再相除。干沉降按 kg N/ha/年输入。详见[数据源与摘要](sources.csv)、[分区原值](zonal.csv)和[入模四字段](atmosphere.csv)。

| 沉降情景 | 交付方案日流量 RMSE | 交付减同情景单源 RMSE | 相对点取的日流量变化天数 | 日流量最大绝对变化 |
| --- | ---: | ---: | ---: | ---: |
| 点取颗粒态（原对照） | 36.127853 | −0.007323 | — | — |
| 面均颗粒态 | 36.127813 | −0.007376 | 134 / 366 | 0.014537 |
| 面均总量 | 36.127578 | −0.006891 | 269 / 366 | 0.053819 |

流量与误差单位均为 m³/s。逐日变化对照全年 366 个模拟日，误差对照同一批 354 个有效实测日。三种情景下 RMSE 从低到高均为固定各半、统一方案、复核前分组、最终交付、单源。交付方案的洪峰绝对误差在三种沉降输入之间未发生变化。该站的日流量对上述假设有响应，方案排序未变，不能据此用替代沉降补齐主试验。

[原生执行凭据](receipts.csv) · [逐方案指标](scores.csv) · [同方案跨情景比较](comparisons.csv)

## 复现

从仓库根目录运行，沿用第四轮依赖和求解器，另需 Shapely。ARCHIVE 为原始工程目录，PREVIOUS 是第四轮工作目录，含 `tdep`、`tdep-run`。WORK 和 OUT 使用新的工作目录和结果目录。按 archive_inputs.csv 将归档资料保存到 WORK，另从 [Figshare](https://api.figshare.com/v2/articles/35018494/versions/9) 保存 `swatrust.json`。区域 tar 仅取字节 390747136–392194211（含端点），按表中名称保存。按 sources.csv 将 WBD 与 nred_dw、noxi_dw 两张压缩网格放到 WORK，余下五张沿用 PREVIOUS/tdep。数据源可能滚动更新，摘要不符时停止。

```text
python tools/downstream/swat6_catalog.py ARCHIVE WORK --out OUT
python tools/downstream/swat6_area.py ARCHIVE PREVIOUS WORK
python tools/downstream/swat6_report.py PREVIOUS WORK --out OUT
python -m pytest -q tests/test_swat6.py tests/test_swat5.py tests/test_swat_round4.py tests/test_swat_calendar.py tests/test_swat_forcing_coverage.py
```

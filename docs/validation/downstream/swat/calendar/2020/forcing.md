# 2020 年输入核查

**原始 132 个流域中，0 个工程声明的年度大气沉降覆盖 2020 年。** 保留[降水验证](summary.json)，不统计该年原生流量，也不以无变化代替缺测。详见[逐工程核查表](forcing_coverage.csv)。

## 最后一列能否使用

[NAM 上密西西比河流域公开工程](https://doi.org/10.5281/zenodo.12750127)的 [Zenodo 最新版本接口](https://zenodo.org/api/records/12750127/versions/latest)本轮仍返回记录 12750127。发布包 `NAM_UMRB_SWAT+.7z` 为 5,748,310,558 字节，发布方标注 MD5 为 `2aee3bfd7d8abb45175bbcf24a9a3a4b`。核查使用已归档的项目 ZIP。对入组 30 项另与旧测站绑定中的 SHA-256 比对。发布方元数据只用于识别版本，未另行下载整个 7z。

- 132 个 `atmo.cli` 文件的时间描述均为 `yr 0 1960 60`。按[文件定义](https://swatplus.gitbook.io/io-docs/introduction-1/climate/atmo.cli)和 [SWAT+ 61.0 的读取逻辑](https://github.com/swat-model/swatplus/blob/61.0/src/cli_read_atmodep.f90#L36-L50)，起始年为 1960，60 是年份数量。第 60 个有效年为 2019。
- 共 5,779 个站点，各含铵、硝酸盐的湿沉降和干沉降四行。每行都有第 61 个数值，23,116 个附加值全部与第 60 个数值相等。[同版年度数组分配及读取](https://github.com/swat-model/swatplus/blob/61.0/src/cli_read_atmodep.f90#L106-L119)只读取声明的 60 项。[年末逻辑](https://github.com/swat-model/swatplus/blob/61.0/src/cli_atmodep_time_control.f90#L22-L27)递增索引，截尾语句是注释。没有来源证明附加值是 2020 年独立生成的输入，未扩大表头或重复 2019 年。
- 30 个入组工程中，1,161 份逐日降水、1,161 份逐日温度和 1,161 份年度点源输入覆盖 2017–2020 年。逐日记录检查了闰日、顺序与有效数值。年度点源按自身表头和显式年份核对。其余 102 个工程仅核查沉降和站名绑定，空栏表示未检查。文件时间完整性并不能证明其科学来源。
- [NADP 湿沉降格网](https://nadp.slh.wisc.edu/maps-data/ntn-gradient-maps/)与 [TDep](https://nadp.slh.wisc.edu/committees/tdep/)有相关数据。现未找到可验证为同一 NAM 处理流程的逐 HUC12 四项延长文件。没有沿用其他来源、插补、改站或重新聚合来补齐。

## 复验与后续接入

在仓库根目录，`ARCHIVE` 指向保留 `basins/`、`usgs/` 的原工程目录，`OUT` 为本轮独立目录。先把上述最新版本接口的响应保存为 `OUT/zenodo-latest.json`。

```text
python tools/downstream/swat_forcing_coverage.py ARCHIVE OUT/zenodo-latest.json OUT/coverage.csv
python tools/downstream/swat_forcing_coverage.py ARCHIVE OUT/zenodo-latest.json OUT/coverage.csv --extension HUC8 SUCCESSOR/atmo.cli TRUSTED_SHA256
```

第二条只在获得可追溯扩展文件及独立校验值后使用。它检查文件摘要、站名及顺序、物种、时间跨度、全部历史数值，并阻止整份文件将 2019 年照抄到 2020 年。通过只说明结构相符，不证明来源一致。若发布记录更新，核查停止，需先复核新版本和原工程的关系。另需验证源单位、年尺度、空间处理与工程版本，保留新输入的摘要并单独登记验证方案。原[实验约定](../protocol.json)禁止用当前工程报告 2020 年下游流量。

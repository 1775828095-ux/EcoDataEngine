# W23 起报海温离线回算

本节使用[原生基线](native.md)同一次的 REAL 输出，检验平台工程回写能否进入求解器。所有路径均保留原始参数、边界、原始地表温度 `TSK` 和其他输入。站点观测只进入 +3 h 评价。只有一次起报，不能代表独立天气过程上的收益。

## 平台入口和时间限制

调用 [prepare_uploads](../../../../src/ecodata/algorithms/automatic_preparation.py)，仅在本机处理 `namelist.input`、`wrfinput_d01`、`wrfbdy_d01` 和指定的 OISST。禁用线上调用。两次完整处理产生的[汇总记录](writeback.json)散列一致。

| NOAA OISST v2.1 | 原始 UTC 覆盖 | 平台决定 | 实际写入 |
|---|---|---|---:|
| [前日](https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/202303/oisst-avhrr-v02r01.20230330.nc) | 3 月 30 日 00:00:00 至 23:59:59 | `ENGINEERING_BOUND` / `NO_VALID_OVERLAP` | 0 |
| [同日](https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/202303/oisst-avhrr-v02r01.20230331.nc) | 3 月 31 日 00:00:00 至 23:59:59 | `PROJECT_UPDATED` / `PROCESSED` | 2,186 |

- 起报为 3 月 31 日 00 UTC。前日资料在起报前一秒截止，平台没有生成候选工程。原始 GFS 仍可用，没有发生平台方案回退，不能追加一份与原始基线重复的成绩。同日分析覆盖了未来时段，只允许回顾性初始化，不能用来计算业务预报改进。
- [原生输入适配器](../../../../src/ecodata/models/wrf_meteorology.py)对有限有效海温进行空间采样，在非陆地、无冰、非湖泊位置替换原始 `SST`。平台两次均标记 `accuracy_gain=NOT_EVALUATED`。工程更新包读取后与 `product_0.nc` 逐格一致。2,248 个无冰海格中 2,186 个实际改变，保留 62 个海格、3 个湖泊格和 1,349 个陆地格。最大改动 7.03595 K。
- 在同一改动范围，以 [blend_fields](../../../../src/ecodata/algorithms/spatial_fusion_task.py) 固定各半权重得到第二套输入，最大改动 3.51797 K。两套输入都逐变量核查，除 `SST` 外其他变量值和属性不变。全程没有搜索、调参或依据站点结果更换权重。
- 另将真实资料传给[通用双网格协议](../../../../src/ecodata/evaluation/fusion_protocol.py)的 `fixed_recipe_cohort`。两天均缺少经复核的原始格均值语义，无法形成对照。WRF 曲线网格起报为 00 UTC，OISST 日场坐标为 12 UTC，精确时间坐标交集均为空。未改写时间或增添未经核实的空间语义。本次没有可用的预先批准的融合产品。

## 首次求解的物理响应

原始参数为 `sst_update=0`、`sst_skin=0`。两套变体都正常求解，详见[求解和逐格核对](retrospective.json)与[配对指标](retro_metrics.csv)。两次回读的 SST 与各自输入在全部 2,186 个改动格点上完全一致。起报及 +3 h 的全域 `TSK`、`T2`、`U10`、`V10` 却与原始 GFS 逐格相等。按通过码分组，三路的 6 站气温 RMSE 同为 2.37356 °C、风速 RMSE 同为 1.58120 m/s。另一个 4 站组也没有差异。全部保留零响应结果。

检查 [WRF 4.3.3 地表驱动](https://github.com/wrf-model/WRF/blob/v4.3.3/phys/module_surface_driver.F#L1577-L1740)发现，原始配置没有启用随时间变化的海温或皮温计算。两个分支的作用见 [WRF 参数说明](https://www2.mmm.ucar.edu/wrf/users/wrf_users_guide/build/html/namelist_variables.html)。只看输出海温，无法证明近地层气象场响应了该改动。

另见[两种物理配置的诊断](physics.md)。重新生成辅助输入流后，近地层气象场对海温出现响应。该处理在原始平台工程外进行。

## 复现

先按[基线命令](native.md)得到 `work` 下的运行文件。设置 `repo` 为仓库根目录、`weather` 为 2023 年站点文件所在目录、`retro` 为全新绝对路径。使用安装项目环境依赖的 Python。通过[取数脚本](../../../../tools/downstream/wrf_oisst.py)校验海温文件的日期、覆盖范围、单位和网格形状。

```sh
export PYTHONPATH="$repo/src:$repo/integrations/existing_air"
export ECODATA_DS_MAX_CALLS=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export EDE_WRF_DAY=20230331
previous=20230330
python "$repo/tools/downstream/wrf_oisst.py" "$weather" "$work"
python "$repo/tools/downstream/wrf_retro.py" prepare "$work" \
    "$weather/oisst-avhrr-v02r01.$previous.nc" "$work/oisst-avhrr-v02r01.$EDE_WRF_DAY.nc" "$retro"
cp "$work"/*.TBL "$work"/RRTM* "$work"/CAMtr* "$work"/ETAMP* "$retro/"
(cd "$retro" && sh "$repo/tools/downstream/wrf_retro.sh")
python "$repo/tools/downstream/wrf_retro.py" score "$work" "$retro" "$retro" "$weather" "$retro/metrics"
```

[两次求解命令](../../../../tools/downstream/wrf_retro.sh)调用相同的 `wrf.exe`。[准备与计分脚本](../../../../tools/downstream/wrf_retro.py)分别核对工程文件、求解成功标志、初始和结束时刻的海温、掩膜、站点时次和格点。起报和边界来自原始 REAL，两个变体没有重复运行 WPS 或 REAL。严格要求三份独立 met_em 海温输入的[跨阶段核对](readback.md)仍缺所需文件。

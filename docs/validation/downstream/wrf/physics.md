# W23 海温物理响应诊断

在[原始工程替换](retrospective.md)的两套变体均无近地层响应后，另立两组诊断。每组使用同一套物理参数作三路比较。变动开关本身就可能改变控制场，严禁跨组比较误差选型。所有结果只解释开发样例，不增加新过程，也不能用于实时预报收益判断。

![W23 三组实际起报海温差值相同。原始配置无气温响应，单独开启皮温或辅助更新后出现海上气温响应](feedback.svg)

左图为起报海温差值，右三图为 +3 h 时刻的 2 米气温差值，均以工程替换值减本组单源值。黑线为模型陆海分界。右三图使用相同的温差色标，原始配置图中全域为零。

## 皮温分支

`sst_update=0`、`sst_skin=1`。从[原始单源路径](native.md)取 WPS 文件与三个上游程序的运行记录。除海表皮温开关外不修改任何参数，重新运行 REAL 和 WRF。[控制核验](skin_settings.json)显示原始 WPS 文件及日志逐字节一致，REAL 初始和边界文件的各个变量值也均相同。仅开启皮温计算，+3 小时单源近地层气温已与原始配置相差最多 0.50836 K。

用这套参数重新提交工程，前日资料仍未通过，两个变体的初始文件及[平台回执汇总](writeback.json)散列与原配置相同。[逐格核验](skin.json)和[分组误差](skin_metrics.csv)显示，海温在海上全部 2,186 个改动格点保留到 +3 小时。相对本组单源，工程替换的气温误差略增，风速误差略降。

| 同组输入 | +3 h 气温场变化格数 | 全域气温最大绝对差 | 6 站气温 RMSE | 6 站风速 RMSE |
|---|---:|---:|---:|---:|
| 单源 | 0 | 0 K | 2.35562 °C | 1.58511 m/s |
| 固定各半 | 3,507 | 0.67844 K | 2.36179 °C | 1.57829 m/s |
| 平台工程替换 | 3,521 | 1.23291 K | 2.35938 °C | 1.57674 m/s |

## 随时间更新分支

`sst_update=1`、`sst_skin=0`。使用 [WRF 参数文档](https://www2.mmm.ucar.edu/wrf/users/wrf_users_guide/build/html/namelist_variables.html)要求的第四辅助输入流，间隔 180 分钟，结束时刻为 +3 小时。在两个实际 metgrid 输出的副本上添加 `SST` 和 `FLAG_SST=1`。海温以 `SKINTEMP` 为底，只有原先 2,186 个共同支持格点使用各自的起报海温。每路这部分数值在 00、03 UTC 保持一致，用于检验同一初始差异能否经 REAL 和第四辅助输入流进入预报。保留原始文件和所有其他驱动变量。三路分别重跑 REAL 与 WRF。

该诊断由本地脚本在 metgrid 之后写入海温，不能据此证明 GFS 含有独立海温、WPS 自动处理了候选资料或平台直接交付了这些工程。原有正式审计要求前日 OISST 和事先复核的产品，其条件仍不具备。

[逐阶段核验](update.json)显示 REAL 与 WRF 三路均成功。边界文件的所有变量值一致。辅助流 `wrflowinp_d01` 只有海温发生变化，两个时刻在共同支持上的海温与各自输入完全一致。REAL 联动更新了 `SST`、`TSK`、`TMN`、`TSLB`，这四项是初始化产生的变化。起报和 +3 h 输出保留了全部 2,186 个海温差异，差异范围外未出现额外的海温改动。

| 同组输入 | +3 h 气温场变化格数 | 全域气温最大绝对差 | 6 站气温 RMSE | 6 站风速 RMSE |
|---|---:|---:|---:|---:|
| 单源 | 0 | 0 K | 2.37356 °C | 1.58120 m/s |
| 固定各半 | 3,507 | 0.68213 K | 2.37393 °C | 1.57822 m/s |
| 工程替换数值 | 3,530 | 1.27338 K | 2.37212 °C | 1.57409 m/s |

表中气温场变化量均对本组单源计算，6 站仅用旧来源完整通过码。各质量组和空组见[配对明细统计](update_metrics.csv)。天气过程只有一个，只有 +3 h 一个时刻，气温误差既有增大也有减小。这些数值仅说明当前配置下存在物理响应。

## 复现

沿用[原始配置](native.md)的 `work`、[离线回算](retrospective.md)的 `retro`、站点目录 `weather`、Python 环境变量及同日资料。指定新目录 `diag`。以下命令共享已完成 WPS 的文件、运行日志和真实前三项退出码，之后的 REAL 和 WRF 使用各自的新退出码。运行目录必须相互独立。

```sh
export EDE_WRF_DAY=20230331
mkdir -p "$diag/skin"
python "$repo/tools/downstream/wrf_skin.py" seed "$work" "$diag/skin.tar"
tar -xf "$diag/skin.tar" -C "$diag/skin"
cp "$work"/*.TBL "$work"/RRTM* "$work"/CAMtr* "$work"/ETAMP* "$diag/skin/"
(cd "$diag/skin" && sh "$repo/tools/downstream/wrf_skin.sh")
python "$repo/tools/downstream/wrf_skin.py" verify "$work" "$diag/skin" "$diag/skin_settings.json"
python "$repo/tools/downstream/wrf_retro.py" prepare "$diag/skin" \
    "$weather/oisst-avhrr-v02r01.20230330.nc" "$work/oisst-avhrr-v02r01.20230331.nc" "$diag/skin_arms"
cp "$work"/*.TBL "$work"/RRTM* "$work"/CAMtr* "$work"/ETAMP* "$diag/skin_arms/"
(cd "$diag/skin_arms" && sh "$repo/tools/downstream/wrf_retro.sh")
python "$repo/tools/downstream/wrf_retro.py" score "$diag/skin" "$diag/skin_arms" \
    "$diag/skin_arms" "$weather" "$diag/skin_results"

python "$repo/tools/downstream/wrf_update.py" seed "$work" "$retro" "$diag/updated"
mkdir "$diag/run"
tar -xf "$diag/updated/seed.tar" -C "$diag/run"
for arm in single fixed replacement; do
    cp "$work"/*.TBL "$work"/RRTM* "$work"/CAMtr* "$work"/ETAMP* "$diag/run/$arm/"
    (cd "$diag/run/$arm" && sh "$repo/tools/downstream/wrf_skin.sh") || exit 1
done
python "$repo/tools/downstream/wrf_update.py" verify "$work" "$retro" "$diag/run" "$weather" "$diag/update_results"
python "$repo/tools/downstream/wrf_feedback.py" "$work" "$retro" "$diag/skin" "$diag/skin_arms" \
    "$diag/run" "$diag/feedback.svg"
```

[皮温输入和核对](../../../../tools/downstream/wrf_skin.py) · [更新输入和核对](../../../../tools/downstream/wrf_update.py) · [执行 REAL 与 WRF](../../../../tools/downstream/wrf_skin.sh) · [物理响应绘图](../../../../tools/downstream/wrf_feedback.py)

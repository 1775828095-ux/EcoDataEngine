# 得州地表臭氧的跨站对照

[试验约定](plan.md)在读出本轮结果前固定。CMAQ 两个年份的 RMSE 和 MAE 均下降。CAMx 的 RMSE 降低，MAE 却略升。这里检验的是首小时站点误差能否用于后续小时的估计，不能据此推断更换模式初始场的效果。

## 结果

单位为 ppb。每行用相同站点、相同小时，按原始值与订正值的顺序列出。覆盖不足的窗口保留原值并计入总分。

| 官方档案 | 可订正 / 全部站日 | 评分站时 | RMSE | MAE |
|---|---:|---:|---:|---:|
| CMAQ 5.3.2，2018 | 12 / 16 | 368 | 9.6180 → 9.1838 | 8.3811 → 7.2863 |
| CMAQ 5.3.2，2019 | 11 / 13 | 299 | 10.3640 → 8.9705 | 8.2576 → 6.9983 |
| CAMx 7.20，2019 | 10 / 12 | 276 | 12.9525 → 12.2840 | 9.3862 → 9.5178 |

[汇总](summary.csv)的 supported 是 full 的子集。943 条[逐时记录](evaluation.csv)按模式分别计数，2019 年部分观测同时用于两个模式，不能当作互相独立的重复观测。模式覆盖的站日不同，勿跨行排名。

## 怎样隔离实测和核对时刻

1. 沿用[上一轮的完整日](../air5/coverage.csv)和 7 个起始时刻。预留 [9 个目标站](targets.csv)，其中 TX-479-0016 因站位与网格不符或缺测未进入评分，实际有 8 站。全部 9 站都不得提供订正值。
2. 从 [EPA AirData](https://aqs.epa.gov/aqsweb/airdata/download_files.html) 提取其余站的首小时观测，匹配 [EPA EQUATES](https://cmas-equates.s3.amazonaws.com/equates-site-compare/readme.html) 和 [得州 TCEQ](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/ts) 的地表模拟。逐项核验时刻、位置、网格和观测值。沿用[原时间及数值口径](../air5/README.md)。[333 条输入核对记录](donors.csv)中接受 296 条，20 条观测不吻合，14 条站码无法唯一对应，3 条空间位置不合。
3. 仅取目标站 150 km 内距离最近的 3 个合格站，按距离平方倒数加权计算“观测减模拟”。不足 3 个时保留原值。首小时结束后才使用残差，第 2 至 24 小时均加同一残差，最低为零。目标站的观测只用于事后计分。

## 重算与限制

先按[上轮步骤](../air5/README.md)准备 CACHE，新增文件写到独立目录 EXTRA。仅重算评分可直接运行最后一条，使用已入库的开发站记录及目标站位置。

~~~text
python tools/downstream/air6_download.py CACHE EXTRA
python tools/downstream/air6_replay.py CACHE EXTRA OUT
python -m pytest tests/test_air6_transfer.py -q
~~~

[得州 2019 工程](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/tx2019)尚未取得完整输入。CMAQ 仍缺[四个窗口](../cmaq4/inventory.md)的匹配起报场和求解环境。[公开测试算例](https://www.epa.gov/cmaq/test-cases)的时间与网格不能直接替代。这里没有改写三维浓度场，也没有新增跨季节原生求解。未将站点订正设为默认算法。

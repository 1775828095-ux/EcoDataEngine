# CAMx 2019 起点前的臭氧资料与跨季节回算

**已有站点档案能补充历史偏差资料。** 在相同的 12 个完整站日上，总体 RMSE 下降，9 月仅有的一个站日退化。实验保留为地表站点对照，未更改交付规则或新增原生求解。

## 取得了什么

在 [TCEQ 2019 平台](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/tx2019)的[逐时档案](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/ts)中读取 2019 年 4 至 9 月 CAMx 7.20、CB6R5、Release 3 的 4 km 双线性结果。验证了[242 个文件](sources.csv)，其中 91 个来自此前缓存，本轮补取 151 个。包括 234 个模拟站月、6 个月的观测对照和两份站名及运行目录。

按[预先记录的对照方法](plan.md)，采用 UTC−6 固定标准时。只用各窗口起点前 30 天、与 [EPA 既定时段](../tx19/manifest.json)一致的记录。站码不唯一、观测位置对应的四个邻格改变、缺值、负值及观测不一致的记录均不进入配对。开发站换算后的实测值以原 EPA 数据为准。

| 起点（UTC） | 开发配对站时 | 复核配对站时 | 评价站日 | 订正小时 / 全部 | 原 RMSE | 订正 RMSE |
|---|---:|---:|---:|---:|---:|---:|
| 05-15 06 时 | 19,075 | 6,710 | 5 | 96 / 120 | 15.504 | 14.400 |
| 07-12 06 时 | 19,598 | 6,338 | 6 | 120 / 144 | 11.830 | 9.256 |
| 09-07 06 时 | 19,650 | 6,923 | 1 | 24 / 24 | 7.119 | 9.592 |
| 合计 | 58,323 | 19,971 | 12 | 240 / 288 | 13.204 | 11.700 |

## 怎样复查

从 34 个开发站中按时刻计算历史偏差中位数。站点有至少 15 个合格日才使用。按 150 km 内最近三个有效站的距离平方倒数加权。14 个复核站只统计覆盖，9 个预留站不参与订正。沿用[原 7 个合格评价站](../air5/README.md)，不追加样本或更改窗口。48 个小时缺少足够邻站，保留原值并照常计分。

总体 MAE 由 9.586 降至 8.179 ppb，绝对峰值误差由 7.629 降至 6.541 ppb，峰时误差由 2.833 降至 2.500 小时。9 月站日偏差从 +2.600 变成 −7.680 ppb，偏差修正过大。5 月峰值误差也由 2.754 增至 2.878 ppb。只有一个 9 月站日，不能推断整个秋季的稳定性。此批评价站日已用于前轮研究，结果属于回顾性复查。

[配对覆盖](coverage.csv) · [开发站按 UTC 钟点冻结的偏差](frozen.csv) · [各站逐时订正及来源](applied.csv) · [各月评分](scores.csv)

## 原生工程限制

[TCEQ 发布说明](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/tx2019)列出申请账号的 SFTP 入口。本次[公开 HTTPS 访问](access.json)中，项目说明页可读，工程目录的请求均在 TLS 阶段中断。未获得同期初始化或重启、气象、排放、边界与控制文件。站点地表结果不能补成三维原生输入。未执行 2019 年原生模式积分，未将此结果计为跨季节原生验证。

## 复现

按 [TX19 步骤](../tx19/README.md)准备含 development 和 review 的目录 SOURCE。CACHE 为下载工作目录，RESULT 和 PROBE 为新目录。可在 `--fetch` 后加 `--reuse PRIOR5/tx PRIOR6/tx`，复用相同名称的数据文件。历史档案若有更新，校验将停止。最后一项测试只读仓库里的存档。

~~~powershell
$env:PYTHONPATH='src;.;tools;tools/downstream'
python tools/downstream/tx19_access.py PROBE access.json
python tools/downstream/camx8_history.py SOURCE CACHE --fetch --report RESULT
python -m pytest -q tests/test_camx8_history.py
~~~

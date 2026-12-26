# 同期方向核验及时间迁移

[年中窗口](midyear/README.md)显示，历史偏差方向与近期观测的关系会改变。新增的试验选项要求有已核验的同期供体，而且估计值相对主源的修正方向须与历史比例订正一致；否则该记录保留背景。日期、角色、图签名及重放检查都沿用本轮实现。**这项试验没有替换现有桌面默认策略。**

## 1　新站是否能独立检验

[试验约定](confirm_plan.md)和[筛选清单](fresh/README.md)分开记录。从 EPA 2000–2025 年 26 个日值档构造 25 个完整年中窗。排除既有 570 个站号与坐标后，1,430 个站年满足自身质量要求。1,074 个找不到同州和规定距离内的合格供体，356 个只有一个。没有可供评分的新三元组，不能把零样本解释为算法未通过。历史档中的另一种采样口径未混用。

## 2　同一批站换成更早年份

独立新站不足，另按[时间迁移约定](earlier_plan.md)复查。126 个既有目标及其供体都向前移两年，39 组有完整资料，87 组未进入评分。[逐组去向](earlier/coverage.csv)保留分组、原年、评价年和原因。各组用上年 7 月至当年 6 月资料，前 60 个配对日用于拟合，倒数 120 至 61 个配对日用于独立确认，最后 60 个配对日仅作外推计分。相同站位的日期与前一次年中窗口互不交叠。**不增加独立站数。**

| 方案 | 候选 RMSE | 候选严重退化，高值 / 其他 | 通过的站点 | 其中动态 | 交付 RMSE | 交付严重退化 |
|---|---:|---:|---:|---:|---:|---:|
| [原版 2227776](earlier/prior/sites.csv) | 2.41881 | 1 / 67 | 3 | 0 | 2.44924 | 0 |
| [分时段保护与可重复分组](earlier/current/sites.csv) | 2.39916 | 0 / 45 | 3 | 0 | 2.45998 | 0 |
| [再要求同期同向](earlier/agreement/sites.csv) | 2.42261 | 0 / 48 | 4 | 0 | 2.45830 | 0 |

[逐项统计](earlier/scores.csv)采用同一批 2,340 个站日，RMSE 单位为 µg/m³，原背景为 2.46751。交付 RMSE 都低于原背景，原版在这批记录上最低。要求同向后，多交付一个站，同期候选的非高值严重退化却增加三天。结果既不能证明该选项普遍有益，也不能证明分组能稳定改善交付。

## 3　复现

应用端的站点配对任务默认沿用 `stable`。开发者可在任务请求中显式传入 `pm25_local_policy` 为 `repeatable` 或 `agreement`。策略在拟合前选定，冻结后按该版本复算。研究脚本 `check_air_holdout.py` 默认显式使用 `repeatable`，可在对照复算时仅给该研究进程设置 `ECODATA_PM25_STUDY_POLICY=stable`，此时不传策略字段。研究脚本的环境变量不改变平台的正常启动配置。

参考[主实验的运行环境](README.md)和[归档目录](fresh/README.md)。从当前仓库执行以下命令。先使用原版的 src 和 tools 重放 prior，再将模块路径切回本轮代码。保持默认研究设置，无需密钥。所有输入均使用校验过的本地归档。

~~~powershell
$env:PYTHONPATH='../prev8/src;../prev8/tools;.;tools;tools/downstream'
python tools/downstream/pm25_agreement8.py WORK --source ROOT --arm prior --shifted
$env:PYTHONPATH='src;.;tools;tools/downstream'
python tools/downstream/pm25_agreement8.py WORK --source ROOT --arm current --shifted
python tools/downstream/pm25_agreement8.py WORK --source ROOT --arm agreement --shifted
python tools/downstream/pm25_agreement8.py WORK
~~~

[驱动](../../../../../tools/downstream/pm25_agreement8.py)会比较各站的独立确认标识、原始对照、日期和评分阈值。[构造脚本](../../../../../tools/downstream/pm25_earlier8.py)在各输出目录保存相同的 coverage.csv，仓库仅保留一份。三份 daily.csv 记录全部外推结果。

# 新增样本与原生模型复核

沿用[协作需求](../../../../协作需求.md)中的评分与留出规则。原始下载、可执行程序与完整日志只保存在本地的 collab-followup/round17。未修改论文，批量核验未向 DeepSeek 发起聊天请求。

|问题|本轮证据|可支持的结论|
|---|---|---|
|分组能否跨站稳定改善|[62 个新目标站](pm17/README.md)，两版各七组对照|新版默认交付 7 个统一增强、0 个动态分组。高值退化从 2 降至 1 个站日。固定 IDW 整体误差较低，却有 499 个严重退化站日。不能推断分组更准|
|改善降水是否改善流量|[SWAT+ 50 个流域](swat17/summary.csv)，2019 年 15,537 个流域日|默认交付相对单源 16 改善、28 持平、6 退化。相对固定方法 25 改善、3 持平、22 退化|
|海温是否传递至模拟结果|[WRF 38 次起报](wrf17/combined.csv)，含[新增 8 次](wrf17/comparisons.csv)|试用可改变模式输入和输出。默认保留 GFS，不能记为融合带来的精度提高|
|污染场订正能否跨日期迁移|[CAMx 58 日地表对照](air17/README.md)及[CMAQ 起报检查](air17/cmaq.md)|原始站点结果可核对。仍缺匹配的三维起报或工程，未新增跨季节原生求解|
|输入定义能否改变扩散结果|[CALPUFF 六次释放](captex17/README.md)，1,997 个实测窗口|修正 ICC 并复核重启。48 小时复核方案相对原网格 5 次改善，相对固定等权 2 次改善，峰时相对原网格均持平|

## SWAT+ 的五组对照

[入选名单](swat17/enrollment.csv)中的 15 个新增流域共 4,904 个有效日。逐流域固定原有单源、固定、统一、分组复核前及最终交付对照，查看[75 次原生求解回执](swat17/receipts.csv)、[降水输入与复核](swat17/weather_review.csv)、[新增逐日流量](swat17/daily.csv)与[模拟指标](swat17/scores.csv)。相对单源的流量 RMSE 有 4 个改善、8 个持平、3 个退化。

[全部流域的五组指标](swat17/arms.csv)显示实际交付在 22 个流域改变了评价期流量。与单源相比，按流域等权的 RMSE 平均差为 −0.00732 m³/s，中位差为 0。和分组候选相比，最终交付 15 改善、4 持平、31 退化。候选和默认交付需要分别报告，不能事后选用结果更好的对照。未用异源沉降数据代替 2020 年项目资料。

![流量变化与代表流域](swat17/flow.png)

[河道核查](swat17/routing.csv)比对 54,132 条记录，11 条存在边界冲突。选出 4 个流域的 7 条连接，在工程副本上做[单列的敏感性检查](swat17/diagnostic_scores.csv)。这 4 个流域中，默认交付相对各自单源的 RMSE 差均仍为零。未覆盖其余冲突，未更改原工程或替换正式对照。

## WRF 的实测检验

按[预先登记的起报日期](wrf17/protocol.md)对照单源、固定等权、实际交付、试用四路。新增八次均有[输入与运行回读](wrf17/native.csv)，附[浮标核验](wrf17/buoy_coverage.csv)、[温度风速配对](wrf17/verified.csv)与[站点响应](wrf17/response.csv)。修复了历史海温核验中时刻精度和站点名单的检查，补查产品可用时间。保留无响应站。

在主站组 +3 小时，38 次起报共 228 对观测。按起报等权，实际交付的气温 RMSE 为 2.1071 °C，风速 RMSE 为 1.4836 m/s。与固定等权相比，气温 26 改善、12 退化，风速 20 改善、18 退化。与单源均持平。天气过程、观测站及小时互有相关性，不将站时数作为独立事件数。

![WRF 实测与模拟对照](wrf17/examples.png)

## 复核入口

- 在仓库根目录设置环境变量 `PYTHONPATH=src;.;tools;tools/downstream`，用 `python tools/downstream/swat17_summary.py OUTPUT` 在 swat17 证据目录的副本中重算流量比较与图。原工程筛选、河道检查、输入回读和派生实验见 [swat17_extend](../../../../tools/downstream/swat17_extend.py)、[swat17_routing](../../../../tools/downstream/swat17_routing.py)、[swat17_evidence](../../../../tools/downstream/swat17_evidence.py)、[swat17_diagnostic](../../../../tools/downstream/swat17_diagnostic.py)。
- [WRF 批次驱动](../../../../tools/downstream/wrf17_run.py)用原始归档和固定模板运行。已有原生结果时，先用报告模式生成清单，再用 `python tools/downstream/wrf17_audit.py ROOT ARCHIVE TEMP REPORT` 核验。ROOT 为本轮原生输出，ARCHIVE 含 round3-wrf 和 round4-wrf，TEMP 为新的临时目录，REPORT 为本轮报告目录。
- 提交前的 122 项定向测试通过，包含 CAPTEX、SWAT+、WRF 和 PM₂.₅。另有 11 项历史 WASP 读取测试因仓库缺少原始资料未能完成，未计入通过数。
- MODFLOW 6 仍缺同层辅助参数与独立井的完整匹配。新墨西哥州的长序列井和原校准点同格，不能列作独立确认。大数据路径本轮未增加新的独立对照。

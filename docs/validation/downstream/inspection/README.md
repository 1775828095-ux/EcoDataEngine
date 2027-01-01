# 三个模型的代表性运行证据

| 案例 | 桌面端重新登记的真实文件 | 原生程序结束记录 | 对应的数值结果 |
|---|---|---|---|
| SWAT+ 07020010，2019 年 | [070200100606.pcp](swat_plus-07020010-2019-index.png) | [交付组日志](swat_plus-07020010-2019-log.png) | [出口流量及两端案例图](../swat/calendar/2019/flow.png) · [逐流域对照](../swat/calendar/2019/comparisons.csv) |
| WRF，2023-05-17 00 UTC | [reviewed_sst.nc](wrf-20230517-index.png) | [REAL 和 WRF 结束记录](wrf-20230517-log.png) | [近地层响应图](../wrf/trial_fields.svg) · [逐站配对](../wrf/trial_pairs.csv) |
| CAMx，2016-06-10 01–02 UTC | [小时平均浓度场](camx-20160610-02-index.png) | [原样重启日志](camx-20160610-02-log.png) | [站点误差](../camx/restart_errors.png) · [响应图](../camx/restart_response.png) |

**图像的证据范围。** 桌面图来自当前工作树的 PySide 界面，重新扫描 SWAT+、WRF 已写出的输入及 CAMx 求解后的输出。每个案例均只登记一个文件，界面仅显示文件名。没有连接在线服务。日志图由只读查看器截取本地原生日志中的结束行。[文件和日志摘要](inspections.json)可核对案例、名称、内容散列和原文。模型实际求解由各实验的命令行执行，界面图只证明桌面登记。结果图由各实验数值绘制，原始求解过程中未录制屏幕。

在装有平台依赖和中文字体的环境中运行[采集脚本](../../../../tools/downstream/inspect_evidence.py)。传入 SWAT+ 的流域归档、WRF 和 CAMx 共同的本轮工作目录及未使用的输出目录。

```powershell
$env:PYTHONPATH = "src"
python -B tools/downstream/inspect_evidence.py --swat "$Root/outputs/Bilingual/swat-next/replay/swat/07020010" --followup "$Root/outputs/collab-followup" --output "$NewFolder"
```

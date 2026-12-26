# 桌面输入核对与原生结束日志

下列图片分开记录平台能登记的文件和外部原生程序实际跑到的阶段。桌面图由平台在离线环境打开各自的单个输入后截取。日志图按原日志末段排版，[原文和文件校验值](inspections.json)可用于比对。桌面登记不代表整套工程通过检查，也不能作为模拟精度的证明。

| 案例 | 平台输入 | 原生运行 | 结果核对 |
|---|---|---|---|
| MODFLOW 6 · HUC06 | [模拟入口](modflow6-HUC06-index.png) | [稳态求解结束](modflow6-HUC06-log.png) | [复跑校验](../mf68/README.md) · [NC-144 水头](../mf64/nc144.png) |
| CAPTEX 2 · CALMET | [地面资料](calpuff-CAPTEX2-CALMET-index.png) | [气象场完成](calpuff-CAPTEX2-CALMET-log.png) | [输入与输出记录](../captex8/release2/audit.json) |
| CAPTEX 2 · CALPUFF | [控制文件](calpuff-CAPTEX2-CALPUFF-index.png) | [扩散求解结束](calpuff-CAPTEX2-CALPUFF-log.png) | [逐场对照](../captex8expand/six/events.csv) · [浓度过程](../captex8expand/six/paired.png) |

[SWAT+、WRF 和 CAMx 代表案例](../../inspection/README.md)另附。CMAQ 尚未完成所选 2018 年过程的原生求解，仅提供[输入核对](../cmaq8/README.md)。

## 复现

在可运行 Qt 的平台环境中，将 `PYTHONPATH` 指向 `src`、仓库根目录、`tools` 和 `tools/downstream`，设置 `ECODATA_DS_MAX_CALLS=0` 与 `QT_QPA_PLATFORM=offscreen`，执行 [inspect8_evidence.py](../../../../../tools/downstream/inspect8_evidence.py)。

~~~text
python tools/downstream/inspect8_evidence.py MF6_BASE CAPTEX2_REVIEWED OUTPUT
~~~

MF6_BASE 为含 case/mfsim.nam 和 stdout.log 的基线目录，CAPTEX2_REVIEWED 为含 SURF.DAT、cmet.lst、CPUF.INP 及 CPUF.LST 的复核方案目录，OUTPUT 为新目录。运行日期、耗时和系统字体可能不同。

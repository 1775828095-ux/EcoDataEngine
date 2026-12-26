# CAMx 跨时段工程预检与原生输出复核

原生基准为 2016 年 6 月 10 日。得州独立评价保留原先的 2019 年 5 月 15 日、7 月 12 日、9 月 7 日三个窗口，均从 06 UTC 开始，连续 24 小时。开发、复核和独立留出站仍按[既定方案](../tx19/README.md)分配，独立留出仍为 9 站。**三个窗口均未找到匹配工程，未启动得州求解或计分。**

## 目录检查

将已展开的工程根目录传入平台。检查器递归查找 `CAMx.in`，只读控制文件和引用的输入，不执行工程自带脚本。可从命令行调用，也可调用 `ecodata.interface.camx7_windows.inventory` 和 `texas`。

```powershell
$env:PYTHONPATH='src;.;tools;tools/downstream'
python -m ecodata.interface.camx7_windows PROJECT
python -m pytest -q tests/test_camx7_windows.py
```

- 支持已展开、每行单项赋值的控制文件和根目录内的相对路径。根据网格数量、冷启动或重启及排放开关检查必需文件。未解析变量、路径越界、缺文件、无法核对的动态格式、输入时区与模拟时区冲突均阻止自动通过。
- 按固定标准时间将起止时间转为 UTC。对 NetCDF 核对 ITZON、SDATE、STIME、TSTEP、各变量 TFLAG 和时间覆盖。仅在排放明确启用日期忽略且时段足够时允许转人工核查。光解和臭氧柱文件仅查存在性，化学参数查版本，二进制主网格重启查头信息。
- 得州匹配还要求西六区和 7.2 版化学参数。同一时段多份控制文件须先消歧。即使标为 `needs_native_review`，仍须完成工程版本、排放来源、空间范围和原生求解核验，不代表资料获批或融合通过。

## 本次结果

[输入清单](inventory.json)中，基准冷启动 00–01 UTC 与 01–02 UTC 重启各有 16 项有效依赖。两份控制文件均允许忽略排放日期。三个点源文件的起始日期与模拟日不一致，均记为 `review_dates`。此设置只用于复核基准。

本轮逐项核验旧的 1 小时和 [12 小时原生重启](../window/README.md)文件。两份存档与本轮准备的重启输入各 16 项，内容指纹一致。核对两份存档的控制文件、执行程序、日志、重启场、质量记录、小时均值及起止时标后，首小时 14,378 个臭氧网格值逐个相同。此项为存档复核，未计为新增求解或独立过程。此次另行准备了 1 小时重启，停止等待时可用物理内存和系统提交余量中较小的一项为 4,029 MiB，低于原保护线 5,120 MiB。没有启动新的原生积分。

[TCEQ 官网](https://www.tceq.texas.gov/airquality/airmod/data/tx2019/tx2019)仍列出得州项目。此次[访问记录](access.json)中说明页返回 200，但所查文件服务的 HTTPS 请求在 TLS 阶段失败。未获取与上述三个窗口相符的 CAMx 工程。未降低证书检查要求，未将其他年份的结果用于 2019 年验证。

## 复现

按[原生重启方案](../../camx/restart_protocol.md)准备 `DATA`，`WORK` 使用新目录。下列第三条可在准备好重启输入后执行，读取以前留存的 1 小时和 12 小时原生结果。仅在新求解正常结束后使用最后一条对照本次与以前的产物。

```powershell
python tools/downstream/tx19_access.py PROBE access.json
python tools/downstream/camx_restart_native.py DATA WORK original
python tools/downstream/camx7_verify.py DATA WORK/original CHECK.json --archive PREVIOUS/original EXTENDED/original
python tools/downstream/camx7_verify.py DATA WORK/original FINAL.json --previous PREVIOUS/original
```

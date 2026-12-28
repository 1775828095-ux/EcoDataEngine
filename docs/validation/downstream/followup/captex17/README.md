# CAPTEX 六次释放的 48 小时浓度复核

**六次释放中，复核方案的浓度 RMSE 有五次低于原网格，两次低于固定等权。** 第 7 场相对原网格略有退化。三路都检出峰值的受体中，复核方案相对原网格的峰时误差六场全部持平。延长时段补了 1,021 个观测窗口，独立释放数仍为六。不能据此认定融合普遍改善扩散预报。

![逐窗绝对误差变化和两个代表受体的观测与三路浓度](errors.png)

图中负值表示复核方案绝对误差较小。示例在至少三个采样窗口且实测峰值为正的受体中，按相对网格的平均绝对误差变化，在改善组和退化组内各取最接近中位变化的例子。线段表示采样窗均值。

## 六次原生联算的结果

沿用[原复核决定](../captex5/review.json)。原网格用网格风温，固定方法把风矢量和温度分别与同小时的站点记录等权平均，复核方案保留网格风矢量，只对温度等权。三路均写入 CALMET，再让 CALPUFF 读取实际三维气象文件。复核规则从第 1 场沿用到其余释放，未逐场重新学习。本实验检验已知事件的迁移和输入修正，未用浓度选方法。单位均为 pg/m³。

|释放|首日窗口|跨日窗口|次日窗口|原网格 RMSE|固定等权 RMSE|复核方案 RMSE|
|---|---:|---:|---:|---:|---:|---:|
|1|182|55|147|4,580.385|4,346.717|4,579.499|
|2|127|47|155|2,686.894|2,809.849|2,686.821|
|3|147|57|159|2,711.868|2,670.197|2,709.735|
|4|189|50|119|3,001.517|1,944.307|3,001.486|
|5|100|2|195|900.269|859.603|900.251|
|7|231|7|28|1,966.030|2,024.612|1,966.078|

合并 1,997 个窗口等权后，三路 RMSE 分别为 2,968.301、2,750.168、2,967.671。相对原网格的改变量小于 0.03%。固定等权在第 4 场减少的误差较多，但在第 2 场和第 7 场增加误差。三路各有 70、79、70 个漏报。复核方案的峰值幅度 MAE 相对原网格四场改善、两场退化，相对固定方法三场改善、三场退化。

- [窗口明细](windows.csv)保留经纬度、UTC 起时、时长、实测及三路模拟。采样始于实际释放以后，结束不晚于释放所在整点后 48 小时。每个 3 或 6 小时连续窗口视为一个样本，含实测零值。
- [逐受体峰值](peaks.csv)中，208 个受体与场次组合至少有两个窗口且实测峰值为正。只有三路均有正峰值的 127 个组合计入峰时比较，峰时并列取首次。未检出不按零小时误差处理。峰值是观测窗内最大值，48 小时仍可能截断完整过程。
- [逐场指标](events.csv)分列原首日 legacy、修正首日 first、跨日 crossing、第二日 second 和合并 full。行业资料、模拟范围及原始质量限制见[早期说明](../captex7/README.md)、[第 2、4 场](../captex8/README.md)和[第 5、7 场](../captex8expand/README.md)。

## 云量修正与重启核验

[NOAA ISD 格式第 63–64 页](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf#page=64)区分 GF1 的总云量和不透明云量。[CALMET 表 E-12](https://www.calpuff.org/calpuff/download/MMS_Files/MMS2006_Volume2_CALMET_Preprocessors.pdf#page=290)中 ICC 需要十分量的不透明云量。原转换取成了总云量。修正后平台分别保存这两个字段，无法确定 ICC 时写缺测编码 9999。六场首日和预热共 1,230 条站时记录，567 条 ICC 改变，修正后 249 条 ICC 缺测。三路不重复计数。

1. 按[预先规定的方法](plan.md)核对原始观测和时钟。以 48 小时气象文件及扩展受体名单运行，只把首日 ICC 换回原记录。三路各 976 个原始采样窗全部重现。改用修正云量后，首日复核方案相对网格从 3 场改善变为 4 场改善。第 1 场首日复核 RMSE 从 7,416.283 变为 6,372.198，第 3 场从 4,226.482 变为 4,230.537。保留不利变化。
2. 独立复跑第 1 场原 13 小时的[短例](short.json)，三路各 110 个[结果](short.csv)与本次延长计算逐值相同。用第 2 场旧网格的 24 小时连续解核对 12 + 12 小时重启，49 个受体的 [1,176 个小时值](pilot.json)全部相同。
3. 每场每路均以连续气象场驱动两个 24 小时积分。首日只按原释放时刻和质量排放。第二日读入重启状态，源强及 24 个小时系数归零，核对求解日志、小时轴、输入摘要及受体顺序。[原生记录](native.json)保留原料、站点、控制文件、求解器、读入气象、重启文件和输出摘要。各组 CALMET 都按 IEXTRP 重置了 BIAS 以控制地面风的垂向外推，保留该提示。
4. 首日之外追加了 218 个跨日和 803 个次日完整窗口。第二天带来更多低浓度时段，不把不同时长的 RMSE 差当成算法收益。

## 复算

使用 Windows、平台 Python 环境及[指定版本的原生可执行程序与模板](../captex4/README.md)。按[第 1、3 场](../captex7/README.md)准备 REF、DATEM、CACHE，按第 5、7 场准备 EXTRA 中的 717300 和 72734，按第 4 场准备 SUPPLEMENT 中的 72425 探空包。OLD 为修正前提交 65b3ff8 按第 2 场命令产生的网格组运行目录。WORK、OUT 用新目录。原始数据和求解目录只留在本地。

~~~powershell
$env:PYTHONPATH="src;.;tools;tools/downstream"
python tools/downstream/captex6_native.py REF DATEM CACHE docs/validation/downstream/followup/captex5 WORK/short WORK/short_proof
foreach ($k in 1,2,3,4,5,7) {
  python tools/downstream/captex17.py $k REF DATEM CACHE EXTRA SUPPLEMENT "WORK/run$k" "WORK/proof$k"
  if ($LASTEXITCODE) { throw "CALPUFF $k failed" }
}
python tools/downstream/captex17_shadow.py REF DATEM WORK WORK/legacy
python tools/downstream/captex17_control.py REF OLD WORK/pilot WORK/short_proof WORK/proof1 OUT
python tools/downstream/captex17_audit.py WORK WORK/legacy DATEM OUT
python -m pytest tests/test_captex17.py
~~~

最后一条命令可用仓库内的记录单独核对时间分组、漏报分母及全部场次指标，无需原生程序。

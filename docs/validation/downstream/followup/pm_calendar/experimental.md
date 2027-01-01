# 方向冲突试验（未启用）

[九批逐项结果](experimental_ratio.csv) · [交付或结论发生变化的站点](experimental_stations.csv)

当历史比例订正要求下调，而当天邻站支持上调时，能否保留背景避免加重低估？我们在独立副本里同时检查了上调和下调。只使用前 60 个训练日期，按日期均分两段。对每个方向，如果两段中的冲突日都存在，且两段的目标与背景差值中位数都支持历史方向，则允许本次订正。否则遇到反向邻站信号时保持背景。邻站无变化不触发这个规则。

此试验只作用于平台限幅前的历史比例候选，原始对照、日期、评分和交付规则保持不变。表中 before 是本轮正式版本，after 是试验副本。全部时段均核对站号、日期、确认指纹、观测、背景、IDW、高值标识和严重退化容差。原来见过的站和时段用于复盘，不能当成新的盲测。

**没有采用这条规则。** 104 站的交付高值退化从 5 天降至 1 天，但普通退化从 41 天升至 43 天，改善从 590 天减少到 560 天，交付 RMSE 从 4.04500 升至 4.04574。新增一个动态站 `060850006`，同时 `410390059` 改用统一方案，`500070014` 保留背景。仅看高值日会漏掉这些代价。主批未交付候选中还出现了 1 个严重退化站日。

九批合计的增强交付从 40 个增到 43 个，其中动态交付从 2 个增到 3 个。交付 RMSE 从 3.43760 变为 3.43722。高值日退化从 8 天减至 4 天，其他日退化从 89 天增至 100 天，新增 7 个严重退化日。改变比例备选还会改变其他算法的排名。两个新增通过动态复核的站贡献了全部 7 个严重退化日，均为普通日。

| 站号 | 分组特征 | 出现问题的算法 | 确认期统一 → 动态 RMSE | 最后 60 天 |
| --- | --- | --- | ---: | --- |
| 380250003 | 污染水平 | 线性订正 | 2.82882 → 2.70175 | 27 天有改动，20 天改善，6 天严重高估 |
| 170191001 | 污染上升 | 比例订正 | 1.93554 → 1.93493 | 23 天有改动，22 天改善，1 天严重低估 |

[逐组复算](experimental_harm.csv)表明，确认期平均误差较小，后续时段仍可能在少数日期明显偏离观测。没有根据这 7 个日期倒推阈值或单独封禁站号。

## 复现实验副本

在 `be4bf75` 的单独副本中应用下列差异，按[九批方法](../pm_direction/README.md)运行。使用相同九批的原始站对和七月至次年六月的回溯时段。此次使用本地已核对的配对数据，通过 `pm25_network17.one` 逐个运行 `auto / combined`，对确认标签做隔离检验，并核对候选和实际写出值。下列差异仅用于复盘，未合入平台的默认路径。

```diff
--- a/src/ecodata/algorithms/pm25_local.py
+++ b/src/ecodata/algorithms/pm25_local.py
@@ -64,7 +64,24 @@
     return None


+def opposing_ratio(background, donor, observed, dates):
+    """A contrary live signal must have repeated historical support."""
+    if np.unique(dates).size < 20:
+        return None
+    _, ids, counts = np.unique(dates, return_inverse=True, return_counts=True)
+    x, z, y = (np.bincount(ids, weights=v) / counts for v in (background, donor, observed))
+    result = []
+    for sign in (-1, 1):
+        for window in np.array_split(np.arange(len(x)), 2):
+            opposed = window[(z[window] - x[window]) * sign < 0.]
+            if not len(opposed) or np.median((y[opposed] - x[opposed]) * sign) <= 0.:
+                result.append(sign)
+                break
+    return result
+
+
 def guarded(state, source, predictions):
+
     """Use the same provenance and direction check for initial, retry and replay."""
     background = predictions[BASE]
     value = apply(state, background, predictions[source])
@@ -82,6 +99,14 @@
         if state.get("require_live_agreement") is True:
             supported = (shift == np.sign(predictions[live] - background)) if live else False
         value = np.where(supported, value, background)
+    if source == RATIO and state.get("opposition_veto"):
+        veto = state["opposition_veto"]
+        other = np.asarray(predictions[state["verified_idw_source"]])
+        if (not isinstance(veto, list) or any(v not in (-1, 1) for v in veto)
+                or other.shape != np.shape(background) or not np.isfinite(other).all()):
+            raise ValueError("Invalid counter-signal for PM2.5 ratio")
+        sign = np.sign(value - background)
+        value = np.where(np.isin(sign, veto) & ((other - background)*sign < 0), background, value)
     return value


--- a/src/ecodata/desktop/paired_regimes.py
+++ b/src/ecodata/desktop/paired_regimes.py
@@ -410,6 +410,9 @@
                         station_calibration["direction_fit"] = (
                             bg[train], pred[train], obs[train], days[train])
                         pm_state["reliable_training_idw"] = reliable
+                        if pm_state.get("use_live_ratio"):
+                            pm_state["opposition_veto"] = pm25_local.opposing_ratio(
+                                bg[train], pred[train], obs[train], days[train])
                         if reliable and pm25_local.supported_sources(pm_state):
                             pm_state["support_vs_idw"] = pm25_local.challenge_supported(
                                 pm_state, bg[train], pred[train], obs[train], days[train], PEAK_LIMIT)
```

# EcoDataEngine 主线同步与逻辑修改说明（2026-12-28）

本次提交将本地最新运行并验证通过的平台代码（`D:\codex\EcoDataEngine`）同步至 `main` 分支，重点修复了**“候选算法本身优于基准，但因分组收益不显著、局部否决稀释或单叶无法转正而被整树拒选”**的 4 处核心决策与交付逻辑。

---

## 一、核心逻辑修改清单

### 1. 分组收益不显著时的“单叶最优算法转正”与窗口网格放行
- **问题原因**：当某候选算法在全局都明显优于原基准（如网格融合、部分站点任务）时，环境分组切分后的前后两组往往选中同一个好算法（或分组切分带来额外增益 `< 1%`），导致 `prune_honest_tree` 把整棵树剪回单一节点并返回 `PRUNED_TO_GLOBAL`，直接触发下游拒交（未交付任何产品）。
- **修改内容**：
  - [src/ecodata/desktop/recommendations.py](../../src/ecodata/desktop/recommendations.py)：
    - 将 `recommend_regime_plan(..., allow_verified_root=True)` 默认开启。
    - 针对通用场景（`general_uniform`）增加安全重审：当 `verdict == "PRUNED_TO_GLOBAL"`、树已折叠为单叶（`condition is None`）且非局部回退（`reason != "local_baseline_fallback"`）时，在开发集与验证集上独立复核该单一候选的局部峰值安全性（`_local_risk`）与统计胜率（`_improves`）；全部通过后再进入独立确认窗审计，验证通过则判为 `UNIFORM_VALIDATED`（不接触确认窗做重选，零数据泄漏）。
  - [src/ecodata/desktop/windowed_grid_recipe.py](../../src/ecodata/desktop/windowed_grid_recipe.py)：
    - `grouped_window_product` 显式传入 `allow_verified_root=True`。
    - 交付准入条件从仅接受 `DYNAMIC_VALIDATED` 放宽为接受 `DYNAMIC_VALIDATED`、`UNIFORM_VALIDATED`、`FIXED_VALIDATED`，使跨分块全局一致更优的算法能够正常产出 NetCDF 产品。

### 2. 修树折叠不误杀安全替代算法，避免合并退回基线
- **问题原因**：在 `prune_honest_tree` 中，若左右两个子组各自采用了安全替代算法（`verified_safe_substitute`，无局部回退）且切分收益不足阈值触发父节点折叠，原 `collapse()` 会把节点强制改回 `rollback_base`；此外存在零改变样本对比时的合并判定也过于严格。
- **修改内容**：
  - [src/ecodata/algorithms/dynamic_regime_selection.py](../../src/ecodata/algorithms/dynamic_regime_selection.py)：
    - 在 `prune_honest_tree` 的 `collapse()` 中：仅当确实有子分支回退到基线（`has_rollback`）时才整体回退；若只是 `verified_safe_substitute` 的非回退分支合并，则保留在当前掩码上 RMSE 严格低于基线的最优安全候选（`verified_safe_substitute`）。
    - 在剔除未改变行做局部对照时，全量合并校验放宽为要求总体 `pooled["RMSE"] < original["RMSE"]`（防止保留非零边界变化但稀释后略低于 1% 的合法分组被误杀）。
    - 在 `_guard_frozen_groups` 中对压缩单叶使用 `_improves` 检查并产出 `verified_root`，修复与 `test_paired_uniform_review` 的兼容。

### 3. 局部高风险分支否决后，不因收益被稀释而误杀健康兄弟分支
- **问题原因**：当某个高风险子分组因验证集峰值退化被 `local_veto` 回退到原背景后，仅剩的另一个健康子分组（本身在自己区域内有明显、安全的改进）在全站大池子里求平均后相对提升可能被稀释到 `< 1%`，原本会因此触发整站全部退回基线。
- **修改内容**：
  - [src/ecodata/algorithms/group_optimization.py](../../src/ecodata/algorithms/group_optimization.py)：
    - 在 `_optimize` 的 `local_veto` 回退审核阶段：如果全验证集局部风险安全（`review["safe"]`）、保留非基线的活跃区域内部满足 `_local_risk["safe"]` 与 `_improves`，且全验证集总体 RMSE 严格低于基线，则保留健康子分组的改进方案，只撤回有风险的那一枝。

### 4. 新增回归测试保护
- [tests/test_good_algorithm_release_fixes.py](../../tests/test_good_algorithm_release_fixes.py)：新增 4 项单元测试，分别覆盖：
  1. 窗口网格方案在分组折叠为 `UNIFORM_VALIDATED` 时正常生成交付产品；
  2. `recommend_regime_plan` 放行全局一致更优候选为 `UNIFORM_VALIDATED`，同时继续拦截 `< 1%` 微弱伪提升；
  3. `prune_honest_tree` 在非回退安全替代节点折叠时不误回退基线；
  4. `optimize` 局部否决一枝后保留另一枝安全改进的兄弟分支。

---

## 二、同步范围说明

- 本次一并将本地运行版（`VERSION: 1.0.1.dev2+integrated.20261007.r13`）相对旧 `origin/main`（`624a36f`）已集成的桌面端互通改造与算法库对齐，使 GitHub `main` 与当前本地测试/桌面运行版保持一致。
- 远程仓库其余独立实验分支（如 `origin/codex/downstream-evidence-20261225`）保留未动，避免覆盖尚未评估合并的颗粒物专项实验分支。

---

## 三、验证结果摘要（同步前于同步树实测）

- **分组/剪枝/交付核心回归测试**：17 个相关测试文件（含新增 `test_good_algorithm_release_fixes.py`）共 **123 项测试全部通过（0 失败）**；另未改动的旧站点推荐用例 `test_desktop_station_recommendation.py` 中 `test_deepseek_proposes_then_selects_before_independent_station_screen[six-formal-reject]` 存在本地原有既定失败（与本次同步/分组修复无关）。
- **真实网格融合（5 组任务：`LGHAP_AOD_GRID`、`NCEP_AIR_GRID`、`BASIN_air_temperature_GRID`、`BASIN_precipitation_GRID`、`OpenSrc DEM+PM25`）**：**`5/5` 全部由原 `PRUNED_TO_GLOBAL` 转为 `UNIFORM_VALIDATED` 正式交付**。
- **EPA PM₁₀（2023 年 16 站）**：**`14/16` 为 `UNIFORM_VALIDATED` 正式交付**（RMSE `18.7092 -> 18.0313`）。
- **EPA PM₂.₅ 跨年迁移（2022–2025 共 64 个未知站点 / 3,840 个未来站日）**：**`26/64`（`40.6%`）正式交付**，未来 RMSE `3.4733 -> 3.4332`，**严重恶化日 = `0`**（对比直接用原始 `idw` 会制造 `563` 个严重恶化日、直接用单算法 `uniform` 会制造 `564` 个严重恶化日）。

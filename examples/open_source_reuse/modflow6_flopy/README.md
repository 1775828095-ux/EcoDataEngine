# MODFLOW 6 / FloPy 接入样例

`groundwater_grid.nc` 是小型已知值网格，用于验证平台路径，不代表真实地下水工程。
运行 `python tools/generate_modflow6_flopy_example.py` 可重建 `output/`。

输出包含标准化 NetCDF、MODFLOW 6 文本包、输入分析、处理计划、质量报告和
信息损失报告。`modflow6_manifest.json` 明确区分 FloPy 回读与官方 `mf6` 运行。

# WASP 工程匹配合成测试夹具

本目录仅用于自动测试空间映射，不代表 Narragansett Bay 的真实 segment。

- `segments.geojson`：10 个带 `segment_id` 的合成多边形，CRS 为 EPSG:4326。
- `stations.csv`：包含多边形内部、附近和超出距离阈值的合成站点。
- 所有记录均标记 `synthetic_test_only=true`，不得用于真实工程结论。

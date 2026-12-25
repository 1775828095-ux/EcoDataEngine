# 三路起报海温核对

[核对脚本](../../../../tools/downstream/wrf_readback.py)只读 d01 起报时刻的海温和掩膜。适用于固定快照试验。逐时更新海温的试验还要核对后续时次及 `wrflowinp`。本轮存档缺少相应的 WPS、固定对照及平台交付档案，未运行真实三路核对。

## 运行前准备

在原生求解前保存带版本、散列和复核决定的实际交付资料。记录单源、固定、平台三套独立目录。以单源 `met_em` 的网格为准，将平台复核后实际交付的起报海温按预定的网格映射独立保存到 `delivery`。必须能追溯到交付产品，禁止从待查的输出反推。脚本不负责生成该文件、解释在线推荐是否完整或验证源数据来源，需另查原始交付记录。

`delivery` 为 NetCDF，包含 `GRID_ID=1`、`Times`、`XLAT`、`XLONG`、`LANDMASK`、`SEAICE` 和 K 单位的 `SST`。二维场按 `Time, south_north, west_east` 排列。`met_em` 对应坐标为 `XLAT_M`、`XLONG_M`。三阶段都须包含海冰比例 0–1 及陆海标记 0 或 1。缺少海冰字段时中止，不能默认整片无冰。

在本地准备 UTF-8 JSON 清单。以下路径仅说明目录结构，相对清单所在目录解析。用真实起报时间、文件名和复核决定替换。实际采用融合填 `applied`，明确整场回退填 `fallback`。没有完成推荐和复核时不能填回退。

```json
{
  "start_utc": "YYYY-MM-DDTHH:MM:SSZ",
  "decision": "applied",
  "oisst": "oisst-avhrr-v02r01.YYYYMMDD.nc",
  "delivery": "review/frozen_d01.nc",
  "single": {
    "met_em": "single/met_em.d01.start.nc",
    "wrfinput": "single/wrfinput_d01",
    "wrfout": "single/wrfout_d01_start",
    "namelist.input": "single/namelist.input",
    "wrfbdy_d01": "single/wrfbdy_d01"
  },
  "fixed": {
    "met_em": "fixed/met_em.d01.start.nc",
    "wrfinput": "fixed/wrfinput_d01",
    "wrfout": "fixed/wrfout_d01_start",
    "namelist.input": "fixed/namelist.input",
    "wrfbdy_d01": "fixed/wrfbdy_d01"
  },
  "delivered": {
    "met_em": "delivered/met_em.d01.start.nc",
    "wrfinput": "delivered/wrfinput_d01",
    "wrfout": "delivered/wrfout_d01_start",
    "namelist.input": "delivered/namelist.input",
    "wrfbdy_d01": "delivered/wrfbdy_d01"
  }
}
```

在仓库根目录执行，报告路径须尚不存在。

```sh
python tools/downstream/wrf_readback.py path/to/plan.json path/to/report.json
```

## 判定与解释

1. 固定单源起报网格和匹配位置。沿用[存档约定](protocol.md)，将前一 UTC 日的 OISST 与背景各取一半，按 float32 存储精度复算固定方案。匹配位置必须非空，不能通过缩小范围避开缺测或掩膜变化。
2. 核对三路 `namelist.input`、`wrfbdy_d01` 的 SHA256 及起报 `met_em` 中除 SST 外的变量值、维度与单位。检查 d01、首帧时刻、坐标、掩膜和温度单位。同一阶段不能跨路复用同一文件。检查项目仅涵盖清单中的文件，仍须核对 GFS 源文件、其余时次、静态地理资料、编译选项和原生日志。
3. 报告的 `vs_single` 给出同阶段相对单源的变化。`vs_previous` 按预期场 → WPS → REAL → WRF 起报帧追踪变化。`vs_target` 逐格核对预期海温，防止仅凭变化数量判定一致。经纬度绝对容差 0.00001°，SST 绝对容差 0.00001 K。固定方案、实际采用融合都要求至少一处可辨变化。明确回退则要求与单源一致。检查还会标记任一掩膜变化及同阶段路间匹配范围外的 SST 差异。
4. 缺文件、读取失败或不一致时，报告 `issues` 并以非零状态退出。若文件可读，保留文件路径、散列和九组阶段对照数值。若上游转换导致掩膜差异，应按报告定位原因并保留失败记录。即使 `issues` 为空，仍需核验实际运行命令、退出码、完整输出期和独立观测。单独的起报海温一致性无法证明原生求解成功或模拟精度改善。

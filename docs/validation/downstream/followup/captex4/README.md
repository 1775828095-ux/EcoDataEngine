# CALPUFF · 两种不同证据

## 1983 年 CAPTEX 的风场诊断

从 [NOAA DATEM](https://www.ready.noaa.gov/data/archives/datem/) 补取 1、2、3、4、5、7 号释放开始所在 UTC 整点的完整 d02 帧，每帧 30,682,500 字节。每次只取一个时刻。2 号和 5 号分别取 17:00 和 03:00，不把它们当作精确的释放时间。各帧与[原样本](../captex.md)逐字节核对公共部分，验证 624 个数据记录的层位、时间和旋转校验和。保留 43 个原始层标记，每层去除填充后有 216 × 225 个中心点，合计 12,538,800 个水平风矢量。六份 NetCDF 均已回读核对。

按 [WRF–STILT 论文式 5](https://home.chpc.utah.edu/~lin/pubs/Nehrkorn_WRF_STILT_2010.pdf) 在各自交错面计算 UWND × MSFU / MUU0 和 VWND × MSFV / MUV0，再取相邻面的均值，按 Lambert 收敛角转为地理东、北分量。用投影后正北方向的有限差分独立核对旋转符号。按 [WRF 干空气柱质量定义](https://www2.mmm.ucar.edu/wrf/WG2/wrfbrowser/html_code/dyn_em/module_big_step_utilities_em.F.html) 检查内侧面质量与相邻柱平均值，最大差 63.955 Pa。对照 [NOAA 变量说明](https://www.ready.noaa.gov/data/web/models/hysplit4/decoders/Note-arw2arl.pdf)，通量可能是时段均值，质量为时次值，两者相除不保证得到真实瞬时风。

[逐次结果](wind.csv)中，首层最大估计风速为 12.48 至 19.72 m/s。首层网格风和同帧 10 米风 U、V 分量的空间相关为 0.990896 至 0.998365。这是同源量纲检查，不能作为独立精度验证。保留 DIAGNOSTIC_ONLY_NO_CALMET 标记。尚缺完整时序、原始风与平均时间窗核验、各层海拔及对应区域的地形和土地利用。层标签不得作为海拔，不能直接冒充探空站。CAPTEX 真实示踪浓度联算仍为 0 次。

## 1990 年新英格兰官方演示的原生联算

使用 [CALPUFF 官方 EPA 包](https://www.calpuff.org/calpuff/download/download.htm)，单独验证程序链。先核对 5 个源归档摘要，从 5.8.4 取输入，从 5.8.5 取控制文件和两个模型程序，使用 6.221 后处理。读取 3 个高空站共 90 条廓线，将 2,847 对有效风向风速转为矢量，再按 CALMET RDUP 的 IFMT=1 写回。另有 95 对缺测或零值字段保留。三份 UP 文件重建后和原输入逐字节一致。

只在新目录运行。未解压归档自带的气象场及浓度输出。CALMET 生成 CMET.DAT，CALPUFF 读取后生成 CPUF.CON，按 CALPOST 输入名原样另存为 CALPUFF.CON。核验两段交接摘要、进程返回值和运行终止记录。模型按 IEXTRP 自动调整了第 1 层与其余层的 BIAS。四小时运行后，[原生记录](receipt.json)显示 SO₂ 最大小时均值 36.221 µg/m³，峰值开始于模型时钟 1990 年第 9 天 07:00。这一例为假设排放源，仅验证输入输出及程序链，不能替代 1983 年真实释放、固定融合对照和独立受体误差检验。

## 复现

先按[前置步骤](../captex.md)准备 CACHE。在 Windows 工程根目录运行以下命令。NATIVE 需为不存在的路径，WIND 为风场缓存与输出目录。外层官方示例 ZIP 中的五个归档按原文件名放在 official_archives/ 下。

~~~text
python tools/downstream/captex_upper.py CACHE WIND wind.csv
python tools/downstream/captex_native_check.py BUNDLE.zip NATIVE
python -m pytest -q tests/test_downstream_captex.py tests/test_downstream_captex_wind.py
~~~

设置 CAPTEX_LOCAL=CACHE、CAPTEX_WIND=WIND 可复测本地实测档案。数据及日志保留在 D 盘 outputs/collab-followup/round2/datem 与 outputs/collab-followup/round4-captex，原生运行在 verify 子目录。未调用在线推荐，未调整评分或交付条件。

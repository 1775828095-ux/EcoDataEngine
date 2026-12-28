"""English copy for the workspace, controls, and help panels."""

TEXT = {
    '灰色等距数据层示意': 'Stacked data layers',
    '输入检查': 'Input check',
    '核对输入文件': 'Check the input file',
    '未提供目标网格、时间范围、垂直层和单位定义': 'Target grid, time range, vertical levels and units are missing.',
    'CMAQ/CAMx 网格排放配置使用 mode="gridded_emissions"。要授权算法链试跑，请在本地 JSON 中加入 field_workflow 对象，设置 model_preprocessing=true、variable（kg 网格总量字段）和 operations（如 ["v5.emiproc_spatial"]）。若选 v5.emiproc_temporal，另需 UTC 的 daily_total_date、time_basis="UTC" 和 24 个和为 1 的逐小时分配比例 ratios。勾选一个 primary，并将目标网格或时间轴文件标为 target，然后深读核验。': 'For gridded emissions, set mode="gridded_emissions". To test preprocessing, add field_workflow to your local JSON with model_preprocessing=true, a grid total variable in kg and operations such as ["v5.emiproc_spatial"]. For v5.emiproc_temporal also set daily_total_date, time_basis="UTC" and 24 hourly ratios summing to 1. Mark one primary input and the reference grid or time file as target, then run the checks.',
    "模拟技术引擎 | 环境数据工作台 · 20261128-wrf-public": "EcoData Engine | Environmental Data Workbench · 20261128-wrf-public",
    "模拟技术引擎": "EcoData Engine", "环境数据准备工作台": "Environmental Data Workbench",
    "查看技术记录": "View technical details", "技术记录": "Technical details",
    "查看并处理": "Review issues", "下载问题清单": "Download issue list",
    "所选问题详情": "Selected issue details", "数据问题与待核实事项": "Issues to review",
    "本地数据": "Local data", "本地数据路径": "Local data path",
    "输入或拖入文件、文件夹或压缩包": "Enter a path or drag a file, folder or ZIP here",
    "选择文件": "Choose file", "选择文件夹": "Choose folder", "选择目标模型": "Select target model",
    "仅转换（不融合、不搜索）": "Convert only",
    "按所选模型的现有组件契约转换；关键单位、时间和坐标必须具备，不补造完整工程。":
        "Convert existing components without fusion or search. Required units, times and coordinates must be supplied. Missing project inputs are not generated.",
    "仅数据处理（融合/对齐，不生成模型工程）": "Data processing only",
    "请输入DeepSeek API Key": "Enter a DeepSeek API key",
    "已设置 DEEPSEEK_API_KEY 时，可以留空验证环境变量中的密钥。":
        "Leave blank to verify the key in DEEPSEEK_API_KEY if set.",
    "连接": "Connect", "取消": "Cancel", "保存": "Save", "🔑 AI 辅助已连接": "🔑 AI connected",
    "点击更换密钥；验证后安全保存在Windows凭据管理器":
        "Click to replace the key. Verified keys are saved in Windows Credential Manager.",
    "可选，例如 0.1,0.1；填写后作为硬性输出要求": "Optional, e.g. 0.1,0.1. Entered values are required for output.",
    "自动（按路由默认 NetCDF / 模型原生）": "Auto (NetCDF or native)",
    "优先统一融合，发现局部退化风险时启用动态分组": "Use uniform fusion first and group only when local performance may decline",
    "选择本地数据与目标模型，平台将评估并生成处理方案。":
        "Choose local data and a target model to check your inputs and prepare processing plans.",
    "等待数据输入": "Waiting for data", "点击下方按钮开始智能分析。": "Use the button below to start the analysis.",
    "正在执行的文件检查与处理步骤": "File checks and processing steps",
    "本地扫描结果与双重核验结果": "Local scan and cross-check results",
    "这里会显示可编辑的脱敏 JSON。请勿填写真实数值、路径、敏感字段名或工程原文。":
        "Edit the redacted JSON here. Leave out real values, paths, sensitive field names and original project text.",
    "选好数据和目标模型后点击「开始自动处理」，这里展示检查结果与依据。":
        "Select the data and target model, then click “Start automatic processing” to see the checks and supporting evidence.",
    "联机自检（合成数据）": "Test connection with synthetic data",
    "扫描数据": "Scan data", "开始自动处理": "Start automatic processing",
    "使用线上连接时，DeepSeek 会收到脱敏摘要和少量样例。":
        "When connected, DeepSeek receives a redacted summary and a small sample.",
    "确认发送": "Confirm and send", "查看算法方案": "Review plans",
    "查看推荐理由、勾选方案，再确认继续处理": "Review the reasons, select plans and continue.",
    "1  数据与任务": "1  Data and tasks", "上一页": "Previous", "下一页": "Next",
    "显示全部成员": "Show all entries", "通用交换数据": "General data exchange",
    "融合时填写用途，仅保存在本机": "Purpose of fusion (stored locally)",
    "原生转换配置：本地 JSON 文件路径": "Local JSON path for native conversion",
    "查看轻扫建议": "View scan suggestions", "深读所选并核验": "Inspect selected files",
    "生成 DeepSeek 规划预览": "Preview DeepSeek request",
    "本地建议和核验结果会显示在这里。": "Local suggestions and checks appear here.",
    "点击首页「开始自动处理」后，此处自动显示处理方案及理由。":
        "Select “Start automatic processing” under Data and tasks to see the plans and reasons here.",
    "查看检查详情": "Check details", "复验冻结网格方案": "Verify frozen grid plan",
    "载入原分块执行记录，逐块回读并比对全量摘要。此操作不重新搜索或评定精度。":
        "Read back the recorded chunks and compare their full summaries. This does not repeat the search or assess accuracy.",
    "继续处理": "Continue", "2  处理依据与方案": "2  Plans and checks",
    "生成预览后，在此检查实际待发送的 JSON。": "Check the outgoing JSON here after previewing it.",
    "审核发送后，AI 建议或复核理由会显示在这里。": "AI suggestions or review notes appear here after sending.",
    "使用模拟回复（不联网）": "Use simulated replies offline",
    "已审核，发送当前预览": "Send reviewed preview",
    "逗号分隔，填写要确认的 AI 推荐算法编号；留空用原版初始化":
        "Enter comma-separated algorithm IDs or leave blank to use the original settings.",
    "确认并执行本地处理": "Confirm and run locally",
    "动态条件分群三方对照": "Compare three grouping strategies",
    "其他已验证方案（可选）": "Other verified options (optional)",
    "其他已验证方案": "Other verified options", "导出所选方案数据产品": "Export selected output",
    "下载结果与检查记录": "Download results and checks", "3  结果与下载": "3  Results and downloads",
    "就绪 · 请选择本地数据": "Ready · Select local data",
    "检查阶段 / 对象": "Check / item", "状态": "Status", "具体问题或缺项": "Problem or missing input",
    "需要补充或核对": "What to check", "目标网格间距（纬度,经度；度）": "Grid spacing (lat, lon in degrees)",
    "目标时间分辨率": "Time resolution",
    "可选；留空按数据类型自动推荐，例如 1h、6h、1D、1ME": "Optional, e.g. 1h, 6h, 1D, 1ME. Leave blank for a recommendation.",
    "目标输出格式": "Output format", "处理概览": "Progress",
    "本地证据与决策结果": "Local evidence and decisions", "待发送给 DeepSeek": "To be sent to DeepSeek",
    "文字说明": "Explanation", "使用": "Use", "文件 / 成员": "File / entry",
    "格式": "Format", "来源角色": "Source role", "直接使用 / 格式转换": "Use directly / convert",
    "空间融合与变异寻优": "Spatial fusion and search", "CMAQ / CAMx 工程原生转换": "Native CMAQ / CAMx conversion",
    "处理方式": "Method", "目标模型": "Target model", "输入类别": "Input type", "输出格式": "Output format",
    "字段（模型映射后可自动选择）": "Field (auto after mapping)", "融合物理单位": "Physical units",
    "融合时间语义": "Time basis", "融合用途": "Purpose", "工程配置": "Project settings",
    "上方是将发送的实际 JSON 请求体。只有点击审核发送后才调用线上服务。":
        "Check the JSON request above. The service is contacted when you approve and send it.",
    "原始 JSON": "Raw JSON", "融合判断 · 可编辑": "Decision · Edit", "融合判断 · 实际分批": "Decision · Batches",
    "终审通过后显示最终推荐。": "Recommendations appear after final review.",
    "算法推荐 · 终审结果": "Recommendations · Review", "查看待发 JSON": "Outgoing JSON",
    "本批回复会在这里自动显示。": "Responses to this batch appear here.",
    "关闭抽屉": "Close panel", "点击遮罩关闭抽屉": "Close the side panel",
    "平台运行原理": "How it works", "环境数据工作台运行逻辑": "How EcoData Engine works",
    "关闭运行原理说明": "Close help", "点击遮罩关闭说明": "Dismiss help",
    "数据接入与解析": "Read the inputs",
    "上传多源数据，平台自动解析并扫描文件基础结构。":
        "Select your local files. The workbench inspects the structure of each source.",
    "安全抽样与脱敏": "Sample and redact",
    "平台从上传的数据中抽取极少量样本，并隐去敏感信息，确保隐私安全。":
        "The workbench takes a small sample and redacts sensitive information. Check the outgoing content before sharing.",
    "数据类型识别": "Identify data types",
    "将脱敏样本发给 DeepSeek 进行读取，判断数据的具体类型（如工程说明或纯数值数据）。随后，AI 会向平台索要对应的关键表头与具体数据列。":
        "When connected, DeepSeek uses redacted samples to distinguish project notes from measurements and can request relevant headers and columns.",
    "算法方案推荐": "Propose algorithms",
    "平台按要求提供脱敏后的数据，DeepSeek 根据数据特征，推荐基础的数据处理算法组合方案。":
        "DeepSeek uses the available evidence to propose combinations of processing algorithms.",
    "核心算法编译与寻优": "Test and compare locally",
    "平台以 AI 推荐的方案作为起点，启动自研的【变异算法引擎】进行深度编译与组合，对方案进行打分评测，最终筛选出评分最高的最优算法。":
        "The workbench checks the proposed steps, tests compatible alternatives locally and compares their scores with a baseline.",
    "生成依据与导出": "Review and export",
    "平台给出选择该最优算法的科学依据，用户确认后即可导出处理结果。":
        "Review the selected output and the supporting checks, then download the results.",
    "实时推演日志 (待命)": "Run log (idle)", "实时推演日志 (推演中...)": "Run log (running…)",
    "查看实时推演日志": "View run log", "实时推演日志": "Run log", "实时推演日志时间线": "Run log timeline",
    "任务开始后，处理步骤和日志会按时间显示在这里。": "Processing steps and messages appear here in chronological order.",
    "算法执行": "Execution", "AI 辅助": "AI assistance",
    "模拟技术引擎-问题清单.json": "EcoData-issues.json", "观测表.csv": "observations.csv",
    "模拟技术引擎-结果.zip": "EcoData-results.zip",
}
PHRASES = {"仅数据处理（融合/对齐，不生成模型工程）": "Data processing only"}
PATTERNS = (
    (r"^步骤 (\d+)：", r"Step \1: "),
    (r"^目标模型 · ", "Target · "),
)

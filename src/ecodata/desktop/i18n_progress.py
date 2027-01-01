"""English versions of the desktop's file inspection and streaming events."""
import re


_STAGES = {
    "文件分类": "File classification",
    "资料判断": "Input assessment",
    "算法推荐": "Algorithm recommendations",
    "融合复核": "Fusion review",
    "输出检查": "Output checks",
    "file_tools": "File inspection",
    "field_followup": "Field verification",
    "registered_graph": "Algorithm graph recommendations",
    "wrf_station_gap_recommendation": "WRF station gap filling",
    "wrf_station_gap_web_policy": "WRF station data policy",
    "regime_partition": "Dynamic grouping",
    "bayesian_revision": "Bayesian review",
    "station_proposal": "Station recommendations",
    "algorithm": "Algorithm selection",
    "plan": "Processing plan",
}
_PHASES = {
    "正在连接官网": "Connecting to the API",
    "已连接，等待思考结果": "Connected, waiting for a response",
    "已连接，正在思考": "Connected, reasoning in progress",
    "正在生成结果": "Generating results",
}
_FILES = {
    "列出工程目录": "Listing the project directory",
    "读取说明与依赖": "Reading documentation and dependencies",
    "检查字段、单位与维度": "Checking fields, units and dimensions",
    "检查完成": "Check complete",
    "该文件暂不能读取": "Unable to read this file",
}
_TOOLS = {
    "list_directory": "directory listing",
    "read_text": "documentation and dependencies",
    "read_header": "field, unit and dimension checks",
}
_WAITING = re.compile(
    r"DeepSeek (.+?) · 第\s*(\d+)\s*/\s*(\d+)\s*次尝试 · (.+?) · 已等待\s*(\d+)\s*秒"
)
_DURATION = re.compile(r"(.+) · (\d+(?:\.\d+)?)\s*秒")


def event(line):
    """Handle structured messages before general substitutions can alter a path."""
    if line.startswith("DeepSeek "):
        match = _WAITING.fullmatch(line)
        if match and match[4] in _PHASES:
            stage, attempt, total, phase, seconds = match.groups()
            label = _STAGES.get(stage, stage.replace("_", " "))
            return (f"DeepSeek · {label} · Attempt {attempt} of {total} · "
                    f"{_PHASES[phase]} · Elapsed {seconds} s")
    label, sep, path = line.partition(" · ")
    if sep and label in _FILES:
        duration = ""
        if label in ("检查完成", "该文件暂不能读取"):
            match = _DURATION.fullmatch(path)
            if match:
                path, seconds = match.groups()
                duration = f" · {seconds} s"
        if path == "输入根目录":
            path = "Input root"
        return f"{_FILES[label]} · {path}{duration}"
    if sep and label.startswith("复用已核验的文件检查："):
        tool = label.split("：", 1)[1]
        return f"Reusing verified {_TOOLS.get(tool, tool)} · {'Input root' if path == '根目录' else path}"
    if sep and label == "本地补读 CALPUFF 控制文件":
        return f"Reading the CALPUFF control file locally · {path}"
    if line.startswith("补核已列目录中的数据表头："):
        path, suffix, _ = line.partition("；仅为达到双源任务最低识别条件，不深读数组")
        if suffix:
            return ("Checking an additional header for two-source processing without reading "
                    "the full arrays · " + path.split("：", 1)[1])
    return None


TEXT = {
    "线上判断未完成，继续本地检查表头和工程控制。":
        "Online assessment incomplete. Checking headers and project settings locally.",
    "DeepSeek 文件检查回复达到输出长度上限，保留已读资料，改为小批请求…":
        "DeepSeek reached the response limit during file inspection. Keeping the files already read and requesting smaller batches…",
    "DS检查说明格式不完整，正在原有预算内请求一次格式修正，不重新读取文件…":
        "The DeepSeek inspection response is incomplete. Requesting one format correction within the existing budget without reading files again…",
    "说明中提到的科学原文件尚未读到表头；正在按已读取证据补查，不把说明文件当作实际数据。":
        "Checking the headers of the source files listed in the documentation. Only the source files count as data.",
    "平台补核已读取下载回执对应的数据表头，不读取完整观测数组…":
        "Checking headers for the downloaded files listed on the receipts without loading the full observation arrays…",
    "正在准备完整字段目录和工程说明…": "Preparing the full field catalog and project documentation…",
    "正在一次回传全部存疑字段的核验结果…": "Sending the verification results for all flagged fields together…",
    "正在核对本地执行入口并整理算法组合…": "Checking local execution options and assembling algorithm combinations…",
    "DeepSeek 确认请求超限，正在自动分批重试…": "The DeepSeek confirmation request exceeded the limit. Retrying in smaller batches…",
    "正在抽取字段数值并回传扰动样本…": "Sampling field values and sending perturbed samples…",
    "正在核验 DeepSeek 提出的组合…": "Checking the combinations proposed by DeepSeek…",
    "正在将算法链的具体失败步骤和输入要求返回 DeepSeek…":
        "Sending DeepSeek the failed workflow steps and their input requirements…",
    "已在相同时间块复跑修改方案，DeepSeek 正在比较并确认最终推荐…":
        "Retested the revised plans on the same time blocks. DeepSeek is comparing the results for the final recommendation…",
    "DeepSeek 正在根据资料组合站点与网格的试跑方案…":
        "DeepSeek is preparing trial workflows for station and grid data…",
    "正在用相同的时间块和可配对站点试跑 DeepSeek 提出的方案…":
        "Testing DeepSeek proposals on the same time blocks and matched stations…",
    "正在把各时间块的试跑分数发给 DeepSeek，比较收益、退化与修改方案…":
        "Sending scores for each time block to DeepSeek to compare gains, losses and proposed revisions…",
    "检测到初筛试跑报错或未选出得分方案，正在将试跑诊断回传 DeepSeek 改图重选…":
        "Initial screening failed or produced no scored plan. Sending diagnostics to DeepSeek to revise the workflow and try again…",
    "本次未声明局部限度，正在通过 DeepSeek 联网查询是否有直接适用的规范。":
        "No local limits were specified. DeepSeek is searching online for applicable standards.",
    "DeepSeek 正在核验候选": "DeepSeek is checking candidates",
    "已完成候选评价": "Candidate evaluation complete",
    **_PHASES,
    "TLS 证书验证失败": "TLS certificate verification failed",
    "TLS 安全连接失败": "TLS connection failed",
    "DNS 域名解析失败": "DNS lookup failed",
    "连接被拒绝，请检查系统代理端口或网络": "Connection refused. Check the proxy port or network",
    "连接中途断开，未收到完整回复": "The connection closed before the full response arrived",
    "系统代理无法建立到 DeepSeek 的安全隧道": "The system proxy could not establish a secure tunnel to DeepSeek",
    "DeepSeek 流式返回错误，未收到完整结果": "DeepSeek returned a streaming error before the response was complete",
    "ECODATA_DS_MAX_CALLS 必须是非负整数，已阻止 DeepSeek 请求。":
        "DeepSeek request blocked. ECODATA_DS_MAX_CALLS must be a nonnegative integer.",
    "密钥无效": "Invalid API key",
    "账户余额不足": "Insufficient account balance",
    "请求过于频繁": "Too many requests",
    "服务返回错误": "Service error",
    "文件检查未完成": "File inspection incomplete",
    "单项文件读取超过120秒；可继续检查其他成员": "Reading this file took more than 120 seconds. Other files can still be checked.",
    "读取期间原始输入已变化，未使用旧结果": "The input changed during inspection. Earlier results were discarded.",
    "按需检查达到48次工具预算，未冒充检查完成": "File inspection stopped at the limit of 48 tool calls. Some checks remain incomplete.",
    "已到按需检查轮数上限，工程结论尚未完成": "The file inspection round limit was reached. Project assessment is incomplete.",
}

PHRASES = {
    "站点融合的 DeepSeek 推荐未完成：": "DeepSeek station fusion recommendation incomplete: ",
    "DeepSeek 正在复核本地拦截": "DeepSeek is reviewing a local rejection",
    "历史上下文 · 原包SHA256匹配": "Previous run · Source archive SHA-256 matched",
    "证据状态 · ": "Evidence status · ",
    "历史约定 · ": "Previous settings · ",
    "需要处理：": "Action required: ",
    "单位未确认": "units unverified",
    "数据事实 · ": "Input data · ",
}

PATTERNS = (
    (r"DeepSeek\s*按需检查文件 · 第\s*(\d+)\s*轮", r"DeepSeek · On-demand file inspection · Round \1"),
    (r"DeepSeek 正在判断工程说明与数据 · 第 (\d+) 批", r"DeepSeek · Reviewing project documentation and data · Batch \1"),
    (r"DeepSeek 正在分析字段目录 · 第 (\d+)/(\d+) 批", r"DeepSeek · Analyzing the field catalog · Batch \1 of \2"),
    (r"DeepSeek 字段判断已完成 (\d+) 批，仍有 (\d+) 批待核实。",
     r"DeepSeek field assessment · Batches completed: \1 · Pending review: \2"),
    (r"DeepSeek 字段判断回复达到输出长度上限，保留已核验资料，分批重试 (\d+) 个字段…",
     r"DeepSeek reached the field assessment response limit. Keeping verified inputs and retrying \1 fields in smaller batches…"),
    (r"第 (\d+) 轮重荐：DeepSeek 正在根据上一轮初筛结果和偏差修改方案。",
     r"Revision round \1 · DeepSeek is updating the plan using the previous screening results and bias estimates."),
    (r"方案 (.+?) 已冻结，正在用原评分机制复跑初筛。",
     r"Plan \1 is locked. Repeating the initial screening with the original scoring rules."),
    (r"已生成扰动副本 (\d+)/(\d+)", r"Perturbed copies created · \1 of \2"),
    (r"DeepSeek 扰动证据分片 (\d+)/(\d+) 已响应", r"DeepSeek responded to perturbed data batch \1 of \2"),
    (r"文件读取子进程退出：(-?\d+)", r"File reader exited with code \1"),
    (r"已达到本进程 DeepSeek 调用上限（ECODATA_DS_MAX_CALLS=(\d+)），已阻止请求。",
     r"DeepSeek request blocked. This process reached its call limit (ECODATA_DS_MAX_CALLS=\1)."),
    (r"官网返回 HTTP (\d+)", r"API returned HTTP \1"),
    (r" · (\d+) 秒后自动重试（第 (\d+)/(\d+) 次）", r" · Retrying in \1 s · Attempt \2 of \3"),
    (r"；共尝试 (\d+) 次，耗时 ([\d.]+) 秒。", r" · Attempts: \1 · Elapsed \2 s"),
    (r"连接或代理握手超时（等待 (\d+) 秒）", r"connection or proxy handshake timed out after \1 s"),
    (r"回复总等待超过 (\d+) 秒", r"response time exceeded \1 s"),
    (r"等待官网回复超时（连续 (\d+) 秒未收到数据）", r"response timed out after \1 s without data"),
    (r"发送请求或等待官网响应头超时（等待 (\d+) 秒）", r"request or response headers timed out after \1 s"),
    (r"网络连接失败（(\w+)，错误码 (-?\d+)）", r"network connection failed (\1, error \2)"),
    (r"网络连接失败（(\w+)）", r"network connection failed (\1)"),
)

# 平台运行记录自动上传

桌面平台完成处理时生成一份 Markdown。运行报错时也会记录失败状态。摘要包含完成时间、目标模型、运行入口、处理状态、产物和步骤数量，以及可用的站点评分覆盖统计。原文件、原始数据、路径、密钥和详细日志留在本机。

本机配置文件位于启动目录的 .desktop-tmp/experiment-archive/config.json。示例：

    {"repository":"GitHub用户名/仓库名","branch":"main"}

平台优先使用进程环境中的 ECODATA_GITHUB_TOKEN，也支持本机 Git Credential Manager 已登录的 GitHub 凭证。授权需要能向目标仓库写入文件。凭证单独配置，配置文件只有仓库和分支。

记录在目标仓库的 docs/experiments/platform-runs 下。关闭应用、断网或缺少授权时，未上传记录保留在本机 pending 目录。重开平台、运行完成或后台计时器到点时会重试，上传成功后记录归入 uploaded。上传状态在实时日志中显示。

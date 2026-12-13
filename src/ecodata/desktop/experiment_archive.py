"""Private GitHub delivery for compact desktop run receipts."""
from base64 import b64decode, b64encode
from datetime import datetime
import json
import os
from pathlib import Path
import re
import ssl
import subprocess
from tempfile import NamedTemporaryFile
import threading
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import HTTPSHandler, HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

from ecodata.core.temporary import scratch_root


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def credential(repository):
    token = os.environ.get("ECODATA_GITHUB_TOKEN", "").strip()
    if token:
        return token
    try:
        result = subprocess.run(
            ["git", "credential", "fill"],
            input=f"protocol=https\nhost=github.com\nusername={repository.split('/', 1)[0]}\npath={repository}.git\n\n", text=True,
            capture_output=True, check=False, timeout=5,
            env={**os.environ, "GCM_INTERACTIVE": "Never", "GIT_TERMINAL_PROMPT": "0"},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode == 0:
        return next((value for line in result.stdout.splitlines() if line.startswith("password=")
                     and (value := line.partition("=")[2])), None)
    return None


_IDENTIFICATION_STAGES = {
    "file_classification": "文件分类",
    "file_tools": "按需检查文件",
    "decision": "资料判断",
    "field_followup": "字段补查",
}


def _identification_reason(error):
    """Only fixed categories leave the device, never exception text or model replies."""
    message = str(error)
    if "输出长度上限" in message or "工具调用回复不完整" in message:
        return "DeepSeek 回复达到输出长度上限"
    if "拒绝了请求体" in message or "超过模型上下文容量" in message:
        return "DeepSeek 请求超出容量"
    if "DeepSeek HTTP 429" in message:
        return "DeepSeek 请求过于频繁"
    if "DeepSeek HTTP 401" in message or "DeepSeek HTTP 403" in message:
        return "DeepSeek 授权失败"
    if "DeepSeek HTTP 402" in message:
        return "DeepSeek 账户余额不足"
    if isinstance(error, TimeoutError) or "超时" in message or "回复总等待超过" in message:
        return "识别请求超时"
    if "网络连接失败" in message or "连接中途断开" in message or "连接被拒绝" in message:
        return "识别请求连接失败"
    if "JSON" in message or "格式无效" in message:
        return "识别结果格式无效"
    return "文件识别未完成，详见本地检查记录"


def summary(result, model, *, error=None):
    time = datetime.now().astimezone()
    mode = result.get("mode")
    identification = []
    if mode == "file_identification" and error is not None:
        # A failed online step can coexist with a later, separate local run.
        # Do not attribute any local products or scores to this receipt.
        stage = result.get("stage")
        stage_name = _IDENTIFICATION_STAGES.get(stage) if isinstance(stage, str) else None
        label = f"{stage}（{stage_name}）" if stage_name else "线上识别"
        identification = [f"- 识别阶段：{label}", f"- 失败原因：{_identification_reason(error)}"]
        result = {}
    elif mode not in {"selected_operations", "native_reference_search", "independent_grid_search",
                      "independent_alignment", "component_conversion", "native_project", "data_only",
                      "fusion", "conversion", "research", "upload_smoke_test"}:
        mode = "desktop"
    continuation = result.get("continuation") or (result.get("manifest") or {}).get("continuation", {})
    local = result.get("local") or {}
    status = "FAILED" if error is not None else continuation.get("status") or ("PARTIAL" if result.get("failed_tasks") else "PROCESSED")
    if status not in {"FAILED", "PARTIAL", "PASS", "BLOCKED", "COMPLETE", "PROCESSED"}:
        status = "PROCESSED"
    station_coverage = []
    for entry in result.get("original_report", ()):
        if isinstance(entry, dict) and isinstance(entry.get("report"), list):
            station_coverage.extend(row["station_score_coverage"] for row in entry["report"]
                                    if isinstance(row, dict) and isinstance(row.get("station_score_coverage"), dict))
    lines = [
        "# 平台运行记录", "", f"- 完成时间：{time.isoformat(timespec='seconds')}",
        f"- 模型：{model if model in {'swat_plus', 'wrf', 'wrf_chem', 'cmaq', 'camx', 'calpuff', 'data_only'} else '未指定'}",
        f"- 运行入口：{mode}", f"- 处理状态：{status}", f"- 交付产物数：{len(local.get('artifacts', ())) }",
        f"- 完成步骤数：{len(continuation.get('completed_steps', ())) }",
        f"- 阻塞步骤数：{len(continuation.get('blocked_steps', ())) }",
        f"- 失败任务数：{len(result.get('failed_tasks', ())) if error is None else 1}",
        *identification,
    ]
    for item in station_coverage[:10]:
        total, scored, products = (item.get(key, 0) for key in ("total", "scored", "products"))
        if all(type(n) is int and n >= 0 for n in (total, scored, products)):
            lines.append(f"- 站点评分覆盖：{scored}/{total}，交付站点：{products}")
    return time, "\n".join(lines) + "\n"


class RunArchive:
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory else scratch_root().parent / "experiment-archive"
        self.lock = threading.Lock()

    def settings(self):
        config_path = self.directory / "config.json"
        if not config_path.exists():
            return None
        config = json.loads(config_path.read_text(encoding="utf8"))
        repo = config.get("repository", "")
        branch = config.get("branch", "main")
        if (not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", repo)
                or not re.fullmatch(r"[A-Za-z0-9._/-]+", branch)):
            raise ValueError("GitHub 运行记录目标格式无效")
        return repo, branch

    def enqueue(self, result, model, *, error=None):
        if not self.settings():
            return False
        time, content = summary(result, model, error=error)
        name = f"{time:%Y-%m-%d_%H%M%S}_{uuid4().hex[:12]}.md"
        outbox = self.directory / "pending"
        outbox.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf8", dir=outbox, delete=False) as temp:
            temp.write(content)
            path = Path(temp.name)
        path.replace(outbox / name)
        return True

    @staticmethod
    def publish(repo, branch, name, body, token):
        opener = build_opener(HTTPSHandler(context=ssl.create_default_context()), NoRedirect())
        url = f"https://api.github.com/repos/{repo}/contents/docs/experiments/platform-runs/{quote(name)}"
        headers = {"Accept": "application/vnd.github+json", "Authorization": "Bearer " + token,
                   "X-GitHub-Api-Version": "2022-11-28", "Content-Type": "application/json"}
        payload = json.dumps({"message": "Record platform run " + name.removesuffix(".md"),
                              "branch": branch, "content": b64encode(body).decode("ascii")}).encode()
        try:
            with opener.open(Request(url, data=payload, headers=headers, method="PUT"), timeout=12) as response:
                return response.status == 201
        except HTTPError as exc:
            if exc.code not in {409, 422}:
                raise
            # A response can be lost after GitHub commits the file.
            with opener.open(Request(url + "?" + urlencode({"ref": branch}), headers=headers), timeout=12) as response:
                return b64decode(json.load(response)["content"]) == body

    def flush(self, notify):
        if not self.lock.acquire(blocking=False):
            return
        try:
            settings = self.settings()
            pending = sorted((self.directory / "pending").glob("*.md"))[:10]
            if not settings or not pending:
                return
            repo, branch = settings
            token = credential(repo)
            if not token:
                notify("GitHub 运行记录待上传：本机尚未配置 GitHub 授权。")
                return
            sent = self.directory / "uploaded"
            sent.mkdir(parents=True, exist_ok=True)
            count = 0
            for path in pending:
                if self.publish(repo, branch, path.name, path.read_bytes(), token):
                    path.replace(sent / path.name)
                    count += 1
            if count:
                notify(f"已上传 {count} 份平台运行记录到 GitHub。")
        except HTTPError as error:
            notify(f"GitHub 运行记录待上传：GitHub 返回 HTTP {error.code}。")
        except (OSError, URLError, ValueError, KeyError, TypeError):
            notify("GitHub 运行记录待上传：暂时无法连接或核实上传结果。")
        finally:
            self.lock.release()

    def retry(self, notify):
        threading.Thread(target=self.flush, args=(notify,), daemon=True).start()

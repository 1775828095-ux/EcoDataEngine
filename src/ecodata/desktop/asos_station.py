"""Interpret an IEM ASOS export using its own column schema and local source evidence."""
from pathlib import PurePosixPath
import re
import subprocess
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

ASOS_HEADERS = {"station", "valid", "lon", "lat", "tmpc"}


def complete_asos_documents(tools, calls, completion):
    """Read an adjacent README for a verified ASOS-shaped table within the inspection budget."""
    folders = {PurePosixPath(name).parent for name, row in tools.rows.items()
               if row.get("format") == "CSV" and ASOS_HEADERS <= {f["name"] for f in row["fields"]}}
    if not folders:
        return calls
    for display, member in sorted(tools.directory_members.items()):
        path = PurePosixPath(display)
        if path.parent not in folders or path.name.casefold() not in {"readme.md", "readme.txt", "readme.rst"}:
            continue
        if not 0 < (member.get("bytes") or 0) <= 64 * 1024:
            continue
        for offset in range(0, member["bytes"], 16384):
            if calls >= 48 or len(completion) >= 4:
                break
            if offset in tools.document_chunks.get(display, {}):
                continue
            try:
                response = tools.call("read_text", {"path": member["path"], "offset": offset})
            except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
                response = {"ok": False, "error": str(exc)}
            completion.append(dict(source="station schema documentation", path=member["path"], offset=offset,
                                   ok=response["ok"], **({} if response["ok"] else {"error": response.get("error")})))
            calls += 1
            if not response["ok"]:
                break
    for display in tools.document_chunks:
        row = tools.rows.get(display)
        if row is not None and PurePosixPath(display).parent in folders:
            row["station_document_incomplete"] = "original_probe_payload" not in row
    return calls


def _mentions(text, path):
    return re.search(r"(?<![\w.\-/])" + re.escape(path.name) + r"(?![\w.\-/])", text)


def _pending(row, reason):
    row.pop("station_clock", None)
    row["asos_pending"] = reason
    if reason not in row["pending"]:
        row["pending"].append(reason)


def attach_asos_metadata(rows, documents):
    candidates = []
    incomplete = {row["name"] for row in rows if row.get("station_document_incomplete")}
    for row in rows:
        if row.get("format") != "CSV":
            continue
        previous = row.pop("asos_pending", None)
        if previous and previous in row["pending"]:
            row["pending"].remove(previous)
        fields = {f["name"]: f for f in row["fields"]}
        if ASOS_HEADERS <= fields.keys():
            if len({f["name"].casefold() for f in row["fields"]}) != len(row["fields"]):
                _pending(row, "ASOS 表含重复字段，无法唯一绑定观测列。")
                continue
            candidates.append((row, fields, PurePosixPath(row["name"])))

    for row, fields, path in candidates:
        if sum(str(p).casefold() == str(path).casefold() for _, _, p in candidates) != 1:
            _pending(row, "ASOS 表的包内路径不唯一，不能绑定来源说明。")
            continue
        zones, markers, sources = set(), set(), set()
        unit_conflict = False
        for doc_name, body in documents:
            doc = PurePosixPath(doc_name)
            if doc.parent != path.parent or doc_name in incomplete:
                continue
            # A source URL for a different file must not set this file's timezone.
            referenced = {p for _, _, p in candidates if p.parent == doc.parent and _mentions(body, p)}
            if path not in referenced:
                continue
            for line in body.splitlines():
                if not _mentions(line, path) or any(_mentions(line, other) for other in referenced - {path}):
                    continue
                unit_prefix = r"\btmpc\b\s*(?:为|是|in|=|:|\()\s*"
                if re.search(unit_prefix + r"(华氏|开尔文|°F\b|degF\b|Fahrenheit\b|Kelvin\b|K\b)", line, re.I):
                    unit_conflict = True
                if clock := re.search(r"\bvalid\b\s*(?:为|是|in|=|:)\s*([\w+/-]+)", line, re.I):
                    zone = clock.group(1)
                    zones.add("UTC" if zone in {"Etc/UTC", "GMT", "Etc/GMT"} else zone)
                if re.search(unit_prefix + r"(摄氏|°C\b|degC\b|Celsius\b)", line, re.I):
                    sources.add(doc_name)
            if len(referenced) != 1:
                continue
            for url in re.findall(r"https?://mesonet\.agron\.iastate\.edu/cgi-bin/request/asos\.py\?[^\s<>)]+", body):
                query = parse_qs(urlsplit(url).query)
                if not {"tmpc", "all"}.intersection(query.get("data", ())):
                    continue
                sources.add(doc_name)
                for zone in query.get("tz", ()):
                    zones.add("UTC" if zone in {"Etc/UTC", "GMT", "Etc/GMT"} else zone)
                markers.update(query.get("missing", ()))
        if unit_conflict:
            _pending(row, "说明中的 tmpc 单位与 ASOS 气温的摄氏单位冲突。")
            continue
        if not sources:
            _pending(row, "ASOS 表缺少与本文件明确关联的气温单位和 valid 时区说明或下载参数。")
            continue
        if len(zones) != 1 or len(markers) > 1:
            _pending(row, "ASOS 来源未明确唯一的有效时区或缺测定义，请核对 valid 与观测字段。")
            continue
        zone = next(iter(zones))
        try:
            ZoneInfo(zone)
        except (ValueError, ZoneInfoNotFoundError):
            _pending(row, f"ASOS 的 valid 时区 {zone!r} 无法解析。")
            continue
        from ecodata.models.scientific_schema import compare_units, identity

        value = fields["tmpc"]
        unit = value.get("unit")
        if (unit and compare_units("air_temperature", "degC", "air_temperature", unit)["status"] != "equivalent"
                or any(identity("", {key: value[key]})[0] != "air_temperature"
                       for key in ("physical_variable", "standard_name") if value.get(key))
                or value.get("temporal_semantics") not in (None, "", "instantaneous")
                or any(name.casefold() in {"unit", "units", "units of measure"} for name in fields)):
            _pending(row, "ASOS 的气温单位、物理量、时间统计含义或逐行单位需要与原字段核对。")
            continue
        profile = dict(time_column="valid", timezone=zone, documents=sorted(sources),
                       missing=next(iter(markers), None))
        fields["valid"].update(axis=True, type="time")
        fields["tmpc"].update(type="number", unit=unit or "degC", standard_name="air_temperature",
                              physical_variable="air_temperature", temporal_semantics="instantaneous",
                              unit_evidence="ASOS tmpc (Celsius), confirmed by associated source metadata")
        if markers:
            fields["tmpc"]["source_missing_marker"] = profile["missing"]
        row["station_clock"] = profile
        if "observations" not in row["roles"]:
            row["roles"].append("observations")

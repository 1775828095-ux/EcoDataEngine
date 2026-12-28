"""Draw the PM2.5 station funnel and delivery audit from public aggregates."""
import csv
from pathlib import Path
from xml.etree import ElementTree as ET


def draw(folder):
    def records(stem):
        with (folder / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    m, = [r for r in records("main") if r["version"] == "new"]
    n = {k: int(m[k]) for k in ("stations", "triggered", "frozen_split", "comparable",
                                  "dynamic_comparison_win", "dynamic_products", "products")}
    exits = {r["outcome"]: int(r["stations"]) for r in records("funnel") if r["version"] == "new"}
    routes = [r for r in records("delivery_routes") if r["panel"] == "pm25main"]
    if len(routes) != n["products"] or sum(exits.values()) != n["stations"]:
        raise ValueError("Inconsistent station counts")
    chart = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="980", height="638",
                       viewBox="0 0 980 638", role="img")
    ET.SubElement(chart, "title").text = "PM₂.₅ 分组复核与退化站日归因"
    ink, gray, teal, blue = "#123145", "#455e70", "#00765e", "#326c91"

    def rect(x, y, width, height, color):
        ET.SubElement(chart, "rect", x=str(x), y=str(y), width=str(width), height=str(height), fill=color)

    def text(x, y, label, size=18, fill=ink, bold=False):
        node = ET.SubElement(chart, "text", x=str(x), y=str(y), fill=fill)
        node.set("font-family", "Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif")
        node.set("font-size", str(size))
        node.set("font-weight", "bold" if bold else "normal")
        node.text = str(label)

    rect(0, 0, 980, 638, "white")
    text(32, 45, f"PM₂.₅  |  {n['stations']} 站的分组复核", 26, ink, True)
    text(32, 81, "每行显示该环节保留的站数。右侧说明比上一环节减少的原因。", 17, gray)
    stages = [
        ("启动动态分组", "triggered", f"另有 {exits['not_triggered']} 站未触发分组"),
        ("复核后保留分组", "frozen_split", f"{exits['validation_pruned']} 站在复核时合并分组"),
        ("组间有实际差异", "comparable", f"{exits['one_active_id']} 站各组均保留背景，{exits['equivalent_prediction']} 站各组数值相同"),
        ("三方比较胜出", "dynamic_comparison_win",
         f"{exits['no_control_win']} 站未胜过统一方案，{exits['fixed_better']} 站固定分层更好"),
        ("正式交付动态方案", "dynamic_products", f"{exits['dynamic_trial']} 站分块收益不稳定，仅供试用"),
    ]
    for i, (title, key, reason) in enumerate(stages):
        y = 128 + i * 46
        color = teal if i == 4 else blue
        text(32, y, title, 18, ink, i == 4)
        rect(211, y-16, 280, 17, "#edf2f5")
        rect(211, y-16, round(280*n[key]/n["triggered"]), 17, color)
        text(506, y, n[key], 20, color, True)
        text(564, y, reason, 17, gray)
    rect(32, 341, 916, 1, "#cbdae0")
    text(32, 385, "交付后，哪些站日的误差比原始背景更大？", 23, ink, True)
    xs = [32, 405, 530, 677, 814]
    for x, title in zip(xs, ("交付路线", "站数", "改善站日", "高值退化", "非高值退化")):
        text(x, 431, title, 17, gray, True)
    for i, name in enumerate(("未启动分组，交付统一方案", "启动分组，交付统一方案", "启动分组，交付分组方案")):
        group = [r for r in routes if (r["grouping_started"] == "True") == (i > 0)
                 and (r["verdict"] == "DYNAMIC_VALIDATED") == (i == 2)]
        scores = [sum(int(r[k]) for r in group)
                  for k in ("high_improved", "ordinary_improved", "high_worse", "ordinary_worse")]
        y = 473 + i * 40
        if i == 2:
            rect(22, y-27, 926, 39, "#e6f6ef")
        for x, item in zip(xs, (name, len(group), sum(scores[:2]), *scores[2:])):
            text(x, y, item, 18, teal if i == 2 else ink, i == 2)
    text(32, 606, "每站评价 60 天。高值以该站训练期第 90 百分位划分。表中仅统计实际交付增强结果的站点。", 16, gray)
    return ET.tostring(chart, encoding="unicode")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup/pm_calendar"
    (root / "delivery.svg").write_text(draw(root) + "\n", encoding="utf-8", newline="\n")

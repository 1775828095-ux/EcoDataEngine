"""Recreate cross-panel sign matrices from the checked per-case tables."""
import argparse
from collections import Counter
from html import escape
from pathlib import Path

if __package__:
    from .transfer_checks import HERE, flow, weather
else:
    from transfer_checks import HERE, flow, weather


def draw():
    order = ("better", "tie", "worse")
    names = ("改善", "持平", "退化")
    sites = [r for r in weather() if r["role"] == "new_weather_process"]
    cells = []
    for unit in ("C", "m_s"):
        cells.append(Counter((r["old_result"], r["new_result"]) for r in sites if r["metric"] == unit))
    cells.append(Counter((r["result_2014"], r["result_2019"]) for r in flow()))
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="534" viewBox="0 0 1260 534">',
             '<title>同一处理方法在不同站点和年份的误差变化方向</title>',
             '<rect width="1260" height="534" fill="white"/>',
             '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def label(x, y, text, size=16, color="#23415b", bold=False, anchor="start"):
        lines.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" '
                     f'font-weight="{700 if bold else 400}">{escape(str(text))}</text>')

    label(34, 44, "换一组站点或年份，误差变化方向是否一致？", 26, bold=True)
    label(34, 77, "每格为案例数。行看第一组，列看第二组。改善、持平和退化均按相对单源的 RMSE 判断。")
    for i, (title, row_name, col_name, counts) in enumerate(zip(
            ("WRF  ·  2 米气温", "WRF  ·  10 米风速", "SWAT+  ·  出口流量"),
            ("原站", "原站", "2014"), ("新站", "新站", "2019"), cells)):
        x = 34 + 410*i
        label(x, 132, title, 20, bold=True)
        label(x, 169, row_name + " ↓", 15)
        for j, name in enumerate(names):
            label(x+112+j*98, 169, col_name+" "+name, 15, anchor="middle")
            label(x, 217+j*70, name)
        for r, a in enumerate(order):
            for c, b in enumerate(order):
                n = counts[a,b]
                color = "#eef3f6" if n == 0 else ("#086655" if a == b == "better" else
                         "#8b3e30" if a == b == "worse" else "#c0d5df" if a == b else "#e1eaf0")
                ink = "#ffffff" if n and a == b and a != "tie" else "#264562"
                lines.append(f'<rect x="{x+65+c*98}" y="{181+r*70}" width="94" height="66" '
                             f'rx="4" fill="{color}"/>')
                label(x+112+c*98, 223+r*70, n, 24, ink, True, "middle")
        label(x, 426, f'两组都改善  {counts["better","better"]} / {sum(counts.values())}', 18, "#086655", True)
    lines.append('<path d="M34 452 H1226" stroke="#c0d5df"/>')
    label(34, 483, "WRF 比较相同 27 个天气过程在两批站点的试用海温效果。默认方案保留单源。3 个历史诊断过程未计入。", 15)
    label(34, 511, "SWAT+ 比较两个年份都有合格实测的 26 个流域，按实际交付计分。两个年份分别选型，不能视为同一套参数的迁移。", 15)
    return "\n".join(lines + ["</g></svg>", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, nargs="?", default=HERE / "followup/transfer.svg")
    cli.parse_args().output.write_text(draw(), encoding="utf8", newline="\n")

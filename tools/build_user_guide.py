"""Build the offline bilingual website from docs/user-guide and the sample ZIP."""
from html import escape
from math import cos, sin, tau
from pathlib import Path
import re
import shutil
import sys

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "user-guide"
IDS = ("start", "example", "models", "inputs", "review", "results", "help")
SCREENS = ("input", "plans", "results")
ICONS = {
    "key": "M12 12a5.5 5.5 0 1 1 3 3L9 21H3v-5l2-2h3v-3z M17.5 7h.01",
    "models": "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
    "review": "M5 3h14v18H5z M8 9h8 M8 14l3 3 5-5",
    "results": "M3 3v17h18M8 16v-5M13 16V5M18 16V8",
    "help": "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M9 9a3 3 0 1 1 4 2.8q-1 .5-1 2.2M12 17h.01",
    "brand": "M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5",
    "print": "M6 8V3h12v5 M6 18H3V8h18v10h-3 M6 14h12v8H6z M17 11h1",
    "language": "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M2 12h20 M12 2c-6 6-6 14 0 20 6-6 6-14 0-20",
    "search": "M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0 M16 16l5 5",
    "arrow": "M4 12h16 M14 6l6 6-6 6",
    "up": "M12 20V4 M6 10l6-6 6 6",
    "down": "M12 3v12 M7 10l5 5 5-5 M4 16v5h16v-5",
    "menu": "M3 5h18 M3 12h18 M3 19h18",
    "zoom": "M3 9V3h6 M15 3h6v6 M3 15v6h6 M15 21h6v-6",
    "close": "M6 6l12 12 M6 18L18 6",
    "note": "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M12 11v5 M12 7v.5",
    "archive": "M3 4h18v4H3z M5 8v12h14V8 M10 12h4",
    "desktop": "M3 4h18v13H3z M12 17v4 M8 21h8 M10 8l4 2.5-4 2.5z",
    "folder": "M3 7V5h7l2 2h9v13H3V7z M12 11v6 M9 14h6",
    "monitor": "M2 4h20v13H2z M8 21h8 M12 17v4",
}


def icon(name):
    return ('<svg class="icon" width="20" height="20" viewBox="0 0 24 24" fill="none" '
            'stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" '
            f'aria-hidden="true"><path d="{ICONS[name]}"/></svg>')


def landscape():
    """Decorative map layers, independent of the example data."""
    layers = ["""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 550 320">
<defs>
  <linearGradient id="water" x2="1" y2="1">
    <stop stop-color="#34d2ac"/><stop offset=".52" stop-color="#118a76"/><stop offset="1" stop-color="#036259"/>
  </linearGradient>
  <linearGradient id="base" x2="1" y2="1">
    <stop stop-color="#3aaf93"/><stop offset="1" stop-color="#0b5250"/>
  </linearGradient>
  <pattern id="mesh" width="16" height="16" patternUnits="userSpaceOnUse">
    <path d="M0 16V0H16" fill="none" stroke="#a2f2cf" stroke-width=".9"/>
  </pattern>
  <clipPath id="map"><rect x="-96" y="-96" width="192" height="192" rx="4"/></clipPath>
</defs>
<path d="M99 108v96m384-96v96M291 186v97" stroke="#66d3b0" stroke-dasharray="3 5" opacity=".7"/>"""]
    for index, y in enumerate((204, 156, 108)):
        fill = "water" if index == 2 else "base"
        layers.append(f'<g transform="translate(291 {y})">'
                      '<path d="M-192 0v5L0 84 192 5V0L0 79Z" fill="#0e6a60" stroke="#7ef9cd" opacity=".75"/>'
                      '<g transform="matrix(1 .41 -1 .41 0 0)" clip-path="url(#map)">'
                      f'<rect x="-96" y="-96" width="192" height="192" fill="url(#{fill})" '
                      f'opacity="{(0.58, 0.83, 1)[index]}"/>')
        if index < 2:
            layers.append('<rect x="-96" y="-96" width="192" height="192" fill="url(#mesh)" opacity=".48"/>')
            if index == 1:
                for x in range(-88, 96, 16):
                    for v in range(-88, 96, 16):
                        if sin(.13*x + .05*v) + cos(.066*v) > .6:
                            layers.append(f'<rect x="{x-8}" y="{v-8}" width="16" height="16" '
                                          'fill="#9affa6" opacity=".26"/>')
        else:
            for radius in range(5, 190, 6):
                points = []
                for step in range(80):
                    a = step * tau / 80
                    r = radius * (1 + .18*sin(3*a + radius/72) + .07*cos(5*a) + .025*cos(9*a))
                    x = -22 + r*cos(a)
                    v = 12 + .82*r*sin(a) + 12*sin(x/22)
                    points.append(f"{x:.1f},{v:.1f}")
                layers.append(f'<path d="M{" ".join(points)}Z" fill="none" stroke="#caffd1" '
                              f'stroke-width="{1.2 if radius % 24 == 5 else .72}" opacity=".75"/>')
        layers.append('</g><path d="M-192 0 0-78.72 192 0 0 78.72Z" fill="none" stroke="#9df2d0"/></g>')
    for x, y, h in ((180, 108, 23), (271, 93, 54), (330, 146, 37), (407, 97, 32)):
        layers.append(f'<g transform="translate({x} {y})" stroke="#dbffb3">'
                      '<ellipse rx="10" ry="4.2" fill="#cdf799" fill-opacity=".4"/>'
                      f'<path d="M0 0V-{h}"/><circle cy="-{h}" r="9" fill="#cfea92" opacity=".2"/>'
                      f'<circle cy="-{h}" r="3.8" fill="#efffc7"/></g>')
    return "".join(layers) + "</svg>"


def mobile_table(match):
    """Keep column labels beside values when rows stack on small screens."""
    table = match[0]
    columns = re.findall(r"<th>(.*?)</th>", table)

    def row(match):
        labels = iter(columns)
        return re.sub(r"<td>", lambda _: f'<td data-title="{escape(next(labels))}">', match[0])

    return re.sub(r"<tr>.*?</tr>", row, table, flags=re.S)


def build(out, language):
    cn = language == "zh"

    def t(zh, en):
        return zh if cn else en

    page, alternate = ("index.html", "en.html") if cn else ("en.html", "index.html")
    code, other = ("zh-CN", "en") if cn else ("en", "zh-CN")
    source = (GUIDE / f"{language}.md").read_text(encoding="utf-8").strip()
    intro, *chapters = re.split(r"^## ", source, flags=re.M)
    heading, lead = intro.split("\n", 1)
    title = escape(heading[2:].strip())
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    groups = {1: t("快速开始", "Get started"), 3: t("处理自己的数据", "Work with your data"),
              6: t("结果与帮助", "Results and support")}
    links, content = [], []
    for i, (key, chapter) in enumerate(zip(IDS, chapters, strict=True), 1):
        heading, body = chapter.split("\n", 1)
        text = escape(heading)
        if i in groups:
            links.append(f'<div class="group">{groups[i]}</div>')
        symbol = {"start": "monitor", "example": "desktop", "inputs": "folder"}.get(key, key)
        links.append(f'<a href="#{key}">{icon(symbol)}{text}</a>')
        if key == "results":
            links.append(f'<a class="key-link" href="#results-3">{icon("down")}{t("选择并另存方案", "Export another plan")}</a>')
        if key == "start":
            links.append(f'<a class="key-link" href="#deepseek">{icon("key")}{t("输入 DeepSeek 密钥", "DeepSeek API key")}</a>')
        title_html = f'<h2><span>{i:02}</span>{text}</h2>'
        body = body.replace("../../examples/modflow6/fusion.zip", "fusion.zip")
        main, *parts = re.split(r"^### ", body, flags=re.M)
        if key == "example" and not cn:
            parts = [re.sub(r"^Step [1-3]\. ", "", part) for part in parts]
        rendered = parser.render(main)
        if key == "start":
            items = re.findall(r"<li>(.*?)</li>", rendered, flags=re.S)
            cards = []
            for name, item in zip(("archive", "desktop", "folder"), items, strict=True):
                item = item.replace("</strong>　", "</strong>", 1)
                cards.append(f'<li>{icon(name)}{item}</li>')
            rendered = '<ol class="launch">' + "".join(cards) + "</ol>"
        if key == "example":
            rendered = rendered.replace('<a href="fusion.zip">',
                                        f'<a class="sample" download href="fusion.zip">{icon("down")}')
            rendered += '<nav class="steps" aria-label="' + t("示例步骤", "Example steps") + '">'
            for n, part in enumerate(parts, 1):
                rendered += f'<a href="#step-{n}"><span>{n}</span>{escape(part.splitlines()[0])}</a>'
            rendered += "</nav>"
        for n, part in enumerate(parts, 1):
            subhead, subbody = part.split("\n", 1)
            subhead = escape(subhead)
            fragment = parser.render(subbody)
            anchor = f"{key}-{n}"
            if key == "start" and n == 1:
                img = f"images/input-{language}.png"
                alt = t("本地数据卡片中，路径下方的 DeepSeek 密钥输入框和连接按钮",
                        "DeepSeek API key field and Connect button below the file path in Local data")
                caption = t("放大查看完整界面", "View the full screen")
                intro_html, _, steps = fragment.partition("<ol>")
                steps, end, notes = steps.partition("</ol>")
                if not end:
                    raise ValueError("Expected the API key connection steps")
                steps = steps.replace('href="https://platform.deepseek.com/api_keys"',
                                      'href="https://platform.deepseek.com/api_keys" target="_blank" rel="noopener noreferrer"')
                rendered += f"""<article id="deepseek">
<h3>{subhead}<span>{t("可选", "Optional")}</span></h3>{intro_html}
<div class="key-guide"><ol>{steps}</ol>
<figure><a class="zoom key-shot" href="{img}" aria-label="{caption} · {alt}">
<div class="key-detail"><img src="{img}" width="1220" height="865" alt="{alt}"></div>
<span>{icon('zoom')}{caption}</span></a></figure></div>
<details class="key-notes"><summary>{t("更换密钥与连接排查", "Change keys or troubleshoot a connection")}</summary>
<div>{notes}</div></details></article>"""
            elif key == "start":
                rendered += f'<article id="start-{n-1}"><h3>{subhead}</h3>{fragment}</article>'
            elif key == "example":
                img = f"images/{SCREENS[n-1]}-{language}.png"
                caption = t("放大界面", "Enlarge screenshot")
                screen = t(("数据与任务", "处理依据与方案", "结果与下载"),
                           ("Data and tasks", "Plans and checks", "Results and downloads"))[n-1]
                steps, end, rest = fragment.partition("</ol>")
                if not end:
                    raise ValueError(f"Missing ordered steps for {subhead}")
                rendered += f"""<article class="walk" id="step-{n}">
<h3><span>{n}</span>{subhead}</h3>
<div class="walk-grid"><div>{steps}{end}</div><figure>
<a class="zoom" href="{img}" aria-label="{caption} · {screen}">
<img src="{img}" alt="{screen}" width="1220" height="865" loading="lazy">
<span>{icon('zoom')}{caption}</span></a></figure></div>{rest}</article>"""
            elif anchor == "results-3":
                img = f"images/choices-{language}.png"
                alt = t("站点与网格气温示例，展开其他已验证方案，下拉栏高亮第 2 名残差反距离权重融合",
                        "Station and grid temperature example with the second plan, residual IDW fusion, highlighted")
                caption = t("放大查看结果页", "View the full results screen")
                note = t("合成气温示例 · 第 1 名是默认交付的单源方案，第 2 名是手动选择另存的融合方案。",
                         "Synthetic temperature example · Rank 1 is the single-source default. Rank 2 is the fusion plan selected for export.")
                lead_in, body_start, instructions = fragment.partition("<ol>")
                if not body_start:
                    raise ValueError("Missing export instructions")
                rendered += f"""<article id="{anchor}"><h3>{subhead}</h3>{lead_in}
<figure class="choice-shot"><a class="zoom" href="{img}" aria-label="{caption} · {alt}">
<div class="choice-detail"><img src="{img}" alt="{alt}" width="1330" height="910" loading="lazy"></div>
<span>{icon('zoom')}{caption}</span></a><figcaption>{note}</figcaption></figure>
{body_start}{instructions}</article>"""
            elif key == "help":
                answer, sep, note = fragment.partition("<blockquote>")
                rendered += (f'<details class="faq" id="{anchor}"><summary>{subhead}</summary>'
                             f'<div>{answer}</div></details>{sep}{note}')
            else:
                rendered += f'<article id="{anchor}"><h3>{subhead}</h3>{fragment}</article>'
        rendered = re.sub(r"<table>.*?</table>", mobile_table, rendered, flags=re.S)
        rendered = rendered.replace("<blockquote>", f'<blockquote>{icon("note")}').replace(
            "<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
        content.append(f'<section id="{key}">{title_html}{rendered}</section>')
    nav = "".join(links)
    toc = t("手册目录", "Contents")
    top = t("返回顶部", "Back to top")
    search = t("搜索手册", "Search the guide")
    printed = t("打印 / 保存 PDF", "Print / save PDF")
    close = t("关闭", "Close")
    shortcut = t("选择任务与模型", "Choose a model")
    html = f"""<!doctype html>
<html lang="{code}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{escape(lead.strip())}">
<link rel="alternate" hreflang="{other}" href="{alternate}">
<link rel="stylesheet" href="guide.css"><script defer src="guide.js"></script></head>
<body id="top">
<a class="skip" href="#start">{t('跳到正文', 'Skip to guide')}</a>
<header><div class="bar">
<a class="brand" href="#top">{icon('brand')}EcoData Engine</a><span class="tag">{t('使用指南', 'User guide')}</span>
<div class="actions">
<button type="button" data-search hidden aria-label="{search}">{icon('search')}<span>{search}</span><kbd>Ctrl K</kbd></button>
<button type="button" id="print" hidden aria-label="{printed}" title="{printed}">{icon('print')}<span>{printed}</span></button>
<a class="language" href="{alternate}" lang="{other}" hreflang="{other}">{icon('language')}{t('English', '中文')}</a>
</div></div><div class="reading"></div></header>
<details class="mobile"><summary>{icon('menu')}{toc}<span></span></summary><nav>{nav}</nav></details>
<div class="layout">
<aside><nav aria-label="{toc}">{nav}<a class="back" href="#top">{icon('up')}{top}</a></nav></aside>
<main>
<div class="hero">
<div class="eyebrow">{icon('monitor')}{t('Windows 桌面版', 'Windows desktop')}</div>
<h1>{title}</h1>{parser.render(lead)}
<div class="tools"><a class="primary" href="#example">{t('跟着示例操作', 'Try the example')}{icon('arrow')}</a>
<a download href="fusion.zip">{icon('down')}{t('下载示例数据', 'Download example')}<small>ZIP</small></a></div>
</div>
<div class="shortcuts"><strong>{t('已有数据？', 'Using your own data?')}</strong>
<a href="#models">{shortcut}</a>
<a href="#inputs">{t('检查输入文件', 'Check your inputs')}</a>
<a href="#results">{t('确认交付结果', 'Check the output')}</a></div>
{''.join(content)}
<footer>EcoData Engine <a href="#top">{top}{icon('up')}</a></footer>
</main></div>
<dialog id="photo" aria-label="{t('界面大图','Screenshot')}"><form method="dialog">
<button autofocus aria-label="{close}">{icon('close')}</button></form><img alt=""></dialog>
<dialog id="search" aria-label="{search}"><form method="dialog">{icon("search")}
<input id="query" type="search" autocomplete="off" autofocus aria-label="{search}" placeholder="{t('搜索步骤、模型或问题…','Search steps, models or questions…')}">
<button aria-label="{close}">{icon("close")}</button></form>
<div id="matches" aria-live="polite"></div></dialog>
</body></html>"""
    (out / page).write_text(html, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    target = Path(sys.argv[1])
    (target / "images").mkdir(exist_ok=True, parents=True)
    (target / "images/terrain.svg").write_text(landscape(), encoding="utf-8")
    for lang in ("zh", "en"):
        for key in (*SCREENS, "choices"):
            file = f"images/{key}-{lang}.png"
            shutil.copyfile(GUIDE / file, target / file)
        build(target, lang)
    for file in ("guide.css", "guide.js"):
        shutil.copyfile(GUIDE / file, target / file)
    shutil.copyfile(ROOT / "examples/modflow6/fusion.zip", target / "fusion.zip")

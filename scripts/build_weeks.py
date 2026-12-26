#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
以 docs/course-outline.md 為 single source of truth，產生 Quarto 網站頁面。

產出：
  weeks/w01.qmd … w14.qmd   每週一頁
  guides/wNN.qmd            有中文導讀的那幾週各一頁（從那一週的頁面、投影片連結的下面連過去）
  slides.qmd                投影片索引頁（偵測 slides/wNN.qmd 是否存在）
  supplements/*.qmd         補充教材各一頁（來源是手寫的 supplements/*.md）
  supplements.qmd           補充教材索引頁
  _includes/*.md            首頁／課程資訊／資源頁引用的片段
（_includes/guides/wNN.md 是中文導讀，由 private repo 的 bin/publish_guides.py 寫入，這支腳本只讀不寫）

用法：python3 scripts/build_weeks.py
改完 docs/course-outline.md 後務必重跑，否則網站與大綱會漂移。
"""

import glob
import io
import os
import re
import sys

from visibility import (public_only, assert_no_leak, has_english,
                        PUBLIC_SECTIONS, SECTION_EN)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 大綱正本在 private repo（Course-Hub），不在這個公開 repo 裡。
# export COURSE_OUTLINE=~/Course-Hub/nlp_llm/course-outline.md
SRC = os.path.expanduser(os.environ.get("COURSE_OUTLINE", ""))
WEEKS_DIR = os.path.join(ROOT, "weeks")
INC_DIR = os.path.join(ROOT, "_includes")

BANNER = ("<!-- 此檔由 scripts/build_weeks.py 從課程大綱過濾產生，請勿直接編輯。"
          "大綱正本在 private repo（$COURSE_OUTLINE），改完請重跑腳本。 -->")

# 每週的中文導讀（2026-12-24 起）：內容由 private repo 的 bin/publish_guides.py 照 sites.json 的
# `public_guides` 名單過濾後寫到這裡——檔案在就是已公開。有檔的那一週產生 guides/wNN.qmd 一頁，
# 並在那一週的頁面、「Slides for this week」的下面放一個連結。這幾段照 Speech-AI 的 build_weeks.py，兩邊要一致。
GUIDE_DIR = os.path.join(INC_DIR, "guides")
GUIDE_BANNER = ("<!-- 此檔由 scripts/build_weeks.py 自動產生，請勿直接編輯；內容在 _includes/guides/，"
                "那是 private repo 的 guides/ 過濾後的產物。 -->")
GUIDE_TITLE_RE = re.compile(r"^<!--\s*title:\s*(.+?)\s*-->$")

# 補充教材（選題／期中／期末／寫作教戰守策）：來源是手寫的 supplements/*.md
SUP_DIR = os.path.join(ROOT, "supplements")
SUP_BANNER = ("<!-- 此檔由 scripts/build_weeks.py 自動產生，"
              "請勿直接編輯；請改 supplements/*.md 後重跑腳本。 -->")
# 每份補充教材在 H1 下方用三行 HTML 註解宣告 metadata
META_RE = re.compile(r"^<!--\s*(en|order|summary):\s*(.+?)\s*-->$")

# 網站一律英文：骨架（首頁、導覽列、每週索引）與每週頁的內文都是英文，
# 只有 YAML 的 subtitle（該週中文標題）留著當對照。每週內文的英文版寫在大綱的
# <!-- en --> 區塊裡（見 visibility.py）；沒寫的週次會退回中文。
PART_OF = {}
for w in range(1, 7):
    PART_OF[w] = "Part I — Architecture"
for w in range(7, 11):
    PART_OF[w] = "Part II — Training"
for w in range(11, 15):
    PART_OF[w] = "Part III — Systems & Scrutiny"

# 首頁課程地圖：改為由週次資料產生 HTML/CSS grid（樣式在 styles.scss 的 .coursemap）。
# 好處是每個週次方塊可點、文字可被站內搜尋找到、窄螢幕會自動疊成一欄——這三件事 ASCII 與 SVG 都做不到。
# 中文的 ASCII 版仍留在 docs/course-outline.md（離線文件），英文 ASCII 版 docs/course-map-en.md 保留備查但不再上站。
MAP_EN = os.path.join(ROOT, "docs", "course-map-en.md")

# 地圖上的短標籤。週次的完整英文標題太長（"Transformer I: Attention Mechanics, ..."），
# 地圖需要另一組壓縮過的字。**改動週次主題時這裡要一起改**，少一週腳本會 sys.exit。
SHORT = {
    1:  "n-grams \u2192 seq2seq",   2:  "Tokenization",
    3:  "Attention, by hand",        4:  "The block &amp; dynamics",
    5:  "Position &amp; long context",   6:  "MoE / SSM / linear",
    7:  "Scaling laws &amp; data",   8:  "SFT, PEFT, forgetting",
    9:  "Alignment &amp; RL",        10: "Reasoning &amp; test-time",
    11: "Inference efficiency",      12: "RAG",
    13: "Agentic systems",           14: "Evaluation &amp; interp.",
}
HINGE = (3, 4)   # 全課樞紐，地圖上要highlight

# 首頁與資源頁上「可點進去」的週次。未列入的週次仍會產生 weeks/wNN.qmd
# （內容照樣過濾、照樣跟著大綱更新），但首頁的 Weekly Schedule、Course Map
# 與 Reading / Derivations table 都只顯示文字，不給連結；_quarto.yml 也把它們
# 排除在 render 清單與 sidebar 之外，所以站上不會有那些頁面，連結才不會是死的。
# **要開放某一週就把週次加進來，並同步解開 _quarto.yml 裡對應的兩處註解。**
PUBLISHED_WEEKS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}

# syllabus.qmd 與 resources.qmd 引用的英文片段（手寫，依 `<!-- file: X -->` 切段）
SITE_EN = os.path.join(ROOT, "docs", "site-en.md")
FILE_RE = re.compile(r"^<!-- file: (\S+) -->$")
# 站上要有的片段。disclaimer.md（How to Read This Site）與 halflife.md（半衰期地圖
# 與三個維護紀律）已於 2026-09-15 移除——兩者都是寫給備課的人看的，正本在
# Course-Hub 的 nlp_llm/course-outline.md 附錄 D 與開頭的使用說明。
NEEDED = ("ledger.md", "reading-questions.md", "textbooks.md",
          "reading-table.md", "derivations.md", "toolchain.md")

# 每週英文標題寫在 docs/course-outline.md 的標題下一行：<!-- en: ... -->
EN_RE = re.compile(r"^<!--\s*en:\s*(.+?)\s*-->$")


def read_source():
    if not os.path.exists(SRC):
        sys.exit("找不到大綱。請設定 COURSE_OUTLINE，例如：\n"
                 "  export COURSE_OUTLINE=~/Course-Hub/nlp_llm/course-outline.md"
                 + ("\n（目前為 %s）" % SRC if SRC else ""))
    with io.open(SRC, encoding="utf-8") as f:
        return f.read().replace("\r\n", "\n").split("\n")


def demote(lines, levels=1):
    """把標題降級：### -> ##（供每週頁面使用，頁標題由 YAML 提供）。"""
    out = []
    for ln in lines:
        m = re.match(r"^(#{2,6}) (.*)$", ln)
        if m:
            n = len(m.group(1)) - levels
            if n >= 1:
                out.append("#" * n + " " + m.group(2))
                continue
        out.append(ln)
    return out


def strip_hr(lines):
    return [ln for ln in lines if ln.strip() != "---"]


def strip_en(lines):
    """英文標題註解只給建置腳本讀，不進入網頁內容。"""
    return [ln for ln in lines if not EN_RE.match(ln.strip())]


def trim(lines):
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


# ── 清單前面要有空行 ──────────────────────────────────────
# Pandoc 不讓清單直接接在段落後面。大綱的〈參考資料〉寫成「**小標**」、下一行就是「- 」，
# 上站時整串會被併成一段「甲 - 乙 - 丙」（W7–W14 都是這樣，2026-12-26 抓到）。
def space_lists(lines):
    out, fence = [], False
    for ln in lines:
        if ln.lstrip().startswith("```"):
            fence = not fence
        prev = out[-1] if out else ""
        if (not fence and re.match(r"[-*] ", ln) and prev.strip()
                and not re.match(r"\s|[-*] |\d+\. |[>|:#<]", prev)):
            out.append("")
        out.append(ln)
    return out


# ── Demos 表的版面 ────────────────────────────────────────
# 大綱裡的 Demos 表寫成 |---|---|---|---|---|，Pandoc 對超過 --columns 的 pipe
# table 會用分隔列的破折號數決定相對欄寬，等長就是五欄各 20%——標題欄被擠成
# 兩三個字一行、說明欄也只有 20%。欄位是固定的（空 / Slides / What it shows /
# Needs / Runs on），所以比例由這裡統一給，不在大綱裡每週各寫一次。
# 標題欄同時改成兩行：連結的 **Demo N** 在上、副標 .demo-sub 小字在下
# （CSS 在 styles.scss），與投影片 footer 的「Demo N」對得上。
# 2026-10-12 起，兩門課相同。
DEMOS_HEADER = re.compile(r"^\| *\| *Slides? *\| *What it shows *\| *Needs *\| *Runs on *\|$")
DEMOS_SEP = "|" + "|".join("-" * n for n in (22, 7, 46, 15, 10)) + "|"
_DEMO_LINK = re.compile(r"^\[Demo (\d+) · (.+?)\]\((\S+)\)$")
_DEMO_PLAIN = re.compile(r"^Demo (\d+) · (.+)$")

def _demo_title(cell):
    # 大綱裡 `|  [Demo` 多打一個空格就比不中、整格原樣上站（2026-10-19 NLP-LLM W5、W6）——先 strip
    cell = cell.strip()
    m = _DEMO_LINK.match(cell)
    if m:
        return "[**Demo %s**](%s)<br>[%s]{.demo-sub}" % (m.group(1), m.group(3), m.group(2))
    m = _DEMO_PLAIN.match(cell)
    if m:
        return "**Demo %s**<br>[%s]{.demo-sub}" % (m.group(1), m.group(2))
    return cell

def format_demos_table(lines, where):
    out, i, n = [], 0, len(lines)
    while i < n:
        line = lines[i]
        if not DEMOS_HEADER.match(line.strip()):
            out.append(line); i += 1; continue
        out.append(line); i += 1
        if i >= n or not re.match(r"^\|[-| :]+\|$", lines[i].strip()):
            sys.exit("%s：Demos 表的表頭下面不是分隔列" % where)
        out.append(DEMOS_SEP); i += 1
        while i < n and lines[i].startswith("|"):
            m = re.match(r"^\| (.+?) \| ", lines[i])
            out.append(("| %s | " % _demo_title(m.group(1))) + lines[i][m.end():]
                       if m else lines[i])
            i += 1
        # 表格結束後，空行緊接著又是一列：大綱多了一個空行，pipe table 被切斷，
        # 後面那列會以純文字上站（2026-10-12 NLP-LLM W5 Demo 4 就是這樣）。
        j = i
        while j < n and not lines[j].strip():
            j += 1
        if j < n and lines[j].startswith("|") and j > i:
            sys.exit("%s：Demos 表被空行切斷（第一列：%s…）——刪掉大綱裡那個空行"
                     % (where, lines[j][:60]))
    return out


def yaml_escape(s):
    return s.replace('"', '\\"')


def slice_section(lines, start_idx):
    """從 start_idx（標題行）之後取到下一個同級或更高級標題為止。"""
    level = len(re.match(r"^(#+)", lines[start_idx]).group(1))
    body = []
    for ln in lines[start_idx + 1:]:
        m = re.match(r"^(#+) ", ln)
        if m and len(m.group(1)) <= level:
            break
        body.append(ln)
    return body


def sup_slug(path):
    """NLP_LLM_Midterm_PoC_Guide.md → midterm-poc（網址用，去掉共同前後綴）。"""
    name = os.path.splitext(os.path.basename(path))[0]
    for pre in ("NLP_LLM_",):
        if name.startswith(pre):
            name = name[len(pre):]
    for suf in ("_Guide",):
        if name.endswith(suf):
            name = name[:-len(suf)]
    return name.replace("_", "-").lower()


def build_supplements():
    """supplements/*.md → 各一頁 supplements/<slug>.qmd + 索引 supplements.qmd。"""
    written = []
    items = []
    for src in sorted(glob.glob(os.path.join(SUP_DIR, "*.md"))):
        with io.open(src, encoding="utf-8") as f:
            lines = f.read().replace("\r\n", "\n").split("\n")
        if not lines or not lines[0].startswith("# "):
            sys.exit("%s 第一行必須是 H1 標題" % src)
        zh = lines[0][2:].strip()
        meta, body = {}, []
        for ln in lines[1:]:
            m = META_RE.match(ln.strip())
            if m:
                meta[m.group(1)] = m.group(2)
            else:
                body.append(ln)
        for key in ("en", "order", "summary"):
            if key not in meta:
                sys.exit("%s 缺 <!-- %s: ... -->" % (src, key))
        slug = sup_slug(src)
        out = "\n".join([
            "---",
            'title: "%s"' % yaml_escape(meta["en"]),
            'subtitle: "%s"' % yaml_escape(zh),
            "toc-depth: 2",
            "---",
            "",
            SUP_BANNER,
            "",
        ] + trim(body)) + "\n"
        written.append(write(os.path.join(SUP_DIR, slug + ".qmd"), out))
        items.append((int(meta["order"]), meta["en"], zh, meta["summary"], slug))

    if not items:
        return written
    items.sort()
    rows = ["| Guide | What it covers |",
            "|:-------------------------------|:--------------------------|"]
    for _, en, zh, summary, slug in items:
        rows.append("| **[%s](supplements/%s.qmd)**<br>[%s]{.wk-zh} | %s |"
                    % (en, slug, zh, summary))
    written.append(write(os.path.join(ROOT, "supplements.qmd"), "\n".join([
        "---",
        'title: "Supplements"',
        'subtitle: "Guides for the midterm report, the final paper, and writing them up"',
        "toc: false",
        "---",
        "",
        SUP_BANNER,
        "",
        "These guides back the two assessed deliverables \u2014 the midterm report (40%) "
        "and the final paper (60%) \u2014 from picking a topic through to the write-up. "
        "Both are written in the ACL Rolling Review long-paper format of the report template "
        "below, and held to the standard of a conference submission rather than of "
        "coursework. The guides are roadmaps; the detailed guidance is in the boxes of the "
        "template, and where a guide differs from the template, the template governs.",
        "",
        "**The guides themselves are in Chinese**, matching how the course is taught; "
        "the report template is in English, like the papers you will write.",
        "",
    ] + rows + [
        "",
        "> **On the hardware assumption.** These guides describe the *term project*, not the course. The course itself asks nothing of your hardware \u2014 it is lectures, and the demos run in class. The project does: the problem cards were sized against a single 16 GB CUDA GPU (an RTX 5070 Ti or similar), which you provide yourself, usually your lab's machine; that is what a QLoRA run on a 7\u20138B model, or inference with a few small models, actually needs. It is a planning baseline, not a cap. If you have less, say so early and pick a card that fits: many of the analysis cards are inference-only, and the tokenizer cards need no GPU at all.",
        "",
    ])))
    return written


def read_site_en():
    """把 docs/site-en.md 依 `<!-- file: X -->` 切成 {檔名: 內容}。"""
    if not os.path.exists(SITE_EN):
        sys.exit("找不到 %s（syllabus / resources 的英文片段來源）" % SITE_EN)
    with io.open(SITE_EN, encoding="utf-8") as f:
        lines = f.read().replace("\r\n", "\n").split("\n")
    out, cur = {}, None
    for ln in lines:
        m = FILE_RE.match(ln.strip())
        if m:
            cur = m.group(1)
            out[cur] = []
        elif cur is not None:
            out[cur].append(ln)
    return dict((k, "\n".join(trim(v))) for k, v in out.items())


def guide_title(n):
    """那一週中文導讀的標題（_includes/guides/wNN.md 的第一行）；沒有導讀、或那一週還沒開放就回 None。"""
    path = os.path.join(GUIDE_DIR, "w%02d.md" % n)
    if n not in PUBLISHED_WEEKS or not os.path.isfile(path):
        return None
    with io.open(path, encoding="utf-8") as f:
        m = GUIDE_TITLE_RE.match(f.readline().strip())
    if not m:
        sys.exit("%s 第一行要是 <!-- title: … -->（由 private repo 的 bin/publish_guides.py 產生）" % path)
    return m.group(1)


def build_guide(n, title, en_title):
    """中文導讀自己一頁 guides/wNN.qmd：標題、回投影片與那一週的連結，內容用 include 帶進來。

    body-classes 給 styles.scss 框範圍（表格在手機上不橫捲、圖置中）。
    """
    return write(os.path.join(ROOT, "guides", "w%02d.qmd" % n), "\n".join([
        "---",
        'title: "W%d｜中文導讀：%s"' % (n, yaml_escape(title)),
        'subtitle: "%s"' % yaml_escape(en_title),
        "toc-depth: 2",
        "body-classes: guide",
        "---",
        "",
        GUIDE_BANNER,
        "",
        "::: {.callout-note appearance=\"minimal\"}",
        "[**▶ Slides for this week**](../slides/w%02d.qmd) · [**W%d 的網頁**](../weeks/w%02d.qmd)" % (n, n, n),
        ":::",
        "",
        "{{< include ../_includes/guides/w%02d.md >}}" % n,
        "",
    ]))


def write(path, content):
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with io.open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def main():
    # 白名單裡的區塊都要有英文標題，否則英文頁面會冒出中文小標
    lack = sorted(x for x in PUBLIC_SECTIONS if x not in SECTION_EN)
    if lack:
        sys.exit("visibility.SECTION_EN 缺少 %s 的英文標題" % lack)

    lines = read_source()

    # ── 1. 每週頁面 ───────────────────────────────────────────
    week_heads = []
    for i, ln in enumerate(lines):
        m = re.match(r"^## W(\d+)｜(.+)$", ln)
        if m:
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            me = EN_RE.match(nxt)
            if not me:
                sys.exit("W%s 缺英文標題：請在標題下一行加 <!-- en: ... -->"
                         % m.group(1))
            week_heads.append((i, int(m.group(1)), m.group(2).strip(),
                               me.group(1).strip()))

    if len(week_heads) != 14:
        sys.exit("預期 14 個週次標題，實際找到 %d 個" % len(week_heads))

    written = []
    # 分隔列的破折號長度決定欄寬比例（Topic 欄放雙語標題，需要最多空間）
    index_rows = ["| Week | Topic | Part | Slides |",
                  "|:---|:-----------------------------|:------|:------|"]

    def slides_for(n):
        """該週是否已有投影片。存在才給連結，避免死連結。"""
        rel = os.path.join("slides", "w%02d.qmd" % n)
        return rel if os.path.exists(os.path.join(ROOT, rel)) else None

    no_en = []
    for idx, (li, wnum, title, en_title) in enumerate(week_heads):
        raw = slice_section(lines, li)
        if not has_english(raw):
            no_en.append(wnum)
        body = space_lists(trim(strip_en(strip_hr(demote(public_only(raw))))))
        body = format_demos_table(body, "W%d" % wnum)
        if not body:
            sys.exit("W%d 過濾後沒有任何可公開內容——索引會產生死連結。"
                     "請檢查 visibility.PUBLIC_SECTIONS 或該週的區塊標題。" % wnum)
        fm = [
            "---",
            # 側欄的項目直接取自 title，所以英文標題放 title、中文降為 subtitle
            'title: "W%d｜%s"' % (wnum, yaml_escape(en_title)),
            'subtitle: "%s · %s"' % (PART_OF[wnum], yaml_escape(title)),
            "toc-depth: 2",
            "---",
            "",
            BANNER,
            "",
        ]
        if slides_for(wnum):
            fm += ["::: {.callout-note appearance=\"minimal\"}",
                   "[**▶ Slides for this week**](../slides/w%02d.qmd)" % wnum]
            guide = guide_title(wnum)
            if guide:
                fm += ["", "[**▶ 中文導讀**](../guides/w%02d.qmd)" % wnum]
                written.append(build_guide(wnum, guide, en_title))
            fm += [":::", ""]
        out = "\n".join(fm + body) + "\n"
        assert_no_leak(out, "W%d" % wnum)
        written.append(write(os.path.join(WEEKS_DIR, "w%02d.qmd" % wnum), out))
        sl = ("[▶ Open](slides/w%02d.qmd)" % wnum) if slides_for(wnum) else "—"
        topic = (("[%s](weeks/w%02d.qmd)" % (en_title, wnum))
                 if wnum in PUBLISHED_WEEKS else en_title)
        index_rows.append("| **W%d** | %s<br>[%s]{.wk-zh} | %s | %s |"
                          % (wnum, topic, title,
                             PART_OF[wnum].split(" — ")[-1], sl))

    # ── 2. syllabus.qmd 與 resources.qmd 引用的片段 ───────────
    # 網站是英文的，這些片段改由手寫的 docs/site-en.md 提供；
    # 中文原文留在 docs/course-outline.md，是離線閱讀用的文件，不上網站。
    en_parts = read_site_en()
    for fname in NEEDED:
        if fname not in en_parts:
            sys.exit("docs/site-en.md 缺區段 <!-- file: %s -->" % fname)
        written.append(write(os.path.join(INC_DIR, fname),
                             BANNER + "\n\n" + en_parts[fname] + "\n"))

    # 首頁的課程地圖：HTML/CSS grid，由上面的 week_heads 產生
    missing = [n for _, n, _, _ in week_heads if n not in SHORT]
    if missing:
        sys.exit("SHORT 缺少週次 %s 的短標籤（scripts/build_weeks.py）" % missing)
    parts = [("Part I — Architecture", range(1, 7)),
             ("Part II — Training", range(7, 11)),
             ("Part III — Systems & Scrutiny", range(11, 15))]
    # 連結是相對路徑，因此這個片段只能被站根目錄的 index.qmd 引用
    # 標題用 markdown 的 H2，與首頁其他區塊（Three Threads…、Weekly Schedule）一致，
    # 也才會進到頁內 TOC
    h = ['## Course Map', '', '<div class="coursemap">']
    # 地圖最上面先把終點講明白（原 ASCII 圖的目標方塊）
    h.append('<p class="cm-goal"><strong>Endpoint — read a modern LLM layer by '
             'layer:</strong> for every layer from tokenizer to agent, say why it '
             'looks the way it does and where it breaks. W1 opens with the '
             'compression framing and the compute ledger that the remaining '
             'thirteen weeks keep filling in.</p>')
    h.append('<div class="cm-grid">')
    for title, rng in parts:
        h.append('<div class="cm-col">')
        h.append('<div class="cm-part">%s</div>' % title.replace("&", "&amp;"))
        for n in rng:
            cls = "cm-wk cm-hinge" if n in HINGE else "cm-wk"
            inner = ('<span class="cm-n">W%d</span>'
                     '<span class="cm-t">%s</span>' % (n, SHORT[n]))
            if n in PUBLISHED_WEEKS:
                h.append('<a class="%s" href="weeks/w%02d.html">%s</a>'
                         % (cls, n, inner))
            else:
                # 尚未開放：保留在地圖上（看得到全課結構），但不是連結
                h.append('<div class="%s cm-soon">%s</div>' % (cls, inner))
        h.append('</div>')
    h.append('</div>')
    h.append('<p class="cm-note"><strong>W3 and W4 are the hinge.</strong> '
             'Everything in Part III reads from two objects built there — the '
             '<em>residual stream</em> and the <em>KV cache</em> — so those two weeks '
             'are the ones not to miss.</p>')
    h.append('</div>')
    written.append(write(os.path.join(INC_DIR, "coursemap.md"),
                         BANNER + "\n\n" + "\n".join(h) + "\n"))

    # 速查表與推導表裡的相對連結需指回 weeks/（未開放的週次不給連結）
    def _wk_cell(m):
        n = int(m.group(1))
        if n in PUBLISHED_WEEKS:
            return "| [W%d](weeks/w%02d.qmd) |" % (n, n)
        return "| W%d |" % n

    for fname in ("reading-table.md", "derivations.md"):
        p = os.path.join(INC_DIR, fname)
        if os.path.exists(p):
            with io.open(p, encoding="utf-8") as f:
                t = f.read()
            t = re.sub(r"^\| W(\d+) \|", _wk_cell, t, flags=re.M)
            write(p, t)

    written.append(write(os.path.join(INC_DIR, "week-index.md"),
                         BANNER + "\n\n" + "\n".join(index_rows) + "\n"))

    # ── 3. 投影片索引頁：有幾份就列幾份，不必手動維護導覽 ──────
    # 分隔列的破折號長度決定欄寬比例（Slides 欄要放得下 "Not yet available"）
    rows = ["| Week | Topic | Slides |",
            "|:---|:--------------------------|:--------|"]
    have = 0
    for _, wnum, title, en_title in week_heads:
        topic = "%s<br>[%s]{.wk-zh}" % (en_title, title)
        if slides_for(wnum):
            have += 1
            rows.append("| **W%d** | [%s](weeks/w%02d.qmd)<br>[%s]{.wk-zh} | "
                        "[▶ Open](slides/w%02d.qmd) |"
                        % (wnum, en_title, wnum, title, wnum))
        else:
            # 不斷行空格：避免窄欄位把 "Not yet available" 折成兩行
            rows.append("| W%d | %s | *Not yet available* |" % (wnum, topic))
    written.append(write(os.path.join(ROOT, "slides.qmd"), "\n".join([
        "---",
        'title: "Slides"',
        'subtitle: "English slides, Mandarin delivery — %d of 14 weeks ready"' % have,
        "toc: false",
        "---",
        "",
        BANNER,
        "",
        "The slides are written in English to accompany the Mandarin lectures. "
        "Each deck is a reveal.js page — open it in a browser, nothing to install.",
        "",
        "::: {.callout-tip}",
        "## Keyboard shortcuts",
        "`B` chalkboard layer for writing on a slide · `ESC` slide overview · "
        "`F` full screen · add `?print-pdf` to the URL to print",
        ":::",
        "",
    ] + rows + [
        "",
        "All fourteen decks are here. Three of them turn on a demo that works best "
        "if you have not seen it coming — a reward with a hole in it (W9), a hidden "
        "hint the chain of thought never mentions (W10), and an agent broken by "
        "prompt injection (W13). If you are reading on your own, make a guess at "
        "each question slide before you go on.",
        "",
    ])))

    written += build_supplements()

    print("產生 %d 個檔案：" % len(written))
    for p in written:
        print("  " + os.path.relpath(p, ROOT))
    if no_en:
        print("\n尚未有英文內文、頁面仍是中文的週次："
              + "、".join("W%d" % n for n in no_en)
              + "\n（在大綱的公開區塊加 <!-- en --> … <!-- /en --> 即可）")


if __name__ == "__main__":
    main()

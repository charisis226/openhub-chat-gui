"""tkinter Text 위젯에 마크다운을 보기 좋게 그려 주는 작은 렌더러.

지원: 제목(#~###), **굵게**, *기울임*, ~~취소선~~, `코드`, ```코드 블록```(복사 버튼),
      목록(-, *, +, 1.)과 들여쓰기, > 인용, --- 구분선, 표, [링크](http...)
외부 라이브러리 없이 동작하며, 모델 답변 속 HTML은 글자 그대로 보여 준다(실행하지 않음).
"""

import re
import tkinter as tk
import webbrowser
from tkinter import font as tkfont

INLINE_RE = re.compile(
    r"(`[^`\n]+`)"                                  # `코드`
    r"|(\*\*\*[^*\n]+\*\*\*)"                       # ***굵게+기울임***
    r"|(\*\*[^*\n]+\*\*|__[^_\n]+__)"               # **굵게**
    r"|(~~[^~\n]+~~)"                               # ~~취소선~~
    r"|(\*[^*\s\n][^*\n]*\*|(?<![\w])_[^_\s\n][^_\n]*_(?![\w]))"  # *기울임*
    r"|(\[[^\]\n]+\]\((?:https?://)[^)\s]+\))"      # [글](http://...)
    r"|(https?://[^\s<>()]+[^\s<>().,!?;:'\"])"     # 맨 URL
)
FENCE_RE = re.compile(r"^\s*(```|~~~)\s*([\w+#.-]*)\s*$")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
LIST_RE = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")
TASK_RE = re.compile(r"^\[([ xX])\]\s+(.*)$")
HR_RE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def strip_inline(text: str) -> str:
    """표 칸 너비 계산용: 서식 기호를 뺀 글자."""
    out = []
    for kind, val, _ in parse_inline(text):
        out.append(val)
    return "".join(out)


def parse_inline(text: str):
    """[(종류, 글자, url)] 로 나눈다. 종류: text/code/bold/bolditalic/italic/strike/link"""
    pos, out = 0, []
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            out.append(("text", text[pos:m.start()], None))
        tok = m.group(0)
        if m.group(1):
            out.append(("code", tok[1:-1], None))
        elif m.group(2):
            out.append(("bolditalic", tok[3:-3], None))
        elif m.group(3):
            out.append(("bold", tok[2:-2], None))
        elif m.group(4):
            out.append(("strike", tok[2:-2], None))
        elif m.group(5):
            out.append(("italic", tok[1:-1], None))
        elif m.group(6):
            label, url = tok[1:].split("](", 1)
            out.append(("link", label, url[:-1]))
        elif m.group(7):
            out.append(("link", tok, tok))
        pos = m.end()
    if pos < len(text):
        out.append(("text", text[pos:], None))
    return out


class MarkdownFonts:
    """글자 크기를 바꾸면 마크다운 글꼴도 함께 바뀌도록 묶어 둔다."""

    def __init__(self, family="Malgun Gothic", mono="Consolas", size=10):
        self.family, self.mono_family = family, mono
        self.bold = tkfont.Font(family=family, size=size, weight="bold")
        self.italic = tkfont.Font(family=family, size=size, slant="italic")
        self.bolditalic = tkfont.Font(family=family, size=size, weight="bold", slant="italic")
        self.strike = tkfont.Font(family=family, size=size, overstrike=1)
        self.mono = tkfont.Font(family=mono, size=size)
        self.h1 = tkfont.Font(family=family, size=size, weight="bold")
        self.h2 = tkfont.Font(family=family, size=size, weight="bold")
        self.h3 = tkfont.Font(family=family, size=size, weight="bold")
        self.base = tkfont.Font(family=family, size=size)
        self.resize(size)

    def resize(self, size: int):
        for f in (self.bold, self.italic, self.bolditalic, self.strike, self.base):
            f.configure(size=size)
        self.mono.configure(size=max(7, size - 1))
        self.h1.configure(size=size + 6)
        self.h2.configure(size=size + 4)
        self.h3.configure(size=size + 2)
        self.size = size


class MarkdownRenderer:
    def __init__(self, widget: tk.Text, fonts: MarkdownFonts, on_copy=None):
        self.w = widget
        self.f = fonts
        self.on_copy = on_copy  # 코드 복사 버튼을 눌렀을 때 부를 함수(text)
        self._n = 0  # 링크·표용 고유 태그 번호
        self._setup_tags()

    def _setup_tags(self):
        w, f = self.w, self.f
        w.tag_configure("md_bold", font=f.bold)
        w.tag_configure("md_italic", font=f.italic)
        w.tag_configure("md_bolditalic", font=f.bolditalic)
        w.tag_configure("md_strike", font=f.strike)
        w.tag_configure("md_code", font=f.mono, background="#eef1f5", foreground="#b31d28")
        w.tag_configure("md_codeblock", font=f.mono, background="#f4f6f8", foreground="#24292f",
                        lmargin1=14, lmargin2=14, rmargin=14, spacing1=1, spacing3=1)
        w.tag_configure("md_codelang", font=f.mono, foreground="#888", background="#f4f6f8", lmargin1=14)
        w.tag_configure("md_h1", font=f.h1, spacing1=10, spacing3=4)
        w.tag_configure("md_h2", font=f.h2, spacing1=8, spacing3=3)
        w.tag_configure("md_h3", font=f.h3, spacing1=6, spacing3=2)
        w.tag_configure("md_quote", foreground="#57606a", lmargin1=18, lmargin2=18, background="#f6f8fa")
        w.tag_configure("md_hr", foreground="#c8ccd1")
        w.tag_configure("md_link", foreground="#1a5fb4", underline=True)
        w.tag_configure("md_th", font=f.bold, background="#eef1f5")
        w.tag_configure("md_td", background="#fafbfc")
        w.tag_configure("md_para", spacing3=4)
        for lvl in range(6):
            m = 10 + lvl * 22
            w.tag_configure(f"md_li{lvl}", lmargin1=m, lmargin2=m + 16, spacing3=2)

    # ------------------------------------------------------------ 공개 함수
    def render(self, text: str):
        """위젯 끝에 마크다운을 그린다 (호출하는 쪽에서 state=normal 로 해 둘 것)."""
        lines = text.replace("\r\n", "\n").split("\n")
        i, n = 0, len(lines)
        while i < n:
            line = lines[i]
            # 코드 블록
            fm = FENCE_RE.match(line)
            if fm:
                fence, lang = fm.group(1), fm.group(2)
                j = i + 1
                body = []
                while j < n and not lines[j].strip().startswith(fence):
                    body.append(lines[j])
                    j += 1
                self._code_block("\n".join(body), lang)
                i = j + 1
                continue
            # 표
            if "|" in line and i + 1 < n and TABLE_SEP_RE.match(lines[i + 1]):
                rows = [split_row(line)]
                j = i + 2
                while j < n and "|" in lines[j] and lines[j].strip():
                    rows.append(split_row(lines[j]))
                    j += 1
                self._table(rows)
                i = j
                continue
            # 제목
            hm = HEADING_RE.match(line)
            if hm:
                lvl = min(3, len(hm.group(1)))
                self._inline(hm.group(2), (f"md_h{lvl}",))
                self._ins("\n")
                i += 1
                continue
            # 구분선
            if HR_RE.match(line):
                self._ins("─" * 40 + "\n", ("md_hr",))
                i += 1
                continue
            # 인용
            if line.lstrip().startswith(">"):
                quote = []
                while i < n and lines[i].lstrip().startswith(">"):
                    quote.append(re.sub(r"^\s*>\s?", "", lines[i]))
                    i += 1
                for q in quote:
                    self._inline(q, ("md_quote",))
                    self._ins("\n", ("md_quote",))
                continue
            # 목록
            lm = LIST_RE.match(line)
            if lm:
                indent = len(lm.group(1).replace("\t", "    "))
                lvl = min(5, indent // 2)
                marker = lm.group(2)
                body = lm.group(3)
                tm = TASK_RE.match(body)
                if tm:
                    bullet = "☑ " if tm.group(1).lower() == "x" else "☐ "
                    body = tm.group(2)
                elif marker[0].isdigit():
                    bullet = marker.rstrip(".)") + ". "
                else:
                    bullet = ("•", "◦", "▪")[lvl % 3] + " "
                tag = f"md_li{lvl}"
                self._ins(bullet, (tag,))
                self._inline(body, (tag,))
                self._ins("\n", (tag,))
                i += 1
                continue
            # 빈 줄
            if not line.strip():
                self._ins("\n")
                i += 1
                continue
            # 일반 문단
            self._inline(line, ("md_para",))
            self._ins("\n", ("md_para",))
            i += 1

    # ------------------------------------------------------------ 내부
    def _ins(self, text: str, tags=()):
        self.w.insert("end", text, tags)

    def _inline(self, text: str, base=()):
        for kind, val, url in parse_inline(text):
            if kind == "text":
                self._ins(val, base)
            elif kind == "link":
                self._n += 1
                tag = f"md_link_{id(self)}_{self._n}"
                self._ins(val, base + ("md_link", tag))
                self.w.tag_bind(tag, "<Button-1>", lambda _e, u=url: webbrowser.open(u))
                self.w.tag_bind(tag, "<Enter>", lambda _e: self.w.configure(cursor="hand2"))
                self.w.tag_bind(tag, "<Leave>", lambda _e: self.w.configure(cursor=""))
            else:
                self._ins(val, base + (f"md_{kind}",))

    def _code_block(self, code: str, lang: str):
        if self.on_copy:
            bar = tk.Frame(self.w, bg="#f4f6f8")
            tk.Label(bar, text=lang or "code", bg="#f4f6f8", fg="#888", font=self.f.mono).pack(side="left")
            tk.Button(bar, text="📋 코드 복사", relief="flat", bg="#e6e9ee", fg="#444", padx=4, pady=0,
                      cursor="hand2", font=("Malgun Gothic", 8),
                      command=lambda c=code: self.on_copy(c)).pack(side="left", padx=6)
            self._ins(" ", ("md_codelang",))
            self.w.window_create("end", window=bar)
            self._ins("\n", ("md_codelang",))
        elif lang:
            self._ins(lang + "\n", ("md_codelang",))
        self._ins(code + "\n", ("md_codeblock",))

    def _table(self, rows: list[list[str]]):
        cols = max(len(r) for r in rows)
        rows = [r + [""] * (cols - len(r)) for r in rows]
        pad = 18
        widths = []
        for c in range(cols):
            wmax = 0
            for k, r in enumerate(rows):
                font = self.f.bold if k == 0 else self.f.base
                wmax = max(wmax, font.measure(strip_inline(r[c])))
            widths.append(wmax + pad)
        self._n += 1
        tag = f"md_table_{id(self)}_{self._n}"
        stops, x = [], 10
        for wd in widths[:-1]:
            x += wd
            stops.append(x)
        self.w.tag_configure(tag, tabs=[f"{s}" for s in stops] or None, lmargin1=10, lmargin2=10)
        for k, r in enumerate(rows):
            row_tag = "md_th" if k == 0 else "md_td"
            for c, cell in enumerate(r):
                if c:
                    self._ins("\t", (tag, row_tag))
                self._inline(cell, (tag, row_tag))
            self._ins("\n", (tag, row_tag))
        self._ins("\n")

"""Clean terminal UI primitives: rounded panels, emerald unlock pills, progress bars, tables.

Pure Python standard library with ANSI 24-bit color (auto-disabled on non-TTY or
--no-color) and automatic ASCII fallback via --ascii or non-UTF8 terminals.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
import shutil
import sys
from typing import Sequence

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


@dataclass(frozen=True)
class Glyphs:
    tl: str
    tr: str
    bl: str
    br: str
    h: str
    v: str
    ml: str
    mr: str
    bar_full: str
    bar_half: str
    bar_track: str
    check: str
    cross: str
    arrow: str
    refresh: str
    dot: str
    bullet: str
    link: str
    spark: str


UNICODE = Glyphs(
    tl="╭",
    tr="╮",
    bl="╰",
    br="╯",
    h="─",
    v="│",
    ml="├",
    mr="┤",
    bar_full="━",
    bar_half="╸",
    bar_track="─",
    check="✓",
    cross="✗",
    arrow="▸",
    refresh="↻",
    dot="·",
    bullet="•",
    link="↔",
    spark="◆",
)

ASCII = Glyphs(
    tl="+",
    tr="+",
    bl="+",
    br="+",
    h="-",
    v="|",
    ml="+",
    mr="+",
    bar_full="=",
    bar_half=">",
    bar_track="-",
    check="OK",
    cross="X",
    arrow=">",
    refresh="R",
    dot=".",
    bullet="*",
    link="<->",
    spark="*",
)


PALETTE = {
    "reset": "\x1b[0m",
    "bold": "\x1b[1m",
    "dim": "\x1b[2m",
    "text": "\x1b[38;2;226;232;240m",
    "muted": "\x1b[38;2;148;163;184m",
    "border": "\x1b[38;2;71;85;105m",
    "cyan": "\x1b[38;2;56;189;248m",
    "green": "\x1b[38;2;34;197;94m",
    "amber": "\x1b[38;2;245;158;11m",
    "red": "\x1b[38;2;248;113;113m",
    "pill_green": "\x1b[1;38;2;134;239;172;48;2;16;64;36m",
    "pill_cyan": "\x1b[1;38;2;125;211;252;48;2;12;53;78m",
    "pill_amber": "\x1b[1;38;2;253;230;138;48;2;68;47;14m",
    "pill_red": "\x1b[1;38;2;254;202;202;48;2;76;24;24m",
    "pill_muted": "\x1b[38;2;203;213;225;48;2;30;41;59m",
    "banner_green": "\x1b[38;2;34;197;94m",
    "banner_title": "\x1b[1;38;2;74;222;128m",
}


def visible_len(s: str) -> int:
    return len(ANSI_RE.sub("", s))


def clip_ansi(s: str, max_width: int) -> str:
    """Clip a string containing ANSI SGR sequences to max_width visible characters."""
    if max_width <= 0:
        return ""
    out: list[str] = []
    vis = 0
    pos = 0
    has_ansi = False
    while pos < len(s) and vis < max_width:
        m = ANSI_RE.match(s, pos)
        if m:
            out.append(m.group(0))
            has_ansi = True
            pos = m.end()
            continue
        out.append(s[pos])
        vis += 1
        pos += 1
    if has_ansi:
        out.append(PALETTE["reset"])
    return "".join(out)


def supports_utf8() -> bool:
    enc = getattr(sys.stdout, "encoding", None) or ""
    if "utf" in enc.lower():
        return True
    lang = (os.environ.get("LC_ALL") or os.environ.get("LANG") or "").lower()
    return "utf" in lang


def wrap_ansi(s: str, max_width: int) -> list[str]:
    """Word-wrap a line preserving ANSI SGR codes, indentation, and word boundaries."""
    if max_width <= 8 or visible_len(s) <= max_width:
        return [s]
    plain_head = ANSI_RE.sub("", s)
    indent = len(plain_head) - len(plain_head.lstrip(" "))
    sub_indent = " " * min(indent + 2, max(2, max_width // 3))

    if "\x1b[" not in s:
        import textwrap

        wrapped = textwrap.wrap(
            s,
            width=max_width,
            break_long_words=True,
            break_on_hyphens=False,
            initial_indent="",
            subsequent_indent=sub_indent,
            drop_whitespace=True,
        )
        return wrapped or [s]

    # Tokenize into (word_or_space, trailing_sgr_state) preserving ANSI SGR state across lines.
    tokens: list[tuple[str, bool]] = []  # (raw_chunk, is_space)
    pos = 0
    buf: list[str] = []
    in_space = False
    while pos < len(s):
        m = ANSI_RE.match(s, pos)
        if m:
            buf.append(m.group(0))
            pos = m.end()
            continue
        ch = s[pos]
        ch_sp = ch.isspace()
        if not buf:
            in_space = ch_sp
            buf.append(ch)
        elif ch_sp == in_space:
            buf.append(ch)
        else:
            tokens.append(("".join(buf), in_space))
            buf = [ch]
            in_space = ch_sp
        pos += 1
    if buf:
        tokens.append(("".join(buf), in_space))

    def _update_sgr(active: list[str], chunk: str) -> list[str]:
        out = list(active)
        for m in ANSI_RE.finditer(chunk):
            seq = m.group(0)
            if seq in ("\x1b[0m", "\x1b[m"):
                out.clear()
            else:
                out.append(seq)
        return out

    lines: list[str] = []
    active_sgr: list[str] = []
    cur: list[str] = []
    cur_w = 0
    pending_space = ""
    first_line = True

    def _flush() -> None:
        nonlocal cur, cur_w, pending_space, first_line
        if cur:
            text = "".join(cur)
            if active_sgr:
                text += PALETTE["reset"]
            lines.append(text)
        cur = []
        cur_w = 0
        pending_space = ""
        first_line = False

    def _start_cont() -> None:
        nonlocal cur, cur_w
        prefix = sub_indent if not first_line else ""
        if prefix:
            cur.append(prefix)
            cur_w = len(prefix)
        if active_sgr:
            cur.append("".join(active_sgr))

    for tok, is_sp in tokens:
        tok_vis = visible_len(tok)
        if is_sp:
            if not cur and first_line:
                # Preserve leading indent on the first line.
                cur.append(tok)
                cur_w += tok_vis
            else:
                pending_space += tok
            active_sgr = _update_sgr(active_sgr, tok)
            continue

        sp_vis = visible_len(pending_space)
        if cur and cur_w + sp_vis + tok_vis <= max_width:
            if pending_space:
                cur.append(pending_space)
                cur_w += sp_vis
            cur.append(tok)
            cur_w += tok_vis
            pending_space = ""
            active_sgr = _update_sgr(active_sgr, tok)
            continue

        if cur and visible_len("".join(cur).strip()) > 0:
            _flush()
            _start_cont()
        elif not cur and not first_line:
            _start_cont()
        pending_space = ""

        avail = max(4, max_width - cur_w)
        if tok_vis <= avail:
            cur.append(tok)
            cur_w += tok_vis
            active_sgr = _update_sgr(active_sgr, tok)
        else:
            # Hard-break an oversized single token while preserving active SGR codes.
            rest = tok
            while visible_len(rest) > avail:
                piece = clip_ansi(rest, avail)
                cur.append(piece)
                # Advance past consumed visible chars in rest.
                need = visible_len(piece)
                rp = 0
                seen = 0
                while rp < len(rest) and seen < need:
                    mm = ANSI_RE.match(rest, rp)
                    if mm:
                        active_sgr = _update_sgr(active_sgr, mm.group(0))
                        rp = mm.end()
                        continue
                    rp += 1
                    seen += 1
                _flush()
                _start_cont()
                rest = rest[rp:]
                avail = max(4, max_width - cur_w)
            if rest:
                cur.append(rest)
                cur_w += visible_len(rest)
                active_sgr = _update_sgr(active_sgr, rest)

    if cur:
        _flush()
    return lines or [s]


class UI:
    """Stateful terminal formatter respecting TTY, color, and ASCII flags."""

    def __init__(self, color: bool | None = None, ascii_only: bool = False, width: int | None = None):
        if color is None:
            env_no_color = bool(os.environ.get("NO_COLOR"))
            color = (not env_no_color) and hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
        self.color = bool(color)
        self.ascii_only = bool(ascii_only or not supports_utf8())
        self.g = ASCII if self.ascii_only else UNICODE
        self._explicit_width = width

    @property
    def width(self) -> int:
        if self._explicit_width is not None:
            return max(60, self._explicit_width)
        cols = shutil.get_terminal_size((110, 30)).columns
        return max(64, min(126, cols - 2))

    def c(self, tone: str, text: str) -> str:
        if not self.color or tone not in PALETTE:
            return text
        return f"{PALETTE[tone]}{text}{PALETTE['reset']}"

    def bold(self, text: str) -> str:
        if not self.color:
            return text
        return f"{PALETTE['bold']}{text}{PALETTE['reset']}"

    def pill(self, label: str, tone: str = "muted") -> str:
        key = f"pill_{tone}"
        padded = f" {label} "
        if not self.color or key not in PALETTE:
            return f"[{padded}]"
        return f"{PALETTE[key]}{padded}{PALETTE['reset']}"

    def status_pill(self, category: str) -> str:
        g = self.g
        if category == "ALREADY_ACTIVE":
            return self.pill(f"{g.check} ACTIVE", "green")
        if category == "ELIGIBLE_NO_SUDO":
            return self.pill(f"{g.arrow} NO SUDO", "cyan")
        if category == "ELIGIBLE_RUNTIME_SUDO":
            return self.pill(f"{g.arrow} SUDO", "amber")
        if category == "ELIGIBLE_REBOOT_REQUIRED":
            return self.pill(f"{g.refresh} REBOOT", "amber")
        if category == "MANUAL_BIOS_OR_VBIOS":
            return self.pill("MANUAL", "muted")
        if category == "OPTIONAL_ENGINE":
            return self.pill(f"{g.dot} OPTIONAL", "cyan")
        if category == "PASS":
            return self.pill(f"{g.check} PASS", "green")
        if category == "UNLOCKED":
            return self.pill(f"{g.check} UNLOCKED", "green")
        if category == "HOST_FIX_SUDO":
            return self.pill(f"! FIX {g.dot} SUDO", "amber")
        if category == "HOST_FIX_REBOOT":
            return self.pill(f"{g.refresh} FIX {g.dot} REBOOT", "amber")
        if category == "PENDING_REBOOT":
            return self.pill(f"{g.refresh} PENDING REBOOT", "cyan")
        if category == "UPSTREAM_GUIDE":
            return self.pill("UPSTREAM GUIDE", "muted")
        if category == "UNSUPPORTED_DRIVER":
            return self.pill("DRV >= 595.45", "muted")
        if category == "NOT_APPLICABLE":
            return self.pill("- N/A", "muted")
        if category == "WARNING_SMALL_BAR1_HANG_RISK":
            return self.pill("! WARNING", "amber")
        if category == "WARNING_NEXT_BOOT_REGRESSION":
            return self.pill("! BOOT RISK", "red")
        if category == "WARNING":
            return self.pill("! WARNING", "amber")
        if category == "FAIL":
            return self.pill(f"{g.cross} FAIL", "red")
        return self.pill(category, "muted")

    def progress_bar(self, done: int, total: int, bar_width: int = 24) -> str:
        total_safe = max(1, total)
        frac = max(0.0, min(1.0, done / total_safe))
        full = int(frac * bar_width)
        rem = (frac * bar_width) - full
        half = 1 if (rem >= 0.35 and full < bar_width) else 0
        empty = max(0, bar_width - full - half)
        filled_s = self.g.bar_full * full + self.g.bar_half * half
        track_s = self.g.bar_track * empty
        bar = self.c("green", filled_s) + self.c("border", track_s)
        pct = int(round(frac * 100))
        return f"{bar}  {self.bold(f'{done}/{total}')} {self.c('muted', f'({pct}%)')}"

    def _pad_line(self, content: str, inner_w: int) -> str:
        clipped = clip_ansi(content, inner_w)
        pad = max(0, inner_w - visible_len(clipped))
        return clipped + (" " * pad)

    def card(
        self,
        title: str,
        lines: Sequence[str],
        accent: str = "border",
        subtitle: str = "",
        width: int | None = None,
    ) -> str:
        w = width or self.width
        inner = max(20, w - 6)  # "|  " + content + "  |"
        g = self.g
        bcol = accent if accent in PALETTE else "border"
        title_col = "banner_title" if accent == "green" else ("cyan" if accent == "cyan" else ("red" if accent == "red" else "text"))

        max_head = max(10, w - 5)
        disp_title = title
        disp_sub = subtitle
        if disp_sub:
            full_len = visible_len(f" {disp_title} {g.dot} {disp_sub} ")
            if full_len > max_head:
                rem = max_head - visible_len(f" {disp_title} {g.dot}  ")
                if rem >= 6:
                    disp_sub = disp_sub[: rem - 3].rstrip() + "..."
                else:
                    disp_sub = ""
        if visible_len(f" {disp_title} ") > max_head:
            keep = max(4, max_head - 5)
            disp_title = disp_title[:keep].rstrip() + "..."
        head = f" {disp_title} "
        if disp_sub:
            head += f"{g.dot} {disp_sub} "
        head_vis = visible_len(head)
        top_fill = max(1, w - 3 - head_vis)
        top = (
            self.c(bcol, g.tl + g.h)
            + self.c(title_col, f" {disp_title} ")
            + (self.c("muted", f"{g.dot} {disp_sub} ") if disp_sub else "")
            + self.c(bcol, g.h * top_fill + g.tr)
        )
        bot = self.c(bcol, g.bl + g.h * (w - 2) + g.br)
        vl = self.c(bcol, g.v)
        body: list[str] = []
        for ln in lines:
            raw_parts = str(ln).splitlines() or [""]
            for raw_ln in raw_parts:
                for wln in wrap_ansi(raw_ln, inner):
                    body.append(f"{vl}  {self._pad_line(wln, inner)}  {vl}")
        return "\n".join([top, *body, bot])

    def divider(self, width: int | None = None, accent: str = "border") -> str:
        w = width or self.width
        return self.c(accent, self.g.ml + self.g.h * (w - 2) + self.g.mr)

    def banner_unlocked(self, title: str, lines: Sequence[str], badge: str = "UNLOCKED", raw_lines: bool = False) -> str:
        header = f"{self.g.check} {badge}: {title}"
        body = [""]
        if raw_lines:
            body.extend(str(ln) for ln in lines)
        else:
            for ln in lines:
                plain = ANSI_RE.sub("", str(ln))
                if not plain.strip():
                    body.append("")
                elif plain.startswith("-") or plain.startswith("  ") or plain.startswith("Scanned ") or plain.startswith("RTX "):
                    body.append(f"   {ln}")
                else:
                    body.append(f"{self.c('green', self.g.check)}  {ln}")
        body.append("")
        return self.card(header, body, accent="green")

    def hero(self, title: str, subtitle: str, meta_right: str = "") -> str:
        w = self.width
        inner = max(20, w - 6)
        g = self.g
        line1_left = f"{self.c('cyan', g.spark)} {self.bold(title)}  {self.c('muted', subtitle)}"
        if meta_right:
            gap = max(2, inner - visible_len(line1_left) - visible_len(meta_right))
            line1 = line1_left + (" " * gap) + self.c("muted", meta_right)
        else:
            line1 = line1_left
        return self.card("FRIEZA", [line1], accent="cyan", width=w)

    def table(
        self,
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        aligns: Sequence[str] | None = None,
        gap: int = 2,
    ) -> list[str]:
        if not headers:
            return []
        ncols = len(headers)
        al = list(aligns) if aligns else ["l"] * ncols
        widths = [visible_len(h) for h in headers]
        for r in rows:
            for i in range(min(ncols, len(r))):
                widths[i] = max(widths[i], visible_len(r[i]))

        sep = " " * gap

        def fmt_row(cells: Sequence[str], is_header: bool = False) -> str:
            parts = []
            for i in range(ncols):
                val = cells[i] if i < len(cells) else ""
                pad = max(0, widths[i] - visible_len(val))
                if al[i] == "r":
                    chunk = (" " * pad) + val
                elif al[i] == "c":
                    lp = pad // 2
                    chunk = (" " * lp) + val + (" " * (pad - lp))
                else:
                    chunk = val + (" " * pad)
                parts.append(self.c("muted", chunk) if is_header else chunk)
            return sep.join(parts)

        lines = [fmt_row(headers, is_header=True)]
        rule = sep.join(self.c("border", self.g.h * widths[i]) for i in range(ncols))
        lines.append(rule)
        for r in rows:
            lines.append(fmt_row(r, is_header=False))
        return lines

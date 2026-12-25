"""
Convert REPORT.md into publication-grade REPORT.pdf (ReportLab) and REPORT.docx
(python-docx) with native tables, embedded 300-DPI figures, rendered LaTeX
equation, callout boxes, running headers/footers, and page numbers.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
REPORT_MD = ROOT / "REPORT.md"
REPORT_PDF = ROOT / "REPORT.pdf"
REPORT_DOCX = ROOT / "REPORT.docx"
EQ_PNG = Path(r"C:\Users\user\.gemini\antigravity-cli\brain\1281e9f1-6310-4f91-ba0c-0685e75b8faa\scratch\eq_conv_bn_fusion.png")

NAVY_HEX = "1E3A5F"
SLATE_BG_HEX = "F8FAFC"
BORDER_HEX = "CBD5E1"
CALLOUT_BG_HEX = "EFF6FF"
CALLOUT_BORDER_HEX = "2563EB"


def render_fusion_equation(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.6, 0.95), dpi=300)
    fig.patch.set_facecolor("white")
    eq = (
        r"$W_{\mathrm{fused}}[oc] = \frac{\gamma_{oc}}{\sqrt{\sigma_{oc}^2 + \epsilon}}\,W[oc],"
        r"\quad b_{\mathrm{fused}}[oc] = \beta_{oc} - \frac{\gamma_{oc}\,\mu_{oc}}{\sqrt{\sigma_{oc}^2 + \epsilon}}$"
    )
    fig.text(0.5, 0.5, eq, ha="center", va="center", fontsize=13.5, color="#0f172a")
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Markdown Parser
# ---------------------------------------------------------------------------

def parse_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def is_table_sep(line: str) -> bool:
    cells = parse_table_row(line)
    if not cells:
        return False
    return all(bool(re.fullmatch(r":?-{3,}:?", c)) for c in cells)


def parse_alignments(sep_line: str) -> list[str]:
    aligns = []
    for c in parse_table_row(sep_line):
        if c.endswith(":") and not c.startswith(":"):
            aligns.append("right")
        elif c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        else:
            aligns.append("left")
    return aligns


def parse_markdown_blocks(md_text: str) -> list[dict]:
    lines = md_text.splitlines()
    blocks: list[dict] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        s = line.strip()

        if not s:
            i += 1
            continue

        if s == "---":
            blocks.append({"type": "hr"})
            i += 1
            continue

        # Heading
        m_h = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m_h:
            blocks.append({"type": "heading", "level": len(m_h.group(1)), "text": m_h.group(2).strip()})
            i += 1
            continue

        # Equation block $$...$$
        if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
            blocks.append({"type": "equation", "text": s[2:-2].strip()})
            i += 1
            continue

        # Image ![alt](path)
        m_img = re.match(r"^!\[(.*?)\]\((.*?)\)$", s)
        if m_img:
            blocks.append({"type": "image", "alt": m_img.group(1).strip(), "path": m_img.group(2).strip()})
            i += 1
            continue

        # Blockquote
        if s.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            blocks.append({"type": "callout", "text": " ".join(q_lines)})
            continue

        # Table
        if "|" in s and i + 1 < n and is_table_sep(lines[i + 1]):
            headers = parse_table_row(s)
            aligns = parse_alignments(lines[i + 1])
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(parse_table_row(lines[i]))
                i += 1
            blocks.append({"type": "table", "headers": headers, "aligns": aligns, "rows": rows})
            continue

        # Bullet / Numbered list
        m_ul = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        m_ol = re.match(r"^(\s*)(\d+)\.\s+(.*)$", line)
        if m_ul or m_ol:
            indent = len((m_ul or m_ol).group(1))
            ordered = bool(m_ol)
            num = m_ol.group(2) if m_ol else ""
            item_lines = [(m_ul.group(2) if m_ul else m_ol.group(3)).strip()]
            i += 1
            while i < n:
                nxt = lines[i].strip()
                if not nxt or nxt.startswith("#") or nxt.startswith("|") or nxt.startswith("$$") or nxt.startswith(">") or nxt.startswith("![") or nxt == "---":
                    break
                if re.match(r"^\s*[-*]\s+", lines[i]) or re.match(r"^\s*\d+\.\s+", lines[i]):
                    break
                item_lines.append(nxt)
                i += 1
            blocks.append({
                "type": "list_item",
                "ordered": ordered,
                "num": num,
                "indent": indent,
                "text": " ".join(item_lines),
            })
            continue

        # Paragraph (collect consecutive non-empty lines)
        para_lines = [s]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if not nxt or nxt == "---" or nxt.startswith("#") or nxt.startswith(">") or nxt.startswith("$$") or nxt.startswith("!["):
                break
            if "|" in nxt and i + 1 < n and is_table_sep(lines[i + 1]):
                break
            if re.match(r"^\s*[-*]\s+", lines[i]) or re.match(r"^\s*\d+\.\s+", lines[i]):
                break
            para_lines.append(nxt)
            i += 1
        # Preserve explicit Markdown line breaks (`  ` at end)
        joined = ""
        for idx, pl in enumerate(para_lines):
            if idx > 0:
                joined += "<br/>" if lines[i - len(para_lines) + idx - 1].endswith("  ") else " "
            joined += pl
        blocks.append({"type": "paragraph", "text": joined})

    return blocks


# Inline token parser: supports `code`, **bold**, *italic*, [label](url), bare https://..., <br/>
INLINE_RE = re.compile(
    r"(<br/>|`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]]+\]\([^)]+\)|https?://[^\s<>)]+)"
)


def preprocess_inline_md(text: str) -> str:
    return text.replace(r"$\rightarrow$", "→").replace(r"\*", "*")


def tokenize_inline(text: str) -> list[tuple[str, str, str]]:
    """Returns list of (kind, text, extra) where kind in {'text','br','code','bold','italic','link'}."""
    text = preprocess_inline_md(text)
    tokens: list[tuple[str, str, str]] = []
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            tokens.append(("text", text[pos:m.start()], ""))
        tok = m.group(0)
        if tok == "<br/>":
            tokens.append(("br", "", ""))
        elif tok.startswith("`") and tok.endswith("`"):
            tokens.append(("code", tok[1:-1], ""))
        elif tok.startswith("**") and tok.endswith("**"):
            tokens.append(("bold", tok[2:-2], ""))
        elif tok.startswith("*") and tok.endswith("*"):
            tokens.append(("italic", tok[1:-1], ""))
        elif tok.startswith("["):
            lm = re.match(r"^\[([^\]]+)\]\(([^)]+)\)$", tok)
            if lm:
                tokens.append(("link", lm.group(1), lm.group(2)))
            else:
                tokens.append(("text", tok, ""))
        else:
            tokens.append(("link", tok, tok))
        pos = m.end()
    if pos < len(text):
        tokens.append(("text", text[pos:], ""))
    return tokens


def md_to_rl_xml(text: str) -> str:
    """Convert markdown inline formatting safely to ReportLab XML (escaping <, >, & first)."""
    parts = []
    for kind, val, extra in tokenize_inline(text):
        if kind == "br":
            parts.append("<br/>")
        elif kind == "text":
            parts.append(html.escape(val, quote=False))
        elif kind == "code":
            parts.append(f'<font name="Courier" color="#0F172A">{html.escape(val, quote=False)}</font>')
        elif kind == "bold":
            # Support nested inline code inside bold
            inner = md_to_rl_xml(val)
            parts.append(f"<b>{inner}</b>")
        elif kind == "italic":
            inner = md_to_rl_xml(val)
            parts.append(f"<i>{inner}</i>")
        elif kind == "link":
            esc_label = html.escape(val, quote=False)
            if extra.startswith("http"):
                parts.append(f'<link href="{html.escape(extra, quote=True)}" color="#1D4ED8"><u>{esc_label}</u></link>')
            else:
                parts.append(f'<font name="Courier" color="#1D4ED8">{esc_label}</font>')
    return "".join(parts)


def strip_md_plain(text: str) -> str:
    return "".join(val for kind, val, _ in tokenize_inline(text) if kind != "br")


# ---------------------------------------------------------------------------
# PDF Generator (ReportLab)
# ---------------------------------------------------------------------------

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_chrome(num_pages)
            super().showPage()
        super().save()

    def draw_chrome(self, page_count: int):
        page_w, page_h = A4
        self.saveState()
        # Header
        self.setFont("Helvetica", 7.8)
        self.setFillColor(colors.HexColor("#64748B"))
        self.drawString(14 * mm, page_h - 10 * mm, "CIE 452: Advanced Computer Architecture — Assignment 1 Technical Report")
        self.drawRightString(page_w - 14 * mm, page_h - 10 * mm, "cuda-cnn-inference-engine (RTX 5050 sm_120)")
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(14 * mm, page_h - 12 * mm, page_w - 14 * mm, page_h - 12 * mm)

        # Footer
        self.line(14 * mm, 12 * mm, page_w - 14 * mm, 12 * mm)
        self.drawString(14 * mm, 8.2 * mm, "Zewail City of Science and Technology | Fall 2026")
        self.drawRightString(page_w - 14 * mm, 8.2 * mm, f"Page {self._pageNumber} of {page_count}")
        self.restoreState()


def compute_col_widths(headers: list[str], rows: list[list[str]], total_w: float, fsize: float = 7.4, pad_lr_pts: float = 4.0) -> list[float]:
    ncols = len(headers)
    char_w = fsize * 0.66
    min_widths = []
    pref_widths = []
    for c in range(ncols):
        col_texts = [strip_md_plain(headers[c])] + [strip_md_plain(r[c]) if c < len(r) else "" for r in rows]
        tokens = []
        for t in col_texts:
            tokens.extend(t.split())
        # Protect all data tokens and short header words from awkward mid-word wraps
        data_tokens = []
        for t in col_texts[1:]:
            data_tokens.extend(t.split())
        longest_data_tok = max((len(tok) for tok in data_tokens), default=3)
        longest_hdr_tok = max((len(tok) for tok in col_texts[0].split()), default=3)
        longest_tok = max(longest_data_tok, min(longest_hdr_tok, 12))
        tok_cap = 34 if ncols <= 7 else 14
        min_w = min(longest_tok, tok_cap) * char_w + 2.4 * pad_lr_pts
        max_len = max((len(t) for t in col_texts), default=4)
        pref_w = min(max_len, 46) * char_w + 2.4 * pad_lr_pts
        min_widths.append(max(min_w, 8.5 * mm if ncols >= 8 else 11.0 * mm))
        pref_widths.append(max(pref_w, min_widths[-1]))

    sum_min = sum(min_widths)
    if sum_min >= total_w:
        scale = total_w / sum_min
        return [w * scale for w in min_widths]

    extra_avail = total_w - sum_min
    extra_needed = [max(0.0, pw - mw) for pw, mw in zip(pref_widths, min_widths)]
    tot_extra = sum(extra_needed)
    if tot_extra <= 0:
        return [mw + extra_avail / ncols for mw in min_widths]
    return [mw + extra_avail * (en / tot_extra) for mw, en in zip(min_widths, extra_needed)]


def build_pdf(blocks: list[dict], eq_png: Path, out_pdf: Path) -> None:
    page_w, _ = A4
    margin_lr = 14 * mm
    usable_w = page_w - 2 * margin_lr

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=margin_lr,
        rightMargin=margin_lr,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="Technical Report — From-Scratch CNN Inference Engine in C++ & CUDA",
        author="CIE 452 Assignment 1",
    )

    base = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "TitleCustom", parent=base["Title"], fontName="Helvetica-Bold", fontSize=16.5,
        leading=20.5, textColor=colors.HexColor("#0F172A"), alignment=TA_LEFT, spaceAfter=6
    )
    s_h2 = ParagraphStyle(
        "H2Custom", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=12.5,
        leading=15.5, textColor=colors.HexColor("#1E3A5F"), spaceBefore=10, spaceAfter=4, keepWithNext=True
    )
    s_h3 = ParagraphStyle(
        "H3Custom", parent=base["Heading3"], fontName="Helvetica-Bold", fontSize=10.5,
        leading=13.5, textColor=colors.HexColor("#1E40AF"), spaceBefore=7, spaceAfter=3, keepWithNext=True
    )
    s_h4 = ParagraphStyle(
        "H4Custom", parent=base["Heading4"], fontName="Helvetica-Bold", fontSize=9.5,
        leading=12.5, textColor=colors.HexColor("#334155"), spaceBefore=5, spaceAfter=2, keepWithNext=True
    )
    s_body = ParagraphStyle(
        "BodyCustom", parent=base["Normal"], fontName="Helvetica", fontSize=9.2,
        leading=13.0, textColor=colors.HexColor("#1E293B"), spaceAfter=4
    )
    s_list = ParagraphStyle(
        "ListCustom", parent=s_body, leftIndent=12, firstLineIndent=-8, spaceAfter=2.5
    )
    s_list_sub = ParagraphStyle(
        "ListSubCustom", parent=s_body, leftIndent=24, firstLineIndent=-8, spaceAfter=2.5
    )
    s_callout = ParagraphStyle(
        "CalloutCustom", parent=s_body, fontSize=8.7, leading=12.0, textColor=colors.HexColor("#1E3A5F"), spaceAfter=0
    )
    s_caption = ParagraphStyle(
        "CaptionCustom", parent=s_body, fontName="Helvetica-Oblique", fontSize=8.2,
        leading=10.5, textColor=colors.HexColor("#475569"), alignment=TA_CENTER, spaceBefore=2, spaceAfter=6
    )

    story = []
    for blk in blocks:
        btype = blk["type"]
        if btype == "hr":
            story.append(Spacer(1, 2))
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#CBD5E1"), spaceAfter=6))
        elif btype == "heading":
            lvl = blk["level"]
            xml = md_to_rl_xml(blk["text"])
            if lvl == 1:
                story.append(Paragraph(xml, s_title))
            elif lvl == 2:
                story.append(Paragraph(xml, s_h2))
                story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#CBD5E1"), spaceAfter=4))
            elif lvl == 3:
                story.append(Paragraph(xml, s_h3))
            else:
                story.append(Paragraph(xml, s_h4))
        elif btype == "paragraph":
            story.append(Paragraph(md_to_rl_xml(blk["text"]), s_body))
        elif btype == "list_item":
            prefix = f"{blk['num']}. " if blk["ordered"] else "• "
            style = s_list_sub if blk["indent"] >= 2 else s_list
            story.append(Paragraph(prefix + md_to_rl_xml(blk["text"]), style))
        elif btype == "callout":
            p = Paragraph(md_to_rl_xml(blk["text"]), s_callout)
            tbl = Table([[p]], colWidths=[usable_w])
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#" + CALLOUT_BG_HEX)),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, colors.HexColor("#" + CALLOUT_BORDER_HEX)),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            story.append(Spacer(1, 3))
            story.append(tbl)
            story.append(Spacer(1, 5))
        elif btype == "equation":
            with PILImage.open(eq_png) as im:
                iw, ih = im.size
            disp_w = 135 * mm
            disp_h = disp_w * (ih / iw)
            story.append(Spacer(1, 2))
            story.append(RLImage(str(eq_png), width=disp_w, height=disp_h))
            story.append(Spacer(1, 4))
        elif btype == "image":
            img_path = ROOT / blk["path"]
            if img_path.exists():
                with PILImage.open(img_path) as im:
                    iw, ih = im.size
                disp_w = 174 * mm
                disp_h = disp_w * (ih / iw)
                max_h = 125 * mm
                if disp_h > max_h:
                    disp_h = max_h
                    disp_w = disp_h * (iw / ih)
                fig_el = RLImage(str(img_path), width=disp_w, height=disp_h)
                cap_el = Paragraph(f"Figure: {html.escape(blk['alt'], quote=False)}", s_caption)
                story.append(KeepTogether([Spacer(1, 3), fig_el, cap_el]))
        elif btype == "table":
            headers = blk["headers"]
            rows = blk["rows"]
            aligns = blk["aligns"]
            ncols = len(headers)
            wide = ncols >= 8
            fsize = 6.2 if wide else 7.4
            lead = 8.0 if wide else 9.6
            pad_lr = 2.4 if wide else 4.0
            pad_tb = 2.8 if wide else 3.8
            col_w = compute_col_widths(headers, rows, usable_w, fsize=fsize, pad_lr_pts=pad_lr)

            align_map = {"left": TA_LEFT, "right": TA_RIGHT, "center": TA_CENTER}
            hdr_styles = [
                ParagraphStyle(
                    f"TH_{i}", fontName="Helvetica-Bold", fontSize=fsize, leading=lead,
                    textColor=colors.white, alignment=align_map.get(aligns[i] if i < len(aligns) else "left", TA_LEFT)
                )
                for i in range(ncols)
            ]
            cell_styles = [
                ParagraphStyle(
                    f"TD_{i}", fontName="Helvetica", fontSize=fsize, leading=lead,
                    textColor=colors.HexColor("#0F172A"), alignment=align_map.get(aligns[i] if i < len(aligns) else "left", TA_LEFT)
                )
                for i in range(ncols)
            ]

            tdata = [[Paragraph(html.escape(strip_md_plain(h), quote=False), hdr_styles[c]) for c, h in enumerate(headers)]]
            for r in rows:
                trow = []
                for c in range(ncols):
                    txt = r[c] if c < len(r) else ""
                    trow.append(Paragraph(md_to_rl_xml(txt), cell_styles[c]))
                tdata.append(trow)

            tbl = Table(tdata, colWidths=col_w, repeatRows=1)
            tstyle = [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#" + NAVY_HEX)),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#" + BORDER_HEX)),
                ("LEFTPADDING", (0, 0), (-1, -1), pad_lr),
                ("RIGHTPADDING", (0, 0), (-1, -1), pad_lr),
                ("TOPPADDING", (0, 0), (-1, -1), pad_tb),
                ("BOTTOMPADDING", (0, 0), (-1, -1), pad_tb),
            ]
            for r_idx in range(1, len(tdata)):
                if r_idx % 2 == 0:
                    tstyle.append(("BACKGROUND", (0, r_idx), (-1, r_idx), colors.HexColor("#" + SLATE_BG_HEX)))
            tbl.setStyle(TableStyle(tstyle))
            story.append(Spacer(1, 3))
            story.append(tbl)
            story.append(Spacer(1, 6))

    doc.build(story, canvasmaker=NumberedCanvas)


# ---------------------------------------------------------------------------
# DOCX Generator (python-docx)
# ---------------------------------------------------------------------------

def set_cell_shading(cell, fill_hex: str) -> None:
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shd)


def set_cell_margins(cell, top=60, bottom=60, left=80, right=80) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for name, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{name}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, border_hex: str) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_inline_runs(p, text: str, base_size_pt: float, base_color: RGBColor, force_bold: bool = False, force_italic: bool = False):
    for kind, val, _ in tokenize_inline(text):
        if kind == "br":
            p.add_run().add_break()
        elif kind == "text":
            r = p.add_run(val)
            r.font.name = "Calibri"
            r.font.size = Pt(base_size_pt)
            r.font.color.rgb = base_color
            r.bold = force_bold
            r.italic = force_italic
        elif kind == "code":
            r = p.add_run(val)
            r.font.name = "Consolas"
            r.font.size = Pt(max(base_size_pt - 0.5, 6.5))
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
            r.bold = force_bold
            r.italic = force_italic
        elif kind == "bold":
            add_inline_runs(p, val, base_size_pt, base_color, force_bold=True, force_italic=force_italic)
        elif kind == "italic":
            add_inline_runs(p, val, base_size_pt, base_color, force_bold=force_bold, force_italic=True)
        elif kind == "link":
            r = p.add_run(val)
            r.font.name = "Calibri" if val.startswith("http") else "Consolas"
            r.font.size = Pt(base_size_pt)
            r.font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)
            r.underline = True
            r.bold = force_bold
            r.italic = force_italic


def add_page_number_field(run) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def build_docx(blocks: list[dict], eq_png: Path, out_docx: Path) -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.65)
    sec.bottom_margin = Inches(0.65)
    sec.left_margin = Inches(0.6)
    sec.right_margin = Inches(0.6)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # Header & Footer
    hdr_p = sec.header.paragraphs[0]
    hdr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hdr_p.add_run("CIE 452: Advanced Computer Architecture — Assignment 1 Technical Report")
    hr.font.name = "Calibri"
    hr.font.size = Pt(8)
    hr.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    ftr_p = sec.footer.paragraphs[0]
    ftr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fr1 = ftr_p.add_run("cuda-cnn-inference-engine (RTX 5050 sm_120)   |   Page ")
    fr1.font.name = "Calibri"
    fr1.font.size = Pt(8)
    fr1.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
    fr_pg = ftr_p.add_run()
    fr_pg.font.name = "Calibri"
    fr_pg.font.size = Pt(8)
    fr_pg.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
    add_page_number_field(fr_pg)

    dark_slate = RGBColor(0x1E, 0x29, 0x3B)
    navy_rgb = RGBColor(0x1E, 0x3A, 0x5F)
    blue_rgb = RGBColor(0x1E, 0x40, 0xAF)

    for blk in blocks:
        btype = blk["type"]
        if btype == "hr":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(4)
            pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="1" w:color="CBD5E1"/></w:pBdr>')
            p._p.get_or_add_pPr().append(pBdr)
        elif btype == "heading":
            lvl = blk["level"]
            if lvl == 1:
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(6)
                p.paragraph_format.keep_with_next = True
                add_inline_runs(p, blk["text"], 17.5, RGBColor(0x0F, 0x17, 0x2A), force_bold=True)
            elif lvl == 2:
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(11)
                p.paragraph_format.space_after = Pt(4)
                p.paragraph_format.keep_with_next = True
                add_inline_runs(p, blk["text"], 13.0, navy_rgb, force_bold=True)
                pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="2" w:color="CBD5E1"/></w:pBdr>')
                p._p.get_or_add_pPr().append(pBdr)
            elif lvl == 3:
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(8)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.keep_with_next = True
                add_inline_runs(p, blk["text"], 11.0, blue_rgb, force_bold=True)
            else:
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(5)
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.keep_with_next = True
                add_inline_runs(p, blk["text"], 10.0, RGBColor(0x33, 0x41, 0x55), force_bold=True)
        elif btype == "paragraph":
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(4)
            add_inline_runs(p, blk["text"], 10.0, dark_slate)
        elif btype == "list_item":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.45 if blk["indent"] >= 2 else 0.25)
            p.paragraph_format.first_line_indent = Inches(-0.15)
            p.paragraph_format.space_after = Pt(2.5)
            prefix = f"{blk['num']}. " if blk["ordered"] else "• "
            r = p.add_run(prefix)
            r.font.name = "Calibri"
            r.font.size = Pt(10.0)
            r.font.color.rgb = dark_slate
            add_inline_runs(p, blk["text"], 10.0, dark_slate)
        elif btype == "callout":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.12)
            p.paragraph_format.right_indent = Inches(0.12)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{CALLOUT_BG_HEX}"/>')
            pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:left w:val="single" w:sz="18" w:space="8" w:color="{CALLOUT_BORDER_HEX}"/></w:pBdr>')
            p._p.get_or_add_pPr().append(shd)
            p._p.get_or_add_pPr().append(pBdr)
            add_inline_runs(p, blk["text"], 9.3, navy_rgb)
        elif btype == "equation":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(5)
            p.add_run().add_picture(str(eq_png), width=Inches(5.3))
        elif btype == "image":
            img_path = ROOT / blk["path"]
            if img_path.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.keep_with_next = True
                p_img.paragraph_format.space_before = Pt(4)
                p_img.paragraph_format.space_after = Pt(2)
                p_img.add_run().add_picture(str(img_path), width=Inches(6.9))

                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_after = Pt(6)
                rc = p_cap.add_run(f"Figure: {blk['alt']}")
                rc.italic = True
                rc.font.name = "Calibri"
                rc.font.size = Pt(8.5)
                rc.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
        elif btype == "table":
            headers = blk["headers"]
            rows = blk["rows"]
            aligns = blk["aligns"]
            ncols = len(headers)
            wide = ncols >= 8
            fsize = 7.5 if wide else 8.5

            tbl = doc.add_table(rows=1 + len(rows), cols=ncols)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.autofit = True
            set_table_borders(tbl, BORDER_HEX)

            col_widths_pts = compute_col_widths(headers, rows, 7.3 * 72.0, fsize=fsize, pad_lr_pts=4.0)

            # Header row
            hdr_row = tbl.rows[0]
            trPr = hdr_row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:tblHeader"))
            trPr.append(OxmlElement("w:cantSplit"))

            align_map = {
                "left": WD_ALIGN_PARAGRAPH.LEFT,
                "right": WD_ALIGN_PARAGRAPH.RIGHT,
                "center": WD_ALIGN_PARAGRAPH.CENTER,
            }
            for c in range(ncols):
                cell = hdr_row.cells[c]
                cell.width = Pt(col_widths_pts[c])
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_shading(cell, NAVY_HEX)
                set_cell_margins(cell, top=55, bottom=55, left=55 if wide else 80, right=55 if wide else 80)
                p = cell.paragraphs[0]
                p.alignment = align_map.get(aligns[c] if c < len(aligns) else "left", WD_ALIGN_PARAGRAPH.LEFT)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                r = p.add_run(strip_md_plain(headers[c]))
                r.bold = True
                r.font.name = "Calibri"
                r.font.size = Pt(fsize)
                r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

            for r_idx, row_data in enumerate(rows):
                row_obj = tbl.rows[r_idx + 1]
                row_obj._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
                for c in range(ncols):
                    cell = row_obj.cells[c]
                    cell.width = Pt(col_widths_pts[c])
                    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                    if (r_idx + 1) % 2 == 0:
                        set_cell_shading(cell, SLATE_BG_HEX)
                    set_cell_margins(cell, top=45, bottom=45, left=55 if wide else 80, right=55 if wide else 80)
                    p = cell.paragraphs[0]
                    p.alignment = align_map.get(aligns[c] if c < len(aligns) else "left", WD_ALIGN_PARAGRAPH.LEFT)
                    p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.space_after = Pt(0)
                    txt = row_data[c] if c < len(row_data) else ""
                    add_inline_runs(p, txt, fsize, RGBColor(0x0F, 0x17, 0x2A))

            sp = doc.add_paragraph()
            sp.paragraph_format.space_before = Pt(0)
            sp.paragraph_format.space_after = Pt(4)

    doc.save(str(out_docx))


def main() -> None:
    md_text = REPORT_MD.read_text(encoding="utf-8")
    blocks = parse_markdown_blocks(md_text)
    eq_png = render_fusion_equation(EQ_PNG)
    build_pdf(blocks, eq_png, REPORT_PDF)
    build_docx(blocks, eq_png, REPORT_DOCX)
    print(f"Generated {REPORT_PDF} ({REPORT_PDF.stat().st_size} bytes)")
    print(f"Generated {REPORT_DOCX} ({REPORT_DOCX.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

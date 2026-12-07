#!/usr/bin/env python3
"""Convert partner-pack Markdown documents (with tables and PNG plots) to clean A4 PDFs via ReportLab."""
from pathlib import Path
import re
import sys

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
pdfmetrics.registerFont(TTFont("DejaVu", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Mono", str(FONT_DIR / "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily(
    "DejaVu",
    normal="DejaVu",
    bold="DejaVu-Bold",
    italic="DejaVu-Oblique",
    boldItalic="DejaVu-Bold",
)


def fmt_inline(text: str, is_header: bool = False) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # Simplify LaTeX inline formulas for clean ReportLab rendering
    def clean_math(m):
        s = m.group(1)
        subs = [
            (r"\mathrm{d}", "d"),
            (r"\text{oc}", "oc"),
            (r"\text{min}", "min"),
            (r"\text{max}", "max"),
            (r"\text{ J}", " J"),
            (r"\text{ kg}", " kg"),
            (r"\text{m}^2", "m²"),
            (r"\text{SOC}", "SOC"),
            (r"\times", "×"),
            (r"\cdot", "·"),
            (r"\tau_1", "τ₁"),
            (r"R_0", "R₀"),
            (r"R_1", "R₁"),
            (r"T_0", "T₀"),
            (r"O_2", "O₂"),
            (r"E_a", "Eₐ"),
            (r"c_p", "cₚ"),
            (r"I^2", "I²"),
            (r"^{-7}", "⁻⁷"),
            (r"^{-13}", "⁻¹³"),
            (r"_{\text{ref}}", "_ref"),
            (r"_{x,y,z}", "_xyz"),
            (r"_{R1}", "_R1"),
            (r"_{oc}", "_oc"),
            (r"_{min}", "_min"),
            (r"_{max}", "_max"),
            (r"_{0}", "₀"),
            (r"\\,", " "),
        ]
        for a, b in subs:
            s = s.replace(a, b)
        s = s.replace("{", "").replace("}", "").replace("\\", "")
        return f"<i>{s}</i>"

    text = re.sub(r"\$([^$]+)\$", clean_math, text)
    # Bold **...**
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    # Italic *...*
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)
    # Inline code `...`
    code_color = "#ffffff" if is_header else "#0f172a"
    text = re.sub(r"`([^`]+)`", rf'<font name="DejaVu-Mono" size="8.5" color="{code_color}">\1</font>', text)
    # Markdown links [label](url)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text


def build_styles():
    base = getSampleStyleSheet()
    return {
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName="DejaVu-Bold", fontSize=17, leading=22,
            textColor=colors.HexColor("#0f172a"), spaceBefore=4, spaceAfter=10,
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="DejaVu-Bold", fontSize=12.5, leading=16,
            textColor=colors.HexColor("#0f766e"), spaceBefore=12, spaceAfter=5, keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "H3", parent=base["Heading3"], fontName="DejaVu-Bold", fontSize=10.5, leading=14,
            textColor=colors.HexColor("#1e293b"), spaceBefore=8, spaceAfter=4, keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body", parent=base["BodyText"], fontName="DejaVu", fontSize=9.3, leading=13.5,
            textColor=colors.HexColor("#1e293b"), spaceBefore=2, spaceAfter=5, alignment=TA_LEFT,
        ),
        "bullet": ParagraphStyle(
            "Bullet", parent=base["BodyText"], fontName="DejaVu", fontSize=9.1, leading=13.0,
            textColor=colors.HexColor("#1e293b"), leftIndent=12, firstLineIndent=0, spaceBefore=1, spaceAfter=3,
        ),
        "subbullet": ParagraphStyle(
            "SubBullet", parent=base["BodyText"], fontName="DejaVu", fontSize=8.9, leading=12.5,
            textColor=colors.HexColor("#334155"), leftIndent=24, firstLineIndent=0, spaceBefore=1, spaceAfter=2,
        ),
        "cell": ParagraphStyle(
            "Cell", parent=base["BodyText"], fontName="DejaVu", fontSize=8.1, leading=10.8,
            textColor=colors.HexColor("#1e293b"),
        ),
        "cell_hdr": ParagraphStyle(
            "CellHdr", parent=base["BodyText"], fontName="DejaVu-Bold", fontSize=8.2, leading=11.0,
            textColor=colors.white,
        ),
        "quote": ParagraphStyle(
            "Quote", parent=base["BodyText"], fontName="DejaVu", fontSize=8.7, leading=12.5,
            textColor=colors.HexColor("#334155"), leftIndent=6, rightIndent=6,
        ),
        "caption": ParagraphStyle(
            "Caption", parent=base["BodyText"], fontName="DejaVu-Oblique", fontSize=8.2, leading=11,
            textColor=colors.HexColor("#475569"), spaceBefore=2, spaceAfter=8,
        ),
    }


def make_table(rows, styles, usable_w):
    ncols = len(rows[0])
    # Estimate column weights from plain text length
    weights = [0.0] * ncols
    for r_idx, row in enumerate(rows):
        for c_idx, cell in enumerate(row):
            plain = re.sub(r"[`*_$]", "", cell)
            weights[c_idx] = max(weights[c_idx], min(48, len(plain) + (4 if r_idx == 0 else 0)))
    total = sum(weights) or 1.0
    col_widths = [max(20 * mm, usable_w * w / total) for w in weights]
    scale = usable_w / sum(col_widths)
    col_widths = [w * scale for w in col_widths]

    data = []
    for r_idx, row in enumerate(rows):
        st = styles["cell_hdr"] if r_idx == 0 else styles["cell"]
        data.append([Paragraph(fmt_inline(c.strip(), is_header=(r_idx == 0)), st) for c in row])

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    return tbl


def render_pdf(md_path: Path, pdf_path: Path):
    styles = build_styles()
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=md_path.stem,
    )
    usable_w = A4[0] - 32 * mm
    lines = md_path.read_text(encoding="utf-8").splitlines()
    story = []
    i = 0
    title_text = md_path.stem

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            story.append(Spacer(1, 3))
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#cbd5e1"), spaceBefore=2, spaceAfter=6))
            i += 1
            continue

        if stripped.startswith("# "):
            title_text = stripped[2:].strip()
            story.append(Paragraph(fmt_inline(title_text), styles["h1"]))
            story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#0f766e"), spaceBefore=0, spaceAfter=8))
            i += 1
            continue

        if stripped.startswith("## "):
            story.append(Paragraph(fmt_inline(stripped[3:].strip()), styles["h2"]))
            i += 1
            continue

        if stripped.startswith("### "):
            story.append(Paragraph(fmt_inline(stripped[4:].strip()), styles["h3"]))
            i += 1
            continue

        # Image ![alt](path)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            alt, rel = m_img.group(1), m_img.group(2)
            img_file = (md_path.parent / rel).resolve()
            if img_file.is_file():
                with PILImage.open(img_file) as im:
                    iw, ih = im.size
                target_w = usable_w
                target_h = target_w * ih / iw
                max_h = 128 * mm
                if target_h > max_h:
                    target_h = max_h
                    target_w = target_h * iw / ih
                flow = [
                    Spacer(1, 3),
                    Image(str(img_file), width=target_w, height=target_h),
                    Paragraph(fmt_inline(alt), styles["caption"]),
                ]
                story.append(KeepTogether(flow))
            i += 1
            continue

        # Table
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            rows = []
            header = [c.strip() for c in stripped.strip("|").split("|")]
            rows.append(header)
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if len(row) == len(header):
                    rows.append(row)
                i += 1
            story.append(Spacer(1, 3))
            story.append(make_table(rows, styles, usable_w))
            story.append(Spacer(1, 6))
            continue

        # Blockquote
        if stripped.startswith("> "):
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith("> "):
                q_lines.append(lines[i].strip()[2:])
                i += 1
            q_tbl = Table(
                [[Paragraph(fmt_inline(" ".join(q_lines)), styles["quote"])]],
                colWidths=[usable_w],
            )
            q_tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fefce8")),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, colors.HexColor("#d97706")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]))
            story.append(Spacer(1, 3))
            story.append(q_tbl)
            story.append(Spacer(1, 6))
            continue

        # Bullet / numbered list
        if re.match(r"^(\s*)([-*]|\d+\.)\s+", line):
            m_b = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
            indent = len(m_b.group(1))
            marker = m_b.group(2)
            text = m_b.group(3)
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"^(\s*)([-*]|\d+\.)\s+", lines[i]) and not lines[i].strip().startswith(("#", "|", ">", "![", "---")):
                text += " " + lines[i].strip()
                i += 1
            prefix = "• " if marker in ("-", "*") else f"{marker} "
            st = styles["subbullet"] if indent >= 2 else styles["bullet"]
            story.append(Paragraph(prefix + fmt_inline(text), st))
            continue

        # Paragraph
        p_lines = [stripped]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith(("#", "|", ">", "![", "---")) and not re.match(r"^(\s*)([-*]|\d+\.)\s+", lines[i]):
            p_lines.append(lines[i].strip())
            i += 1
        story.append(Paragraph(fmt_inline(" ".join(p_lines)), styles["body"]))

    def footer(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont("DejaVu", 7.5)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(16 * mm, 9 * mm, f"BatterySim Technical Documentation — {title_text}")
        canvas.drawRightString(A4[0] - 16 * mm, 9 * mm, f"Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Built {pdf_path} ({pdf_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    targets = [Path(p) for p in sys.argv[1:]] if len(sys.argv) > 1 else sorted(Path("docs/partner-pack").glob("*.en.md"))
    for md in targets:
        render_pdf(md, md.with_suffix(".pdf"))

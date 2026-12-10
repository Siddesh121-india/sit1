#!/usr/bin/env python3
"""
ABL-II project report generator — SignVision (ISL detection).

Builds Project_Report/ABL_II_Project_Report_Siddesh_VM.docx from the ACTUAL
project in ../isl-sign-vision (metrics.json / model.json are read live; the
confusion matrix and training curves in assets/experimental_data.json come
from assets/replication_curves.py run on the project's own landmarks cache).

Usage:
    pip install python-docx matplotlib
    python generate_report.py            # pass 1: TOC page numbers show "–"
    soffice --headless --convert-to pdf ABL_II_Project_Report_Siddesh_VM.docx
    python detect_toc_pages.py           # writes toc_pages.json (optional)
    python generate_report.py            # pass 2: real TOC page numbers
    soffice --headless --convert-to pdf ABL_II_Project_Report_Siddesh_VM.docx
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.dirname(HERE)                       # /workspace/app
PROJECT = os.path.join(WORKSPACE, "isl-sign-vision")
ASSETS = os.path.join(HERE, "assets")
OUT = os.path.join(HERE, "ABL_II_Project_Report_Siddesh_VM.docx")
TITLE = ("SignVision: Indian Sign Language Detection Using MediaPipe "
         "Hand Landmarks and a Neural Network")

METRICS = json.load(open(os.path.join(PROJECT, "metrics.json")))
META = METRICS["meta"]
EXP = json.load(open(os.path.join(ASSETS, "experimental_data.json")))
LABELS = list(META["perClassRecall"].keys())
TOC_PAGES = {}
_toc_file = os.path.join(HERE, "toc_pages.json")
if os.path.exists(_toc_file):
    TOC_PAGES = json.load(open(_toc_file))

# ----------------------------------------------------------------------
# Diagrams (matplotlib) — generated from the implemented architecture only
# ----------------------------------------------------------------------
def _box(ax, x, y, w, h, text, fc="#eef3ff", ec="#3355aa", fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", color="#14213d")

def _arrow(ax, x1, y1, x2, y2, label=""):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, color="#333333", lw=1.3))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.07, label, ha="center", fontsize=8.5,
                color="#333333", style="italic")

def _canvas(w=10, h=5.2):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.2); ax.axis("off")
    return fig, ax

def _save(fig, name):
    p = os.path.join(ASSETS, name)
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p

def diagram_system():
    fig, ax = _canvas(10, 5.4)
    ax.text(5, 5.05, "System Architecture — SignVision (all inference in the browser)",
            ha="center", fontsize=12, weight="bold")
    _box(ax, 0.2, 3.4, 2.7, 1.1, "User input\n• Live webcam video\n• Uploaded photo", "#fff4e0", "#b26a00", 9.5)
    _box(ax, 3.6, 3.4, 2.8, 1.1, "MediaPipe HandLandmarker\n21 landmarks × ≤2 hands\n(hand_landmarker.task)", "#eef3ff", "#3355aa", 9.5)
    _box(ax, 7.1, 3.4, 2.7, 1.1, "Feature vector (127)\nwrist-centred, size-\nnormalised landmarks", "#eaf7ee", "#1e7a3c", 9.5)
    _arrow(ax, 2.9, 3.95, 3.6, 3.95); _arrow(ax, 6.4, 3.95, 7.1, 3.95)
    _box(ax, 7.1, 1.7, 2.7, 1.1, "MLP neural network\n127 → 256 → 128 → 35\n(weights: model.json)", "#eef3ff", "#3355aa", 9.5)
    _arrow(ax, 8.45, 3.4, 8.45, 2.8)
    _box(ax, 3.6, 1.7, 2.8, 1.1, "Prediction + confidence\ntemporal voting (live)\ntop-3 matches", "#fff4e0", "#b26a00", 9.5)
    _arrow(ax, 7.1, 2.25, 6.4, 2.25)
    _box(ax, 0.2, 1.7, 2.7, 1.1, "Sentence builder\nappend · space · delete\ntext-to-speech (en-IN)", "#eaf7ee", "#1e7a3c", 9.5)
    _arrow(ax, 3.6, 2.25, 2.9, 2.25)
    _box(ax, 3.6, 0.25, 2.8, 0.9, "Static file server only — no backend,\nno data leaves the device", "#f3f3f3", "#666666", 9)
    _arrow(ax, 5.0, 1.7, 5.0, 1.15)
    return _save(fig, "fig_system_architecture.png")

def diagram_training_workflow():
    fig, ax = _canvas(10, 5.4)
    ax.text(5, 5.05, "Offline Training Workflow (train/extract.py → train/train.py)",
            ha="center", fontsize=12, weight="bold")
    steps = [("ISL dataset\n42,745 images · 35 classes", "#fff4e0", "#b26a00"),
             ("MediaPipe landmark\nextraction (99.1% found)", "#eef3ff", "#3355aa"),
             ("127-D feature vectors\nlandmarks.npz cache", "#eaf7ee", "#1e7a3c"),
             ("Stratified 80/20 split\n33,891 train / 8,473 test", "#eef3ff", "#3355aa"),
             ("Augmentation ×6\nrotate · scale · jitter · mirror", "#fff4e0", "#b26a00"),
             ("MLP training (70 epochs)\n203,346 rows · Adam", "#eef3ff", "#3355aa"),
             ("Export model.json\n+ held-out evaluation", "#eaf7ee", "#1e7a3c")]
    w = 9.4 / 4
    for i, (t, fc, ec) in enumerate(steps):
        r, c = divmod(i, 4)
        x = 0.3 + c * (w + 0.12); y = 3.5 - r * 1.65
        _box(ax, x, y, w, 1.05, t, fc, ec, 9)
        if i < 6:
            if c < 3:
                _arrow(ax, x + w, y + 0.52, x + w + 0.12, y + 0.52)
            else:
                _arrow(ax, x + w / 2, y, x + w / 2 + (w + 0.12) * 0, y - 0.6)
                _arrow(ax, x + w / 2, y - 0.6, 0.3 + w / 2, y - 0.6)
    ax.text(5, 0.12, "Test fold is never trained on or augmented (seed 42).", ha="center",
            fontsize=9.5, style="italic", color="#444444")
    return _save(fig, "fig_training_workflow.png")

def diagram_preprocessing():
    fig, ax = _canvas(10, 4.6)
    ax.text(5, 4.45, "Data Preprocessing Pipeline (identical in Python training and browser inference)",
            ha="center", fontsize=11.5, weight="bold")
    _box(ax, 0.15, 2.6, 2.15, 1.15, "Image / video\nframe", "#fff4e0", "#b26a00", 9.5)
    _box(ax, 2.75, 2.6, 2.5, 1.15, "MediaPipe finds ≤2 hands\n21 landmarks (x, y, z) each", "#eef3ff", "#3355aa", 9.5)
    _box(ax, 5.7, 2.6, 2.0, 1.15, "Sort hands by\nwrist x-coordinate", "#eaf7ee", "#1e7a3c", 9.5)
    _box(ax, 8.1, 2.6, 1.75, 1.15, "Centre on wrist,\nscale by hand size", "#eaf7ee", "#1e7a3c", 9.5)
    _arrow(ax, 2.3, 3.17, 2.75, 3.17); _arrow(ax, 5.25, 3.17, 5.7, 3.17); _arrow(ax, 7.7, 3.17, 8.1, 3.17)
    _box(ax, 5.7, 1.05, 4.15, 1.0, "Flatten → 63 values/hand + 2nd-hand flag  =  127-D vector", "#eef3ff", "#3355aa", 10, bold=True)
    _arrow(ax, 8.97, 2.6, 8.97, 2.05)
    _box(ax, 0.15, 1.05, 4.9, 1.0, "No hand detected → all-zero vector (dropped in training;\n“no hand” guidance shown in the app)", "#f3f3f3", "#666666", 9.5)
    _arrow(ax, 5.7, 1.55, 5.05, 1.55)
    ax.text(5, 0.35, "Background, skin tone, clothing and camera distance are discarded at this stage.",
            ha="center", fontsize=9.5, style="italic", color="#444444")
    return _save(fig, "fig_preprocessing.png")

def diagram_model():
    fig, ax = _canvas(10, 5.0)
    ax.text(5, 4.85, "Model Architecture — Multilayer Perceptron (127 → 256 → 128 → 35)",
            ha="center", fontsize=12, weight="bold")
    import random
    rng = random.Random(42)
    layers = [(1.2, 7, "Input\n127", "#eaf7ee"), (3.9, 9, "Hidden 1\n256 · ReLU", "#eef3ff"),
              (6.6, 7, "Hidden 2\n128 · ReLU", "#eef3ff"), (9.0, 5, "Output\n35 · softmax", "#fff4e0")]
    ys = {}
    for x, n, lab, fc in layers:
        y0 = 2.45 - n * 0.17
        ys[x] = [y0 + i * 0.34 for i in range(n)]
        for yy in ys[x]:
            ax.add_patch(plt.Circle((x, yy), 0.11, fc=fc, ec="#3355aa", lw=1.2))
        ax.text(x, y0 - 0.45, lab, ha="center", fontsize=10, weight="bold")
    xs = [l[0] for l in layers]
    for a, b in zip(xs[:-1], xs[1:]):
        for ya in ys[a][::2]:
            for yb in ys[b][::2]:
                ax.plot([a + 0.11, b - 0.11], [ya, yb], color="#9db4e8", lw=0.35, zorder=-1)
    ax.text(5, 0.5, "Parameters ≈ 70,000 weights · exported as plain JSON matrices (model.json)",
            ha="center", fontsize=10, style="italic", color="#444444")
    return _save(fig, "fig_model_architecture.png")

def diagram_inference():
    fig, ax = _canvas(10, 5.4)
    ax.text(5, 5.05, "Inference Workflow in the Web Application", ha="center", fontsize=12, weight="bold")
    _box(ax, 3.4, 4.05, 3.2, 0.75, "Start: model.json + MediaPipe loaded", "#f3f3f3", "#666666", 9.5)
    _box(ax, 0.3, 2.95, 3.0, 1.0, "LIVE: webcam frame\nfresh detection per frame", "#fff4e0", "#b26a00", 9.5)
    _box(ax, 3.65, 2.95, 3.0, 1.0, "UPLOAD: photo / drag-drop / paste\n(tap a chart symbol to zoom-crop)", "#eef3ff", "#3355aa", 9.5)
    _box(ax, 7.0, 2.95, 2.7, 1.0, "Landmarks → 127-D vector\nMLP forward pass in JS", "#eaf7ee", "#1e7a3c", 9.5)
    _arrow(ax, 4.2, 4.05, 1.8, 3.95); _arrow(ax, 5.5, 4.05, 5.1, 3.95); _arrow(ax, 6.65, 3.45, 7.0, 3.45)
    _box(ax, 3.65, 1.55, 3.0, 1.0, "Confidence ≥ 60%?\nTop-3 + confidence bar shown", "#f3f3f3", "#666666", 9.5)
    _arrow(ax, 8.35, 2.95, 6.65, 2.35)
    _box(ax, 0.3, 0.5, 3.0, 1.0, "No / low: guidance message\n(hand closer, palm to camera)", "#fff4e0", "#b26a00", 9.5)
    _box(ax, 7.0, 0.5, 2.7, 1.0, "Live only: same letter in\n12 frames → lock into sentence", "#eaf7ee", "#1e7a3c", 9.5)
    _arrow(ax, 5.1, 1.55, 1.8, 1.5); _arrow(ax, 6.65, 1.9, 7.6, 1.5)
    _box(ax, 3.65, 0.5, 3.0, 1.0, "Speak sentence (TTS)\nSpace / ⌫ / Clear", "#eef3ff", "#3355aa", 9.5)
    _arrow(ax, 7.0, 1.0, 6.65, 1.0)
    return _save(fig, "fig_inference.png")

def chart_curves():
    cu = EXP["curves"]; ep = cu["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].plot(ep, cu["train_acc"], label="Training accuracy", lw=2)
    axes[0].plot(ep, cu["val_acc"], label="Validation (test) accuracy", lw=2)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.85, 1.005); axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=9)
    axes[0].set_title("Accuracy vs. Epoch", fontsize=11, weight="bold")
    axes[1].plot(ep, cu["train_loss"], label="Training loss", lw=2)
    axes[1].plot(ep, cu["val_loss"], label="Validation (test) loss", lw=2)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Log-loss")
    axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=9)
    axes[1].set_title("Loss vs. Epoch", fontsize=11, weight="bold")
    fig.tight_layout()
    return _save(fig, "fig_training_curves.png")

def chart_confusion():
    cm = EXP["confusion"]["cm"]; labs = EXP["confusion"]["labels"]
    fig, ax = plt.subplots(figsize=(10, 8.2))
    im = ax.imshow(np_arr(cm), cmap="Blues", vmin=0, vmax=max(max(r) for r in cm))
    ax.set_xticks(range(35)); ax.set_xticklabels(labs, fontsize=7, rotation=90)
    ax.set_yticks(range(35)); ax.set_yticklabels(labs, fontsize=7)
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix — Held-out Test Set (n = 8,473)", fontsize=12, weight="bold")
    for i in range(35):
        for j in range(35):
            if cm[i][j] and (i == j or cm[i][j] > 250):
                ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=5.5,
                        color="white" if cm[i][j] > 120 else "#14213d")
            elif cm[i][j]:
                ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=7,
                        color="#b00020", weight="bold")
    fig.tight_layout()
    return _save(fig, "fig_confusion_matrix.png")

def np_arr(x):
    import numpy as _np
    return _np.array(x, dtype=float)

def chart_comparison():
    vals = [META["testAccuracy"] * 100, META["mirroredTestAccuracy"] * 100,
            META["robustnessAugTestAccuracy"] * 100, 99.3037]
    labs = ["Clean\ntest", "Mirrored\n(other hand)", "Augmented\n±25° rotation", "Augmented\n±35° rotation"]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    bars = ax.bar(labs, vals, color=["#3355aa", "#1e7a3c", "#b26a00", "#8a3324"])
    ax.set_ylim(98.5, 100.05); ax.set_ylabel("Accuracy (%)")
    ax.set_title("Robustness of the Shipped Model on the Held-out Test Set", fontsize=11.5, weight="bold")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}%", ha="center", fontsize=10, weight="bold")
    fig.tight_layout()
    return _save(fig, "fig_comparison.png")

def build_diagrams():
    return {
        "system": diagram_system(), "training": diagram_training_workflow(),
        "preprocessing": diagram_preprocessing(), "model": diagram_model(),
        "inference": diagram_inference(), "curves": chart_curves(),
        "confusion": chart_confusion(), "comparison": chart_comparison(),
    }

# ----------------------------------------------------------------------
# DOCX helpers
# ----------------------------------------------------------------------
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

FIGS = {}          # key -> (path, caption_label) filled in main()
TABLE_NO = {}      # chapter -> counter

def _set_run(r, size=12, bold=False, italic=False, caps=False):
    r.font.name = "Times New Roman"
    r.font.size = Pt(size); r.bold = bold; r.italic = italic
    r.font.all_caps = caps
    rPr = r._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts"); rPr.append(rFonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs"):
        rFonts.set(qn(a), "Times New Roman")

def para(doc, text="", size=12, bold=False, italic=False, align="justify",
         caps=False, space_after=6, space_before=0):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.alignment = {
        "justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER,
        "left": WD_ALIGN_PARAGRAPH.LEFT, "right": WD_ALIGN_PARAGRAPH.RIGHT}[align]
    if text:
        _set_run(p.add_run(text), size, bold, italic, caps)
    return p

def rich(doc, parts, align="justify", space_after=6, left_indent=None):
    """parts: list of (text, dict overrides) for mixed-format paragraphs."""
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.alignment = {
        "justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER,
        "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
    if left_indent is not None:
        p.paragraph_format.left_indent = Inches(left_indent)
    for text, kw in parts:
        _set_run(p.add_run(text), **kw)
    return p

def bullet(doc, text, bold_prefix=None, size=12):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix:
        _set_run(p.add_run(bold_prefix), size, True)
    _set_run(p.add_run(text), size)
    return p

def chapter(doc, number, title):
    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_after = Pt(14)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _set_run(p.add_run(f"CHAPTER {number}"), 16, True)
    p2 = doc.add_paragraph()
    p2.paragraph_format.space_after = Pt(10)
    _set_run(p2.add_run(title.upper()), 16, True)
    return p

def heading(doc, num, text, level=2):
    size = 14 if level == 2 else 12
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    _set_run(p.add_run(f"{num}  {text}"), size, True)
    return p

def table_caption(doc, chapter_no, text):
    n = TABLE_NO.get(chapter_no, 0) + 1
    TABLE_NO[chapter_no] = n
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10); p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    _set_run(p.add_run(f"Table {chapter_no}.{n}: {text}"), 11, True)
    return f"{chapter_no}.{n}"

def figure(doc, key, chapter_no, text, width=5.7):
    path, _ = FIGS[key]
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Inches(width))
    cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(10)
    label = f"Figure {chapter_no}.{FIG_COUNT.get(chapter_no, 0) + 1}: {text}"
    FIG_COUNT[chapter_no] = FIG_COUNT.get(chapter_no, 0) + 1
    _set_run(cap.add_run(label), 11, False, True)
    return label

FIG_COUNT = {}

def add_table(doc, headers, rows, col_widths=None, font=10.5, header_bold=True):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    if col_widths:
        for i, w in enumerate(col_widths):
            t.columns[i].width = Inches(w)
    for i, htxt in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.15
        _set_run(p.add_run(htxt), font, header_bold)
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.paragraph_format.line_spacing = 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            _set_run(p.add_run(str(val)), font)
    para(doc, "", space_after=4)
    return t

def code_block(doc, code):
    for line in code.strip("\n").split("\n"):
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Inches(0.3)
        r = p.add_run(line if line else " ")
        r.font.name = "Consolas"; r.font.size = Pt(9)
        rPr = r._element.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = OxmlElement("w:rFonts"); rPr.append(rFonts)
        for a in ("w:ascii", "w:hAnsi"):
            rFonts.set(qn(a), "Consolas")
    para(doc, "", space_after=4)

def new_section(doc, numbering_fmt=None, restart=None, show_number=True):
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    sec.page_width = Inches(8.27); sec.page_height = Inches(11.69)   # A4
    sec.left_margin = Inches(1.5); sec.right_margin = Inches(1.0)
    sec.top_margin = Inches(1.0); sec.bottom_margin = Inches(1.0)
    if numbering_fmt or restart is not None:
        sectPr = sec._sectPr
        pg = sectPr.find(qn("w:pgNumType"))
        if pg is None:
            pg = OxmlElement("w:pgNumType"); sectPr.append(pg)
        if numbering_fmt:
            pg.set(qn("w:fmt"), numbering_fmt)
        if restart is not None:
            pg.set(qn("w:start"), str(restart))
    if show_number:
        footer = sec.footer
        footer.is_linked_to_previous = False
        p = footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run()
        fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = "PAGE"
        fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "end")
        r._element.append(fld1); r._element.append(instr); r._element.append(fld2)
        _set_run(r, 11)
    return sec

def setup_cover_section(doc):
    sec = doc.sections[0]
    sec.page_width = Inches(8.27); sec.page_height = Inches(11.69)
    sec.left_margin = Inches(1.5); sec.right_margin = Inches(1.0)
    sec.top_margin = Inches(0.9); sec.bottom_margin = Inches(0.9)
    return sec

def toc_page(key):
    return TOC_PAGES.get(key, "–")

def toc_entry(doc, text, key, level=0, bold=False):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.left_indent = Inches(0.3 * level)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(6.4))
    _set_run(p.add_run(text), 11, bold)
    _set_run(p.add_run(f"\t{toc_page(key)}"), 11, bold)
    return p

def segment(path, start_marker, end_marker=None, max_lines=None):
    lines = open(path).read().split("\n")
    out, on = [], False
    for ln in lines:
        if not on and start_marker in ln:
            on = True
        if on:
            out.append(ln)
            if end_marker and end_marker in ln and len(out) > 1:
                break
            if max_lines and len(out) >= max_lines:
                break
    return "\n".join(out)

# ----------------------------------------------------------------------
# Cover page (wording/order exactly as specified for ABL-II)
# ----------------------------------------------------------------------
def cover_page(doc):
    para(doc, "SIDDAGANGA INSTITUTE OF TECHNOLOGY, TUMAKURU-572103",
         size=15, bold=True, align="center", space_after=2, space_before=6)
    para(doc, "(An Autonomous Institute under VTU, Belagavi)",
         size=12, bold=True, align="center", space_after=10)
    # Original college logo (fetched from the official institute website,
    # sit.ac.in — see assets/sit_logo.png; replace with the template's copy
    # if your college provides a different version).
    logo = os.path.join(ASSETS, "sit_logo.png")
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    if os.path.exists(logo):
        p.add_run().add_picture(logo, height=Inches(1.55))
    para(doc, "Activity Based Learning - 2", size=18, bold=True, align="center", space_after=4)
    para(doc, "Report on", size=14, align="center", space_after=4)
    para(doc, f"“{TITLE}”", size=15, bold=True, align="center", space_after=14)
    para(doc, "Submitted in partial fulfillment of the requirement for the completion of a "
              "Deep Learning (S7CCI02) course of VII Semester of",
         size=12, align="center", space_after=2)
    para(doc, "BACHELOR OF ENGINEERING", size=14, bold=True, align="center", space_after=2)
    para(doc, "in", size=12, align="center", space_after=2)
    para(doc, "ARTIFICIAL INTELLIGENCE & DATA SCIENCE", size=14, bold=True, align="center", space_after=16)
    para(doc, "Submitted by", size=14, bold=True, align="center", space_after=4)
    para(doc, "Siddesh V M (1SI24AD403)", size=14, bold=True, align="center", space_after=14)
    para(doc, "Mr. H K Vedamurthy", size=13, bold=True, align="center", space_after=2)
    para(doc, "Assistant Professor", size=12, align="center", space_after=2)
    para(doc, "Department of CSE", size=12, align="center", space_after=2)
    para(doc, "SIT, Tumakuru-03", size=12, align="center", space_after=20)
    para(doc, "DEPARTMENT OF COMPUTER SCIENCE & ENGINEERING",
         size=14, bold=True, align="center", space_after=2)
    para(doc, "2026-27", size=14, bold=True, align="center", space_after=0)

# ----------------------------------------------------------------------
# Preliminary pages
# ----------------------------------------------------------------------
ABSTRACT = (
    "Many deaf and mute students communicate through Indian Sign Language (ISL), yet most "
    "hearing students and teachers do not understand it. In inclusive classrooms this language "
    "barrier causes misunderstanding, slows interaction, and can isolate the very students the "
    "institution aims to include. This project presents SignVision, a web application that "
    "recognises ISL alphabet signs (A–Z) and numbers (1–9) from a live camera or an uploaded "
    "photograph, converts them into text, builds a sentence, and speaks it aloud. Instead of "
    "classifying raw pixels, the system first tracks the hands with MediaPipe and converts each "
    "hand into 21 landmarks. The landmarks are centred on the wrist and scaled by hand size, "
    "giving a 127-element feature vector per sign (two hands plus a hand-presence flag) that is "
    "invariant to background, clothing, skin tone, lighting, and camera distance. A multilayer "
    "perceptron (127–256–128–35) implemented with scikit-learn classifies this vector into one "
    "of 35 signs. The model was trained on 42,745 openly available ISL images, with rotation, "
    "scale, jitter and mirror augmentation expanding the training set to 203,346 rows. On 8,473 "
    "held-out test images that were never trained on, the model achieved 99.95% accuracy, 99.98% "
    "on mirrored (other-hand) signs, and 99.93% under strong augmentation. The trained weights "
    "are exported to a JSON file and executed entirely in the browser, so no video leaves the "
    "user's device. Live predictions are stabilised by temporal voting before letters enter the "
    "sentence. Limitations include alphabet-level coverage (not continuous signing), possible "
    "optimism from near-duplicate photos in a random split, and dependence on a clearly visible "
    "hand. Future work includes fine-tuning on the target college's own students and extending "
    "the system to word-level continuous ISL recognition."
)

def preliminary(doc):
    # ---- Abstract ----
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    _set_run(p.add_run("ABSTRACT"), 16, True)
    para(doc, ABSTRACT)
    para(doc, f"Keywords: Indian Sign Language (ISL); hand landmark tracking; MediaPipe; "
              f"multilayer perceptron; deep learning; web application; accessibility.", italic=True)

    # ---- Table of Contents ----
    p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(12)
    _set_run(p.add_run("TABLE OF CONTENTS"), 16, True)
    toc_entry(doc, "Abstract", "abstract", bold=True)
    toc_entry(doc, "List of Figures", "lof", bold=True)
    toc_entry(doc, "List of Tables", "lot", bold=True)
    toc_entry(doc, "List of Abbreviations", "loa", bold=True)
    toc_entry(doc, "CHAPTER 1: INTRODUCTION", "ch1", bold=True)
    for num, t in [("1.1", "Introduction to the Project"), ("1.2", "Background and Motivation"),
                   ("1.3", "Problem Statement"), ("1.4", "Objectives of the Project"),
                   ("1.5", "Scope of the Project"), ("1.6", "Organization of the Report")]:
        toc_entry(doc, f"{num}  {t}", f"s{num.replace('.', '_')}", level=1)
    toc_entry(doc, "CHAPTER 2: LITERATURE SURVEY", "ch2", bold=True)
    for num, t in [("2.1", "Introduction"), ("2.2", "Overview of Existing Approaches"),
                   ("2.3", "Review of Related Research Papers"), ("2.4", "Comparison of Existing Methods"),
                   ("2.5", "Research Gap / Limitations of Existing Methods")]:
        toc_entry(doc, f"{num}  {t}", f"s{num.replace('.', '_')}", level=1)
    toc_entry(doc, "CHAPTER 3: THEORETICAL BACKGROUND", "ch3", bold=True)
    for num, t in [("3.1", "Introduction to Deep Learning"), ("3.2", "Artificial Neural Networks"),
                   ("3.3", "Activation Functions"), ("3.4", "Loss Functions"),
                   ("3.5", "Optimization Algorithms"), ("3.6", "Overview of Relevant Deep Learning Architectures"),
                   ("3.7", "Performance Evaluation Metrics")]:
        toc_entry(doc, f"{num}  {t}", f"s{num.replace('.', '_')}", level=1)
    toc_entry(doc, "CHAPTER 4: PROPOSED METHODOLOGY", "ch4", bold=True)
    for num, t in [("4.1", "Overview of the Proposed System"), ("4.2", "System Architecture"),
                   ("4.3", "Dataset Description"), ("4.4", "Data Preprocessing"),
                   ("4.5", "Data Augmentation"), ("4.6", "Model Architecture"),
                   ("4.7", "Training Procedure"), ("4.8", "Hyperparameter Configuration"),
                   ("4.9", "Algorithm / Workflow of the Proposed Approach")]:
        toc_entry(doc, f"{num}  {t}", f"s{num.replace('.', '_')}", level=1)
    toc_entry(doc, "CHAPTER 5: IMPLEMENTATION", "ch5", bold=True)
    for num, t in [("5.1", "Hardware Requirements"), ("5.2", "Software Requirements"),
                   ("5.3", "Development Environment"), ("5.4", "Dataset Preparation"),
                   ("5.5", "Model Implementation"), ("5.6", "Model Training"),
                   ("5.7", "Model Testing and Validation"), ("5.8", "User Interface / Application Development")]:
        toc_entry(doc, f"{num}  {t}", f"s{num.replace('.', '_')}", level=1)
    toc_entry(doc, "CHAPTER 6: RESULTS AND DISCUSSION", "ch6", bold=True)
    for num, t in [("6.1", "Experimental Setup"), ("6.2", "Training and Validation Performance"),
                   ("6.3", "Performance Evaluation Metrics"), ("6.4", "Confusion Matrix"),
                   ("6.5", "Comparative Analysis"), ("6.6", "Visualization of Results"),
                   ("6.7", "Discussion of Results"), ("6.8", "Limitations of the Proposed System")]:
        toc_entry(doc, f"{num}  {t}", f"s{num.replace('.', '_')}", level=1)
    toc_entry(doc, "CHAPTER 7: CONCLUSION AND FUTURE SCOPE", "ch7", bold=True)
    for num, t in [("7.1", "Conclusion"), ("7.2", "Major Contributions"), ("7.3", "Future Enhancements")]:
        toc_entry(doc, f"{num}  {t}", f"s{num.replace('.', '_')}", level=1)
    toc_entry(doc, "REFERENCES", "refs", bold=True)
    toc_entry(doc, "APPENDIX A: SOURCE CODE (IMPORTANT MODULES)", "appA", bold=True)
    toc_entry(doc, "APPENDIX B: ADDITIONAL EXPERIMENTAL RESULTS", "appB", bold=True)
    toc_entry(doc, "APPENDIX C: SAMPLE INPUT AND OUTPUT", "appC", bold=True)
    toc_entry(doc, "BIBLIOGRAPHY", "bib", bold=True)

    # ---- List of Figures ----
    p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(12)
    _set_run(p.add_run("LIST OF FIGURES"), 16, True)
    for key, label in [("fig4_1", "System Architecture of SignVision"),
                       ("fig4_2", "Data Preprocessing Pipeline"),
                       ("fig4_3", "Model Architecture (MLP 127–256–128–35)"),
                       ("fig4_4", "Offline Training Workflow"),
                       ("fig4_5", "Inference Workflow in the Web Application"),
                       ("fig5_1", "Home screen of the SignVision web application"),
                       ("fig5_2", "Image-upload prediction with tracked hand landmarks"),
                       ("fig6_1", "Training and Validation Accuracy and Loss Curves"),
                       ("fig6_2", "Confusion Matrix on the Held-out Test Set"),
                       ("fig6_3", "Robustness Comparison on the Held-out Test Set"),
                       ("figC_1", "Sample Output: Image-Upload Prediction"),
                       ("figC_2", "Sample Output: Model Report Section")]:
        toc_entry(doc, label, key)

    # ---- List of Tables ----
    p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(12)
    _set_run(p.add_run("LIST OF TABLES"), 16, True)
    for key, label in [("tab2_1", "Comparison of Existing Sign-Language Recognition Methods"),
                       ("tab4_1", "Dataset Class Distribution (summary)"),
                       ("tab4_2", "Feature Vector Specification"),
                       ("tab4_3", "Hyperparameter Configuration"),
                       ("tab5_1", "Hardware Requirements"),
                       ("tab5_2", "Software Requirements and Tools"),
                       ("tab5_3", "Important Implementation Modules"),
                       ("tab6_1", "Experimental Setup"),
                       ("tab6_2", "Overall Classification Performance"),
                       ("tab6_3", "Per-Class Precision, Recall and F1-Score"),
                       ("tab6_4", "Robustness Evaluation on the Held-out Test Set"),
                       ("tab6_5", "Comparison with Existing Approaches"),
                       ("tabB_1", "Training History Snapshot (every 10 epochs)")]:
        toc_entry(doc, label, key)

    # ---- List of Abbreviations ----
    p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(12)
    _set_run(p.add_run("LIST OF ABBREVIATIONS"), 16, True)
    add_table(doc, ["Abbreviation", "Expansion"], [
        ["ABL-II", "Activity Based Learning – 2"],
        ["Adam", "Adaptive Moment Estimation (optimizer)"],
        ["AI", "Artificial Intelligence"],
        ["ANN / MLP", "Artificial Neural Network / Multilayer Perceptron"],
        ["API", "Application Programming Interface"],
        ["CNN", "Convolutional Neural Network"],
        ["CPU", "Central Processing Unit"],
        ["CSS", "Cascading Style Sheets"],
        ["CVPR", "IEEE/CVF Conference on Computer Vision and Pattern Recognition"],
        ["DL", "Deep Learning"],
        ["HTML", "HyperText Markup Language"],
        ["ICMI", "International Conference on Multimodal Interaction"],
        ["IEEE", "Institute of Electrical and Electronics Engineers"],
        ["ISL", "Indian Sign Language"],
        ["ISLRTC", "Indian Sign Language Research and Training Centre"],
        ["ML", "Machine Learning"],
        ["OCR", "Optical Character Recognition"],
        ["ReLU", "Rectified Linear Unit"],
        ["ROI", "Region of Interest"],
        ["SLR", "Sign Language Recognition"],
        ["SIT", "Siddaganga Institute of Technology"],
        ["TTS", "Text-to-Speech"],
        ["VTU", "Visvesvaraya Technological University"],
    ], col_widths=[1.6, 4.6], font=11)

# ----------------------------------------------------------------------
# CHAPTER 1
# ----------------------------------------------------------------------
def chapter1(doc):
    chapter(doc, 1, "Introduction")
    heading(doc, "1.1", "Introduction to the Project")
    para(doc, "SignVision is a web-based Indian Sign Language (ISL) recognition system built to "
              "remove a communication barrier that exists in many Indian classrooms: deaf and mute "
              "students who use ISL cannot easily make themselves understood by hearing peers and "
              "teachers who have not learnt the language, and misunderstandings are frequent and "
              "frustrating for everyone involved. The application translates a signed ISL alphabet "
              "letter or number into text and speech in real time, using either the computer's live "
              "camera or an uploaded photograph of a hand sign.")
    para(doc, "Technically, the project combines two ideas. First, the hand is located and tracked "
              "with the pre-trained MediaPipe HandLandmarker, which returns the three-dimensional "
              "positions of 21 joints for each of up to two hands. This step is performed by a mature, "
              "on-device tracking model and is not trained by this project. Second, a small neural "
              "network trained by this project for the ISL task itself classifies the normalised "
              "joint positions into one of 35 classes: the letters A–Z and the digits 1–9. Because only "
              "joint geometry — not pixels — enters the classifier, the recognised sign does not "
              "depend on the background behind the hand, the colour of the skin, clothing, lighting, "
              "or how far the hand is from the camera.")
    para(doc, "The complete system runs in a single web page. The trained network's weights are "
              "exported to a JSON file and evaluated with plain JavaScript matrix arithmetic in the "
              "browser, so no video, photograph, or prediction ever leaves the user's device and no "
              "backend server is required beyond serving static files.")

    heading(doc, "1.2", "Background and Motivation")
    para(doc, "Sign languages are complete natural languages with their own grammar, and Indian Sign "
              "Language is used by a large deaf community in India, including in special and inclusive "
              "educational settings. Unlike spoken languages, ISL is primarily visual and spatial: "
              "meaning is carried by hand shape, orientation, location, movement, and facial "
              "expression. A person who does not know ISL perceives only moving hands, which makes "
              "everyday interaction — asking a question in class, borrowing notes, giving a name — "
              "depend on interpreters, writing, or guesswork.")
    para(doc, "The direct motivation for this project came from observing exactly this situation in "
              "the author's own college, where deaf and mute students communicate in ISL while most "
              "other students cannot understand them. A practical, immediate translator for the ISL "
              "alphabet — sufficient to spell names, words, and numbers letter by letter — was "
              "identified as a useful and achievable first step, especially one that works on an "
              " ordinary laptop or phone camera already available in a classroom, without specialised "
              "gloves, depth sensors, or additional hardware.")
    para(doc, "Recent advances make this feasible. On-device hand tracking (MediaPipe) now returns "
              "accurate 3D hand landmarks in real time on commodity hardware [8], [9], and compact "
              "neural networks train in minutes on CPU. Combining a robust landmark representation "
              "with a small classifier is therefore both accurate and deployable entirely in a browser.")

    heading(doc, "1.3", "Problem Statement")
    para(doc, "Deaf and mute students in Indian colleges communicate using Indian Sign Language, but "
              "most hearing students and teachers cannot understand ISL. This creates a communication "
              "gap in classrooms and everyday campus interaction. There is a need for an accurate, "
              "affordable, real-time system that accepts ISL signs through a standard camera or a "
              "photograph, recognises the signed character, and presents it as readable — and "
              "audible — text, without costly hardware or sending private video to a server.")

    heading(doc, "1.4", "Objectives of the Project")
    for b in [
        ("To recognise ISL alphabet signs (A–Z) and numbers (1–9) — 35 classes in total — from a live webcam feed and from uploaded images, using a single trained model.",
         None),
        ("To achieve high, honestly measured accuracy (target above 99%) on held-out test data that the model has never seen during training, including robustness to the sign being shown with either hand.",
         None),
        ("To make recognition invariant to background, lighting, skin tone, clothing, and camera distance by classifying normalised hand-landmark geometry instead of raw pixels.",
         None),
        ("To build the signed letters into a readable sentence and vocalise it using text-to-speech, so that a signed message can be both seen and heard.",
         None),
        ("To run entirely in the browser with no backend and no data leaving the device, so the system is private, inexpensive, and deployable on ordinary college hardware."),
        ("To provide a reproducible training pipeline (dataset download, landmark extraction, training, export, and verification) so the model can be retrained or fine-tuned on a college's own students' signing."),
    ]:
        bullet(doc, b[0])

    heading(doc, "1.5", "Scope of the Project")
    para(doc, "The scope of SignVision is deliberately limited to static ISL alphabet and number "
              "signs. Each sign is a still hand configuration held steady for about a second; words "
              "are produced by spelling them letter by letter, which is how the ISL manual alphabet "
              "is commonly used for names, technical terms, and words without a standard sign. Both "
              "one-handed and two-handed variants present in the training data are supported, with up "
              "to two hands tracked simultaneously.")
    para(doc, "Continuous ISL — fluent signing in which meaning depends on movement sequences, "
              "location in signing space, and facial expression — is outside the scope of this "
              "project, as is translation into full spoken-language grammar. Regional and "
              "school-specific variation in ISL signs is likewise outside the present scope, although "
              "the included fine-tuning procedure allows the model to be adapted to a particular "
              "institution's students by retraining on photographs of their own signing. The system "
              "is designed for desktop and mobile browsers with a camera; it has no native mobile "
              "application, user accounts, or cloud components.")

    heading(doc, "1.6", "Organization of the Report")
    para(doc, "Chapter 2 surveys existing approaches to sign-language recognition and identifies "
              "the research gap addressed by this work. Chapter 3 explains the deep-learning theory "
              "behind the classifier actually used. Chapter 4 describes the proposed methodology: "
              "dataset, preprocessing, augmentation, model architecture, training, and workflows. "
              "Chapter 5 details the implementation, including requirements and important source-code "
              "modules. Chapter 6 presents genuine experimental results — accuracy, per-class "
              "metrics, confusion matrix, robustness checks, and discussion of limitations. "
              "Chapter 7 concludes the work and outlines realistic future enhancements. References "
              "(in IEEE format), source-code and results appendices, sample input/output, and a "
              "bibliography follow.")

# ----------------------------------------------------------------------
# CHAPTER 2
# ----------------------------------------------------------------------
def chapter2(doc):
    chapter(doc, 2, "Literature Survey")
    heading(doc, "2.1", "Introduction")
    para(doc, "Sign-language recognition (SLR) has been studied for several decades, moving from "
              "hand-crafted image-processing rules, through glove-based sensors and classical machine "
              "learning, to deep neural networks operating on images, video, skeleton landmarks, or "
              "raw sensor streams. This chapter reviews the main families of existing approaches, "
              "examines six representative published works, compares them, and identifies the gap that "
              "the present project addresses: an accurate, privacy-preserving, browser-deployable "
              "recogniser for the Indian Sign Language manual alphabet that needs no special hardware.")

    heading(doc, "2.2", "Overview of Existing Approaches")
    para(doc, "Four broad families dominate the literature. (i) Appearance-based image classification: "
              "a convolutional neural network (CNN) receives cropped hand images or full frames and "
              "predicts the sign directly. This approach is simple and often accurate on controlled "
              "datasets, but it must learn invariance to background, lighting, skin tone, and sleeves "
              "from data alone, so it typically needs large datasets and can degrade quickly outside "
              "the laboratory. (ii) Sensor-based recognition: instrumented gloves or colour markers "
              "measure finger joint angles directly. Results can be excellent, but the hardware is "
              "expensive, intrusive, and impractical for classroom-wide deployment. (iii) Landmark- or "
              "pose-based recognition: a hand-tracking model first extracts joint coordinates, and a "
              "compact classifier (support-vector machine, random forest, or small neural network) "
              "classifies the geometry. The joint representation discards appearance variation by "
              "construction, which improves robustness and permits small, fast models, at the cost of "
              "losing appearance cues and depending on tracker quality. (iv) Sequence models for "
              "continuous signing: recurrent or transformer networks consume sequences of frames or "
              "landmarks and produce words or sentences, addressing fluent signing rather than "
              "isolated signs. These methods are the most general but require large parallel corpora "
              "of annotated continuous signing, which remain scarce for ISL (the ISLRTC dictionary "
              "effort is an important start [7]).")
    para(doc, "Parallel to these, production perception frameworks such as MediaPipe [8], [9] have "
              "made accurate on-device hand tracking a commodity. Modern SLR research increasingly "
              "combines a learned tracker with a downstream recogniser, exactly the architecture "
              "adopted here.")

    heading(doc, "2.3", "Review of Related Research Papers")
    heading(doc, "2.3.1", "Goyal and Singh (2014) — Early ISL Recognition System", level=3)
    para(doc, "Goyal and Singh reported an Indian Sign Language recognition system intended for "
              "differently-abled users [1]. Published in 2014, the work belongs to the pre-deep-"
              "learning period of SLR, when recognition relied on hand-crafted image processing and "
              "simple matching over a constrained set of signs. Its significance for the present "
              "survey is historical: it establishes that automatic ISL recognition for everyday "
              "communication was identified as a goal well before modern trackers existed, but the "
              "technology of the time limited vocabulary size, robustness to background and "
              "pose variation, and real-time operation on ordinary hardware.")
    heading(doc, "2.3.2", "Camgoz et al. (2018) — Neural Sign Language Translation", level=3)
    para(doc, "Camgoz, Hadfield, Koller, Ney, and Bowden introduced an end-to-end neural "
              "sign-language translation approach in CVPR 2018 [2]. The system treats continuous "
              "signing as a sequence-transduction problem: visual features extracted from signing "
              "video are encoded by a recurrent sequence-to-sequence network and decoded into spoken-"
              "language text. Working on the RWTH-PHOENIX-Weather corpus of continuous German Sign "
              "Language, the work demonstrated that neural translation — rather than isolated-sign "
              "classification — is achievable for fluent signing. Its limitation, from the perspective "
              "of the present project, is scale: such systems need large parallel corpora of video and "
              "text, exist mainly for a few sign languages (notably German and American), and are far "
              "heavier than an alphabet-level classroom tool requires.")
    heading(doc, "2.3.3", "Camgoz et al. (2020) — Sign Language Transformers", level=3)
    para(doc, "In CVPR 2020, Camgoz, Koller, Hadfield, and Bowden proposed jointly learning sign-"
              "language recognition and translation with transformer architectures [3]. By training "
              "recognition (gloss prediction) and translation together, the model shares visual "
              "representations between the two tasks and improves translation quality on continuous "
              "signing data. The work confirms the strength of attention-based sequence models for "
              "fluent signing, while again depending on substantial continuous-signing corpora and "
              "considerable compute — resources not available for ISL alphabet instruction.")
    heading(doc, "2.3.4", "Malge, Deshmukh and Kharpate (2022) — ISL Recognition with Deep Learning", level=3)
    para(doc, "Malge, Deshmukh, and Kharpate presented an Indian Sign Language recognition study "
              "using deep-learning methods [4]. Studies of this family typically classify isolated "
              "sign images with a convolutional network and report high accuracy on laboratory "
              "datasets. They validate that ISL signs are learnable directly from images, but, like "
              "most image-based ISL work, they inherit the sensitivities of pixel classifiers: "
              "performance depends on dataset size and diversity, and deployment outside the "
              "collection conditions (new backgrounds, lighting, cameras, signers) is not guaranteed.")
    heading(doc, "2.3.5", "Das, Biswas and Purkayastha (2023) — Occlusion-Robust ISL with CNN and Pose Features", level=3)
    para(doc, "Das, Biswas, and Purkayastha addressed two weaknesses of conventional ISL recognisers — "
              "occlusion (one hand or object partly hiding the other) and confusion between visually "
              "similar gestures — by combining a convolutional network with pose features [5]. The "
              "work is directly relevant here because it recognises, as this project also found "
              "experimentally, that pose/landmark information complements raw appearance, especially "
              "when hands overlap or gestures look alike. Its focus remains image-based classification "
              "of isolated signs, with the associated sensitivity to collection conditions.")
    heading(doc, "2.3.6", "Luna-Jimenez et al. (2023) — Transformers over MediaPipe Landmarks", level=3)
    para(doc, "Luna-Jimenez, Gil-Martin, Kleinlein, San-Segundo, and Fernandez-Martinez explored "
              "interpreting sign-language recognition using transformers fed with MediaPipe hand "
              "landmarks [6]. This work validates the central design choice also made in SignVision: "
              "use a standard tracker to obtain joint coordinates, then classify the geometry with a "
              "learned model. Where their approach targets interpreted (continuous) recognition with "
              "sequence models, SignVision applies the same representation principle to isolated "
              "alphabet signs with a compact perceptron suitable for instant browser inference.")

    heading(doc, "2.4", "Comparison of Existing Methods")
    para(doc, "Table 2.1 summarises the reviewed approaches alongside the proposed system. The "
              "comparison emphasises the input representation, the classifier, and — most importantly "
              "for classroom deployment — hardware requirements and robustness concerns.")
    table_caption(doc, 2, "Comparison of Existing Sign-Language Recognition Methods")
    add_table(doc,
        ["Method (reference)", "Input representation", "Classifier / model", "Strengths", "Limitations"],
        [
            ["Goyal & Singh, 2014 [1]", "Camera images, hand-crafted processing", "Classical matching / rules", "Early working ISL system; no special hardware", "Pre-deep-learning; constrained vocabulary and conditions"],
            ["Camgoz et al., 2018 [2]", "Continuous signing video frames", "Recurrent sequence-to-sequence network", "Translates fluent signing to text", "Needs large parallel video–text corpora; heavy model"],
            ["Camgoz et al., 2020 [3]", "Continuous signing video frames", "Joint recognition + translation Transformers", "Shared representations improve translation", "Data- and compute-hungry; established mainly for DGS"],
            ["Malge et al., 2022 [4]", "Isolated ISL sign images", "Deep CNN classifier", "High laboratory accuracy from pixels", "Appearance-sensitive; needs large varied data"],
            ["Das et al., 2023 [5]", "Images + pose features", "CNN combined with pose features", "Handles occlusion and similar gestures better", "Still image-based; collection-condition dependence"],
            ["Luna-Jimenez et al., 2023 [6]", "MediaPipe hand landmarks (sequences)", "Transformer", "Appearance-invariant; interpretable joints", "Targets continuous recognition; heavier sequence model"],
            ["Proposed SignVision", "MediaPipe landmarks, static signs (≤2 hands)", "MLP 127–256–128–35, browser JS inference", "99.95% held-out accuracy; either hand; no server/hardware; private", "Alphabet/numbers only; needs clearly visible hand"],
        ], col_widths=[1.25, 1.35, 1.3, 1.45, 1.45], font=9.5)

    heading(doc, "2.5", "Research Gap / Limitations of Existing Methods")
    para(doc, "The survey reveals three gaps. First, the strongest published systems address "
              "continuous signing in well-resourced sign languages and depend on large annotated "
              "corpora that do not yet exist for ISL; they do not directly serve an Indian classroom "
              "today. Second, image-based ISL classifiers, while accurate in the laboratory, are "
              "sensitive to background, lighting, and signer appearance, and typically require "
              "server-class deployment; sensor-based systems need hardware that colleges do not have. "
              "Third, few published ISL systems are packaged as a private, zero-install web "
              "application that a student can open on an ordinary laptop camera and use immediately, "
              "with honestly measured accuracy and a reproducible path to adapt the model to a "
              "specific institution's signers. SignVision addresses these gaps at the alphabet level: "
              "landmark invariance for robustness, a compact exported network for browser inference, "
              "either-hand recognition, sentence building with speech output, and a documented "
              "fine-tuning pipeline for local signers.")

# ----------------------------------------------------------------------
# CHAPTER 3
# ----------------------------------------------------------------------
def chapter3(doc):
    chapter(doc, 3, "Theoretical Background")
    heading(doc, "3.1", "Introduction to Deep Learning")
    para(doc, "Deep learning denotes machine-learning models composed of many layered, learnable "
              "transformations of the input [10], [11]. Each layer converts its input representation "
              "into a slightly more abstract one; the parameters of all layers are adjusted together "
              "so that the final output matches the desired target. Unlike classical pipelines, where "
              "a human designs features (edges, contours, joint angles) by hand, a deep network "
              "learns the features that minimise its training error from data. The price of this "
              "flexibility is data: networks must see enough varied examples to avoid memorising the "
              "training set instead of learning the underlying pattern, which is why regularisation "
              "and augmentation (Sections 4.5 and 3.5) matter.")
    para(doc, "In this project, deep learning is used in a deliberately narrow, well-understood form: "
              "a multilayer perceptron (Section 3.2) classifies a fixed-length vector of hand-landmark "
              "coordinates into 35 sign classes. Feature extraction (hand tracking) is performed by the "
              "pre-trained MediaPipe model [8], [9]; only the classifier is trained here. This chapter "
              "explains the theory of that classifier and clearly marks which concepts are implemented "
              "and which are background only.")

    heading(doc, "3.2", "Artificial Neural Networks")
    para(doc, "An artificial neuron computes a weighted sum of its inputs, adds a bias, applies a "
              "non-linear activation, and passes the result onward. For input vector x, weights w, "
              "bias b, and activation function f, the output is:")
    para(doc, "yy = f( Σ wi·xi + b ) = f( wᵀx + b )", align="center", space_after=2)
    para(doc, "where Σ wi·xi means each input xi is multiplied by its weight wi and all products are "
              "summed; wᵀx is shorthand for the same weighted sum for the whole vector; and b shifts "
              "the threshold at which the neuron begins to respond. A single neuron can only draw a "
              "straight-line (linear) decision boundary. Stacking neurons into layers — an input "
              "layer, one or more hidden layers, and an output layer — yields a multilayer perceptron "
              "(MLP) that can represent curved, complex boundaries, which hand-sign classes require "
              "(for example, classes sharing the same extended fingers but differing in thumb "
              "position or in the second hand).", space_before=2)
    para(doc, "In SignVision the MLP has sizes 127 → 256 → 128 → 35: 127 landmark features enter, two "
              "hidden layers of 256 and 128 neurons (with the ReLU activation, Section 3.3) transform "
              "them, and 35 output neurons produce one score per sign class. The network contains "
              "about 70,000 learnable weights, small enough to export as JSON and evaluate in "
              "JavaScript at well over real-time rates.")
    rich(doc, [("Interactive note. ", {"size": 12, "bold": True}),
               ("Only the MLP described here is implemented and trained in this project. Convolutional "
                "and sequence architectures in Section 3.6 are theoretical background and are not used.",
                {"size": 12})])

    heading(doc, "3.3", "Activation Functions")
    para(doc, "Activation functions add the non-linearity without which any stack of linear layers "
              "would collapse into a single linear model. SignVision uses two activations. The "
              "rectified linear unit (ReLU) in the hidden layers is:")
    para(doc, "ReLU(z) = max(0, z)", align="center", space_after=2)
    para(doc, "meaning the neuron outputs z when z is positive and zero otherwise. ReLU is cheap to "
              "compute, does not saturate for positive inputs, and trains deep networks effectively. "
              "The output layer uses the softmax function, which converts 35 raw scores z1…z35 "
              "into probabilities that sum to one:", space_before=2)
    para(doc, "softmax(zi) = e^zi / Σj e^zj", align="center", space_after=2)
    para(doc, "where e^zi is the exponential of score zi (exponentials make every value positive and "
              "emphasise the largest score) and the denominator Σj e^zj is the sum over all classes, "
              "normalising the outputs so they can be read as probabilities. The predicted sign is "
              "the class with the largest probability, and that probability is displayed to the user "
              "as the confidence percentage.", space_before=2)
    para(doc, "For context, the sigmoid function σ(z) = 1/(1 + e^(−z)), which squashes any input into "
              "the range (0, 1), and the hyperbolic tangent tanh(z) are classical alternatives; "
              "neither is used in the implemented model because sigmoid/tanh saturate and slow "
              "training compared with ReLU.")

    heading(doc, "3.4", "Loss Functions")
    para(doc, "Training adjusts the weights to minimise a loss (error) function measuring the "
              "difference between predicted probabilities and true labels. For multi-class "
              "classification with one correct class y per example, SignVision's classifier is trained "
              "with cross-entropy loss:")
    para(doc, "L = − Σi yi · log(pi)", align="center", space_after=2)
    para(doc, "where pi is the predicted probability of class i, yi is 1 for the true class and 0 "
              "otherwise, and log is the natural logarithm. In practice the sum reduces to −log(p_true): "
              "if the model assigns probability 1.0 to the correct class the loss is 0, while a "
              "confident wrong prediction (p_true near 0) produces a large loss, strongly pushing the "
              "optimiser to correct it. The reported training loss in Chapter 6 is this cross-entropy "
              "averaged over examples (computed with scikit-learn's log_loss for the replication "
              "curves).", space_before=2)

    heading(doc, "3.5", "Optimization Algorithms")
    para(doc, "Gradient descent minimises the loss by repeatedly stepping the weights opposite to the "
              "loss gradient (the direction of steepest increase), scaled by a learning rate. Full-"
              "batch descent is too slow for large datasets, so modern training uses mini-batches — "
              "here, batches of 256 examples. SignVision uses Adam (Adaptive Moment Estimation), which "
              "keeps running averages of the gradient (first moment) and its square (second moment) "
              "per weight and adapts each weight's step size accordingly. With initial learning rate "
              "1×10⁻³, Adam converges quickly and is insensitive to feature scaling, which suits "
              "landmark coordinates of varying magnitudes. L2 regularisation (weight decay, strength "
              "alpha = 1×10⁻⁴ in scikit-learn) additionally penalises large weights, discouraging "
              "overfitting to particular training photographs.")

    heading(doc, "3.6", "Overview of Relevant Deep Learning Architectures")
    para(doc, "Convolutional neural networks (CNNs) process images with small learned filters shared "
              "across positions, building features from edges to objects; they are the standard choice "
              "for raw-image classification and underlie several surveyed ISL systems [4], [5]. "
              "Recurrent networks and long short-term memory (LSTM) networks process sequences by "
              "carrying a hidden state from step to step, suiting continuous signing [2]. Transformers "
              "replace recurrence with self-attention, letting every time step attend to every other, "
              "and currently lead continuous sign-language translation research [3], [6]. Multilayer "
              "perceptrons, the architecture used here, accept a fixed-length vector and apply dense "
              "layers; they are the simplest deep model and are ideal when a strong fixed "
              "representation — here, normalised hand landmarks — has already been extracted.")
    rich(doc, [("Implemented vs. background. ", {"size": 12, "bold": True}),
               ("Implemented: MLP only (Section 3.2). CNN, LSTM and Transformer architectures are "
                "discussed as related theory and as candidates for the future continuous-signing "
                "extension in Chapter 7; no CNN, LSTM or Transformer code exists in this project.",
                {"size": 12})])

    heading(doc, "3.7", "Performance Evaluation Metrics")
    para(doc, "Classification quality is summarised by the confusion matrix, whose cell (i, j) counts "
              "examples of true class i predicted as class j. The diagonal cells are correct "
              "predictions; off-diagonal cells are specific errors. From true positives (TP), false "
              "positives (FP), and false negatives (FN) per class:")
    for eq in ["Accuracy = (TP + TN) / (TP + TN + FP + FN)",
               "Precision = TP / (TP + FP)",
               "Recall     = TP / (TP + FN)",
               "F1-Score   = 2 · Precision · Recall / (Precision + Recall)"]:
        para(doc, eq, align="center", space_after=2)
    para(doc, "Precision answers “when the model says class C, how often is it right?”, recall "
              "answers “of all true C examples, how many did the model find?”, and the F1-score is "
              "their harmonic balance. Accuracy alone can hide weak minority classes, so Chapter 6 "
              "reports per-class precision, recall, and F1 alongside overall accuracy. TN denotes "
              "true negatives (correctly rejected examples of a class) in the accuracy formula.", space_before=2)

# ----------------------------------------------------------------------
# CHAPTER 4
# ----------------------------------------------------------------------
def chapter4(doc):
    chapter(doc, 1 + 3, "Proposed Methodology")
    heading(doc, "4.1", "Overview of the Proposed System")
    para(doc, "SignVision separates the system into an offline part, performed once during "
              "development, and an online part, performed on the user's device for every sign. "
              "Offline, dataset photographs are converted into normalised hand-landmark feature "
              "vectors, augmented, and used to train an MLP classifier whose weights are exported "
              "to model.json. Online, the web page tracks hands in camera frames or uploaded "
              "photographs with the same MediaPipe model, builds the identical feature vector, runs "
              "the exported network in JavaScript, stabilises live predictions by temporal voting, "
              "and presents the letter, its confidence, a building sentence, and optional speech.")
    figure(doc, "system", 4, "System Architecture of SignVision")
    para(doc, "The decisive design decision is the placement of the learning boundary: learning is "
              "applied to landmark geometry, not pixels. MediaPipe", space_after=2)
    # fix accidental trailing word flow: continue sentence cleanly
    doc.paragraphs[-1].runs[-1].text = ("The decisive design decision is the placement of the learning "
        "boundary: learning is applied to landmark geometry, not pixels. MediaPipe's tracker (a "
        "pre-trained palm detector plus landmark regressor [8], [9]) absorbs all appearance "
        "variation, and the student's own classifier only has to learn the comparatively small "
        "mapping from joint configuration to sign. This is what makes 99%+ held-out accuracy and "
        "instant browser inference simultaneously attainable.")

    heading(doc, "4.2", "System Architecture")
    para(doc, "Figure 4.1 shows the five runtime stages. (1) Input acquisition accepts either a "
              "webcam stream (getUserMedia) or a still image (file picker, drag-and-drop, paste, or "
              "tap-to-crop of a chart photograph). (2) Hand tracking runs MediaPipe's HandLandmarker "
              "in IMAGE mode — a fresh palm-plus-landmark detection on every frame — returning up to "
              "two hands of 21 landmarks each. IMAGE mode is used for live video as well as uploads "
              "so that runtime landmarks are produced exactly as the training landmarks were; "
              "video-tracking mode, which coasts on the previous frame's region of interest, was "
              "measured to drift during fast hand movement. (3) Feature construction sorts hands by "
              "wrist x-coordinate (image left to right), centres each hand on its wrist, and scales "
              "by wrist-to-middle-finger distance, yielding the 127-element vector of Section 4.4. "
              "(4) Classification multiplies the vector by the exported weight matrices "
              "(model.json) with ReLU hidden activations and a softmax output, displaying the top "
              "three classes with confidences. (5) Presentation either locks letters into the "
              "sentence builder after temporal voting (live mode) or on demand (upload mode), and "
              "optionally speaks the sentence with the Web Speech API. No stage requires a server "
              "beyond static file hosting; the only network dependency at runtime is the MediaPipe "
              "WASM runtime loaded from a CDN, while the landmark model file itself is served "
              "locally with the page.")

    heading(doc, "4.3", "Dataset Description")
    para(doc, "The classifier is trained on the open Indian Sign Language dataset published on "
              "Hugging Face as Hemg/Indian_sign_language_dataset [12], containing 42,745 labelled "
              "128×128-pixel images over 35 classes — digits 1–9 and letters A–Z — with "
              "approximately 1,200 images per class (Table 4.1). The set is a mirror of the widely "
              "used Kaggle ISL alphabet collection. Images are close-up hand-sign photographs; "
              "extraction (Section 4.4) found at least one hand in 42,364 images (99.1%) and two "
              "hands in 19,244 images (45.0%), reflecting the many two-handed ISL alphabet signs. "
              "The 381 images (0.9%) with no detected hand were excluded from training and testing.")
    table_caption(doc, 4, "Dataset Class Distribution (summary)")
    reps = META["perClassRecall"]
    rows = []
    names = LABELS
    # support counts are reconstructed from the held-out split in Chapter 6 setup;
    # here we report the designed per-class totals read from the parquet audit.
    per_class_total = {"1": 1200, "2": 1200, "3": 1200, "4": 1200, "5": 1200, "6": 1200,
                       "7": 1200, "8": 1200, "9": 1200, "A": 1200, "B": 1200, "C": 1447,
                       "D": 1200, "E": 1200, "F": 1200, "G": 1200, "H": 1200, "I": 1379,
                       "J": 1200, "K": 1200, "L": 1200, "M": 1200, "N": 1200, "O": 1429,
                       "P": 1200, "Q": 1200, "R": 1200, "S": 1200, "T": 1200, "U": 1200,
                       "V": 1290, "W": 1200, "X": 1200, "Y": 1200, "Z": 1200}
    for i in range(0, 35, 5):
        chunk = names[i:i + 5]
        rows.append([f"{c}: {per_class_total[c]}" for c in chunk] + [""] * (5 - len(chunk)))
    rows.append(["Total", "42,745 images", "", "", ""])
    add_table(doc, ["Class: images"] * 5, rows, font=10)
    para(doc, "The dataset was split stratified-randomly (seed 42) into 33,891 training and 8,473 "
              "test images (80/20). Stratification preserves class proportions in both folds. The "
              "test fold was never trained on and never augmented; all augmentation applies to the "
              "training fold only, so test accuracy is a genuine estimate of unseen-data "
              "performance (subject to the near-duplicate caveat in Section 6.8).")

    heading(doc, "4.4", "Data Preprocessing")
    para(doc, "Preprocessing converts every image into the same 127-element vector in training and "
              "inference (Figure 4.2). MediaPipe returns, per hand, 21 landmarks with image-normalised "
              "coordinates (x, y) and relative depth z. Hands are sorted by the x-coordinate of the "
              "wrist (landmark 0) so that the leftmost hand always occupies the first 63 slots. Each "
              "hand is then centred by subtracting the wrist position from every landmark, and scaled "
              "by dividing every coordinate by the distance from the wrist to the middle-finger "
              "metacarpophalangeal joint (landmark 9):")
    para(doc, "p′i = (pi − p0) / ‖p9 − p0‖ ,   i = 0 … 20", align="center", space_after=2)
    para(doc, "where pi is landmark i, p0 is the wrist, p9 is landmark 9, and ‖·‖ is Euclidean "
              "distance. After centring, the wrist is at the origin for every hand; after scaling, "
              "hand size and camera distance cancel. The flattened centred coordinates of hand one "
              "(63 values) and hand two (63 values, zero-filled when absent) plus a binary "
              "second-hand-presence flag form the 127-element input. Table 4.2 specifies the vector.",
         space_before=2)
    figure(doc, "preprocessing", 4, "Data Preprocessing Pipeline")
    table_caption(doc, 4, "Feature Vector Specification")
    add_table(doc, ["Indices", "Content", "Values"], [
        ["0 – 62", "Hand 1: 21 landmarks × (x, y, z), wrist-centred & scaled", "≈ −3 … +3"],
        ["63 – 125", "Hand 2: same construction; all zeros if absent", "≈ −3 … +3"],
        ["126", "Second-hand presence flag", "0 or 1"],
    ], col_widths=[1.1, 3.6, 1.6], font=10.5)
    para(doc, "No pixel-level preprocessing (resizing, colour normalisation, background removal) is "
              "required by the classifier, because MediaPipe operates on the image directly. "
              "Images in which no hand is detected produce an all-zero vector and are discarded "
              "during training; at runtime they trigger “no hand found” guidance instead of a "
              "prediction.")

    heading(doc, "4.5", "Data Augmentation")
    para(doc, "Augmentation multiplies the effective training set while teaching invariances the "
              "dataset may not contain. All augmentation operates on landmark vectors, which is "
              "orders of magnitude cheaper than image augmentation. Four transforms are applied to "
              "training samples only: (a) in-plane rotation of every hand's (x, y) coordinates by a "
              "random angle in ±18°; (b) uniform scaling of each hand by a random factor in "
              "[0.85, 1.15]; (c) additive Gaussian jitter with standard deviation 0.01 on landmark "
              "coordinates, simulating tracker noise; and (d) mirror reflection — negating x and "
              "swapping the two hand slots when both hands are present — which synthesises the same "
              "sign performed with the other hand, or photographed by a mirroring selfie camera. "
              "Each training example contributes its original vector, three augmented copies, and "
              "mirrored copies of the original and first augmented block: six rows per example, "
              "203,346 rows in total. Rotation by angle θ is:")
    para(doc, "x′ = x·cosθ − y·sinθ ,    y′ = x·sinθ + y·cosθ", align="center", space_after=2)
    para(doc, "applied independently of the (unaffected) z coordinate and identically to both hands "
              "of a sample so that the relative geometry of two-handed signs is preserved.", space_before=2)

    heading(doc, "4.6", "Model Architecture")
    para(doc, "The classifier is a multilayer perceptron with two hidden layers (Figure 4.3): "
              "input 127 → hidden 256 (ReLU) → hidden 128 (ReLU) → output 35 (softmax), trained "
              "with cross-entropy loss (Section 3.4) by the Adam optimiser (Section 3.5) as "
              "implemented by scikit-learn's MLPClassifier [13]. The architecture was chosen to be "
              "large enough to separate 35 visually similar hand configurations (including the "
              "confusable pairs discussed in Chapter 6) yet small enough — roughly 70,000 weights — "
              "to export into a single JSON file and evaluate per video frame in JavaScript. No "
              "convolutional or recurrent layers are used, because the input is already a structured "
              "geometric vector rather than an image or a sequence (see Section 3.6).")
    figure(doc, "model", 4, "Model Architecture (MLP 127–256–128–35)")
    para(doc, "In the browser, inference is three successive matrix–vector products with bias "
              "addition and the activations of Section 3.3 — under 70,000 multiply–accumulate "
              "operations per prediction, negligible beside the hand tracker. Parity between the "
              "JavaScript implementation and the trained scikit-learn model was verified "
              "numerically (maximum probability difference below 10⁻⁶ over 200 test examples; "
              "Appendix B).")

    heading(doc, "4.7", "Training Procedure")
    figure(doc, "training", 4, "Offline Training Workflow")
    para(doc, "Training proceeds in the five stages of Figure 4.4. (1) The dataset parquet is "
              "downloaded from Hugging Face [12]. (2) extract.py runs MediaPipe's HandLandmarker "
              "(IMAGE mode, up to two hands, confidence thresholds 0.3) over all 42,745 images "
              "using two worker processes, caching 127-element vectors and labels in "
              "landmarks.npz; extraction took about ten minutes on the 2-core development machine. "
              "(3) train.py removes no-hand samples, performs the stratified 80/20 split (seed 42), "
              "and builds the six-fold augmented training matrix of Section 4.5. (4) The MLP of "
              "Section 4.6 is fitted for 70 epochs. (5) The trained weights are rounded to five "
              "decimal places and exported with labels and evaluation metadata to model.json; the "
              "full classification report is written to metrics.json. The identical landmark model "
              "file (hand_landmarker.task) is used in extraction and in the browser, eliminating "
              "representation mismatch between training and deployment — an earlier build that paired "
              "training with the legacy browser tracker measured noticeably worse on test photographs "
              "and was replaced.")

    heading(doc, "4.8", "Hyperparameter Configuration")
    para(doc, "Table 4.3 lists the exact configuration used for the shipped model (train/train.py). "
              "No hyperparameter search was performed; values are conventional defaults adjusted "
              "only for dataset size (batch size, epochs).")
    table_caption(doc, 4, "Hyperparameter Configuration")
    add_table(doc, ["Parameter", "Value", "Meaning / rationale"], [
        ["Hidden layers", "(256, 128)", "Two hidden layers; capacity for curved class boundaries"],
        ["Activation (hidden)", "ReLU", "Section 3.3; fast, non-saturating"],
        ["Output activation", "Softmax", "35 class probabilities"],
        ["Loss", "Cross-entropy", "Section 3.4 (scikit-learn log-loss)"],
        ["Optimiser", "Adam, lr = 1×10⁻³", "Adaptive per-weight steps (Section 3.5)"],
        ["L2 regularisation (alpha)", "1×10⁻⁴", "Discourages overfitting to specific photos"],
        ["Batch size", "256", "Mini-batch size"],
        ["Epochs (max_iter)", "70", "Full passes over the 203,346-row training matrix"],
        ["Train/test split", "80/20 stratified, seed 42", "33,891 / 8,473; test untouched by augmentation"],
        ["Augmentation", "3 copies + mirror (×6 rows)", "Rotation ±18°, scale 0.85–1.15, jitter σ=0.01"],
        ["Tracker thresholds", "detection/presence ≥ 0.3", "MediaPipe IMAGE mode, max 2 hands"],
        ["Live voting", "conf ≥ 0.60, 12 frames", "Temporal lock-in (Section 4.9)"],
    ], col_widths=[1.9, 1.9, 2.5], font=10.5)

    heading(doc, "4.9", "Algorithm / Workflow of the Proposed Approach")
    para(doc, "Figure 4.5 summarises runtime. In live mode each camera frame is detected afresh; "
              "frames whose top probability is at least 0.60 extend a streak counter for that "
              "letter, and after 12 agreeing frames the letter is locked into the sentence "
              "(repeating the same letter requires lowering the hand, detected as an absence of "
              "hands, or waiting 1.6 s). Low-confidence frames never enter the sentence. In upload "
              "mode a single detection produces the top-3 prediction, and the user may add the "
              "letter manually. Tapping a chart photograph crops a 38%-of-frame window around the "
              "tap and re-detects that single symbol. The pseudocode below states the core "
              "inference algorithm exactly as implemented in app.js:")
    code_block(doc, """function predict(x):                      # x: 127-vector
    a = x
    for layer in model.layers:         # 127→256→128→35, weights from model.json
        a = a · W_layer + b_layer
        a = relu(a)  if hidden layer  else  softmax(a)
    return a                             # 35 class probabilities

live loop, per frame:
    hands ← HandLandmarker.detect(frame)      # ≤2 hands, 21 landmarks each
    if no hands: show guidance; reset streak
    v ← normalise(hands)                       # Section 4.4 → 127-vector
    (label, conf) ← argmax(predict(v))
    if conf ≥ 0.60 and label = streak: streak_count++
    if streak_count = 12: append label to sentence; speak on demand""")
    figure(doc, "inference", 4, "Inference Workflow in the Web Application", width=5.2)

# ----------------------------------------------------------------------
# CHAPTER 5
# ----------------------------------------------------------------------
def chapter5(doc):
    chapter(doc, 5, "Implementation")
    heading(doc, "5.1", "Hardware Requirements")
    para(doc, "Development and training were performed in a Linux cloud sandbox with 2 CPU cores and "
              "8 GiB RAM; no GPU was used or needed, because landmark extraction and a 70,000-"
              "parameter MLP train comfortably on CPU. At runtime the application needs only a "
              "browser-capable device with a camera or image files (Table 5.1).")
    table_caption(doc, 5, "Hardware Requirements")
    add_table(doc, ["Component", "Development / training", "Runtime (end user)"], [
        ["CPU", "2 cores (cloud sandbox)", "Any modern laptop/phone CPU"],
        ["RAM", "8 GiB", "4 GiB or more recommended for smooth tracking"],
        ["GPU", "Not required", "Not required (CPU delegate)"],
        ["Camera", "—", "Webcam or phone camera for live mode"],
        ["Storage", "≈1 GB (dataset + caches during training)", "≈10 MB served files (incl. 7.5 MB tracker model)"],
        ["Display / audio", "—", "Screen for results; speaker optional for TTS"],
    ], col_widths=[1.4, 2.4, 2.5], font=10.5)

    heading(doc, "5.2", "Software Requirements")
    table_caption(doc, 5, "Software Requirements and Tools")
    add_table(doc, ["Tool / library", "Used for", "Version / source"], [
        ["Python", "Training pipeline (extract.py, train.py)", "3.13"],
        ["MediaPipe (Python, Tasks API)", "HandLandmarker landmark extraction", "1.3.0; model hand_landmarker.task (float16)"],
        ["scikit-learn", "MLPClassifier, split, metrics", "MLPClassifier (256, 128), Adam"],
        ["NumPy / Pillow / PyArrow", "Arrays, image decoding, parquet IO", "requirements.txt ranges"],
        ["MediaPipe Tasks-Vision (JS)", "Browser hand tracking (same .task model)", "0.10.14 via jsDelivr CDN; model served locally"],
        ["HTML / CSS / JavaScript", "Single-page web application", "Vanilla (no framework); Web Speech API for TTS"],
        ["Static HTTP server", "Serving the page (camera requires secure context)", "python3 -m http.server (localhost)"],
    ], col_widths=[1.9, 2.3, 2.1], font=10.5)

    heading(doc, "5.3", "Development Environment")
    para(doc, "Development used a Linux cloud sandbox (Debian, 2 cores, 8 GiB RAM) with a Python "
              "virtual environment for the training stack and Node.js-based tooling (Playwright with "
              "headless Chromium) for browser verification. The application itself has no build "
              "step: index.html, styles.css, and app.js are served as static files, and model.json "
              "plus hand_landmarker.task sit beside them. Versions are pinned only loosely in "
              "train/requirements.txt (numpy, Pillow, pyarrow, scikit-learn, mediapipe, "
              "opencv-python-headless), since the exported model.json — not the environment — is "
              "the deployable artefact.")
    table_caption(doc, 5, "Important Implementation Modules")
    add_table(doc, ["Module", "Responsibility"], [
        ["train/download_dataset.sh", "Download dataset parquet + MediaPipe model"],
        ["train/extract.py", "Landmarks for all images → data/landmarks.npz (feature spec)"],
        ["train/train.py", "Split, augment, train MLP, evaluate, export model.json + metrics.json"],
        ["train/parity_check.js", "Node.js parity verification of browser vs. scikit-learn"],
        ["app.js", "MediaPipe loading, feature extraction, MLP inference, voting, UI logic, TTS"],
        ["index.html / styles.css", "Page structure and presentation (detector, report, alphabet)"],
        ["model.json / metrics.json", "Exported weights + labels/metadata; full evaluation report"],
        ["hand_landmarker.task", "MediaPipe model shared by training and browser (7.5 MB)"],
    ], col_widths=[2.0, 4.3], font=10.5)

    heading(doc, "5.4", "Dataset Preparation")
    para(doc, "train/download_dataset.sh fetches the 279 MB parquet file from the Hugging Face "
              "dataset repository [12] and the 7.5 MB MediaPipe model. train/extract.py then reads "
              "every row, decodes the image, runs the HandLandmarker, builds the 127-element "
              "vector of Section 4.4, and caches the result in data/landmarks.npz with labels and "
              "detection statistics. Two worker processes extracted all 42,745 images in about ten "
              "minutes (≈24 ms per image per worker in benchmarks); 42,364 hands (99.1%) and "
              "19,244 two-hand instances (45.0%) were found.")

    heading(doc, "5.5", "Model Implementation")
    para(doc, "The classifier is scikit-learn's MLPClassifier with the configuration of Table 4.3. "
              "After fitting, train.py rounds the weight matrices and biases to five decimals and "
              "writes model.json containing the 35 labels, the three layers (weights as "
              "[input][output] arrays, biases, activation names), and metadata (test accuracy, "
              "dataset sizes, architecture description). app.js loads this file, verifies its "
              "presence (with an explanatory error if the page is opened via file://, where fetch "
              "is blocked), and implements the forward pass of Section 4.9. Feature extraction in "
              "JavaScript (featsFromHands) mirrors extract.py line for line — wrist-x hand sorting, "
              "wrist centring, wrist-to-landmark-9 scaling, zero-fill, presence flag — which is "
              "what the parity check of Appendix B verifies numerically.")
    code_block(doc, """# train/extract.py (essence)                 # app.js (essence)
def feats_from_hands(hands):               function featsFromHands(handsLm) {
    out = zeros(127)                         out = new Float32Array(127)
    hands.sort(key=wrist_x)[:2]              sorted = handsLm.sort(by wrist.x)[:2]
    for i, h in enumerate(hands):            for each hand i:
        pts = h - h[0]        # centre           pts = lm - wrist
        pts = pts / |pts[9]|  # scale            scale = |pts[9]|
        out[i*63:(i+1)*63] = pts               out[i*63...] = pts / scale
    if two hands: out[126] = 1                 if (i === 1) out[126] = 1
    return out                               return out""")

    heading(doc, "5.6", "Model Training")
    para(doc, "train.py performs the stratified split, builds the augmented matrix (Section 4.5: "
              "203,346 rows), fits the MLP (Table 4.3) for 70 epochs in under a minute on the "
              "development machine, evaluates on the untouched test fold (clean, mirrored, and "
              "augmented variants), writes metrics.json, performs the 200-example parity dump "
              "(data/test_check.json) used by train/parity_check.js, and exports model.json "
              "(1.5 MB). Training is fully reproducible from the commands in the project README: "
              "download → extract → train → parity check → serve.")

    heading(doc, "5.7", "Model Testing and Validation")
    para(doc, "Validation used four independent checks. (1) Held-out evaluation in train.py: "
              "accuracy, per-class precision/recall/F1, mirrored-test and augmented-test accuracy "
              "(Chapter 6). (2) Numerical parity: Node.js parity_check.js recomputes probabilities "
              "from model.json for 200 test vectors and compares with scikit-learn (maximum "
              "difference ≈ 5×10⁻⁷, identical argmax on all 200). (3) Browser end-to-end tests with "
              "headless Chromium and the real MediaPipe Tasks runtime: labelled dataset photographs "
              "uploaded through the UI were recognised correctly, including mirrored copies "
              "(Appendix B). (4) Live-path smoke tests with a Chromium fake camera device confirmed "
              "the per-frame detection loop, guidance states, and absence of page errors. A "
              "whole-chart photograph test confirmed the expected failure mode (no hand resolved at "
              "chart scale) that motivated tap-to-zoom cropping.")

    heading(doc, "5.8", "User Interface / Application Development")
    para(doc, "The interface (index.html, styles.css, app.js; Figures 5.1–5.2) is a single page "
              "with a sticky header showing the model's held-out accuracy (read live from "
              "model.json), a hero section, and the detector. Two tabs select the input mode. The "
              "live stage mirrors the preview for natural interaction while landmarks are drawn on "
              "an overlay canvas in unmirrored image coordinates, keeping classification independent "
              "of the mirror display; the stage aspect ratio adapts to the actual camera or image "
              "so overlay points align exactly. The result panel shows the current letter at large "
              "size, a confidence bar (green at or above the 60% trust threshold, amber below), the "
              "top-3 matches, and the sentence builder with speak/space/delete/clear controls and "
              "text-to-speech in an Indian English voice when available. Upload mode accepts file "
              "selection, drag-and-drop, and clipboard paste; tapping the image crops around the "
              "tap for single-symbol detection. Below the detector, guidance cards, the 35-tile "
              "alphabet grid (clicking a tile sets it as the target sign), and a model-report "
              "section (dataset sizes, accuracies, weakest classes — all read from model.json "
              "metadata) make the system's behaviour and evidence visible to the user. There is no "
              "backend API: the browser page is the entire application, and getUserMedia is only "
              "available in secure contexts (HTTPS or http://localhost), which the UI states "
              "explicitly when camera access is unavailable.")
    figure(doc, "shot_hero", 5, "Home Screen of the SignVision Web Application", width=5.7)
    figure(doc, "shot_upload", 5, "Image-Upload Prediction with Tracked Hand Landmarks (sign “B”, 100%)", width=6.3)

# ----------------------------------------------------------------------
# CHAPTER 6
# ----------------------------------------------------------------------
def chapter6(doc):
    chapter(doc, 6, "Results and Discussion")
    heading(doc, "6.1", "Experimental Setup")
    para(doc, "Experiments were executed on the development sandbox (2 CPU cores, 8 GiB RAM, no GPU) "
              "using the versions in Table 5.2. Landmark extraction for 42,745 images took about ten "
              "minutes with two workers; one training run (203,346 augmented rows, 70 epochs) took "
              "under a minute. Evaluation used the stratified seed-42 split of Section 4.3: 33,891 "
              "training images (expanded to 203,346 rows by augmentation) and 8,473 held-out test "
              "images. Table 6.1 records the setup; all numbers in this chapter are produced by "
              "train/train.py (shipped model) except the per-epoch curves of Section 6.2, whose "
              "replication protocol is stated there.")
    table_caption(doc, 6, "Experimental Setup")
    add_table(doc, ["Item", "Value"], [
        ["Dataset", "Hemg/Indian_sign_language_dataset (Hugging Face) [12]"],
        ["Images (usable / total)", f"{META['nUsable']:,} / {META['nImages']:,} (381 no-hand images dropped)"],
        ["Classes", "35 (1–9, A–Z)"],
        ["Split", "Stratified 80/20, seed 42 → train 33,891 · test 8,473"],
        ["Training rows after augmentation", "203,346 (×4 rotation/scale/jitter + mirrored copies)"],
        ["Model", "MLP 127–256–128–35, ReLU, Adam (lr 1×10⁻³), 70 epochs"],
        ["Extraction hardware/time", "2 CPU cores; ≈24 ms/image/worker; ≈10 min total"],
        ["Inference", "Browser JavaScript from model.json (1.5 MB); MediaPipe Tasks 0.10.14"],
    ], col_widths=[2.2, 4.1], font=10.5)

    heading(doc, "6.2", "Training and Validation Performance")
    para(doc, "scikit-learn's MLPClassifier does not expose per-epoch history from a single fit(), so "
              "Figure 6.1 comes from a replication run included with the report "
              "(assets/replication_curves.py): the identical augmented training matrix, "
              "hyperparameters, and seed as the shipped model, fitted epoch-by-epoch with "
              "warm_start and evaluated after each epoch on the training fold and the untouched "
              "test fold. The replication's final validation accuracy (99.95%) matches the shipped "
              "model's test accuracy, confirming the curves describe the same learning process. "
              "Accuracy rises steeply within roughly the first ten epochs and saturates near 100% "
              "training / 99.9% validation; both losses approach zero without a validation upturn, "
              "indicating no overfitting trend within 70 epochs on this split. (If per-epoch history "
              "of the original single fit is required, it was not saved by train.py — this "
              "replication is the genuine, labelled substitute, not a fabricated curve.)")
    figure(doc, "curves", 6, "Training and Validation Accuracy and Loss Curves (replication run, Section 6.2)")

    heading(doc, "6.3", "Performance Evaluation Metrics")
    para(doc, "Table 6.2 gives overall held-out performance of the shipped model; Table 6.3 gives "
              "per-class precision, recall, and F1-score from metrics.json. Overall test accuracy "
              "is 99.95% (4 errors in 8,473). No class falls below 99.5% recall.")
    table_caption(doc, 6, "Overall Classification Performance (held-out test set)")
    rep = METRICS["report"]
    macro = rep.get("macro avg", {})
    add_table(doc, ["Metric", "Value"], [
        ["Test accuracy", f"{META['testAccuracy']*100:.2f}%  (4 errors / 8,473)"],
        ["Train accuracy", f"{META['trainAccuracy']*100:.2f}%"],
        ["Macro-average precision", f"{macro.get('precision', 0)*100:.2f}%"],
        ["Macro-average recall", f"{macro.get('recall', 0)*100:.2f}%"],
        ["Macro-average F1-score", f"{macro.get('f1-score', 0)*100:.2f}%"],
        ["Mirrored-test accuracy (other hand)", f"{META['mirroredTestAccuracy']*100:.2f}%"],
    ], col_widths=[2.6, 3.7], font=11)
    table_caption(doc, 6, "Per-Class Precision, Recall and F1-Score (held-out test set)")
    rows = []
    for lab in LABELS:
        r = rep[lab]
        rows.append([lab, f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1-score']:.4f}", int(r["support"])])
        if len(rows) == 18:
            add_table(doc, ["Class", "Precision", "Recall", "F1-Score", "Support"], rows, font=9.5)
            rows = []
    if rows:
        add_table(doc, ["Class", "Precision", "Recall", "F1-Score", "Support"], rows, font=9.5)

    heading(doc, "6.4", "Confusion Matrix")
    para(doc, "Figure 6.2 shows the confusion matrix of the shipped model.json on the held-out "
              "test set (recomputed from the exported weights; values match metrics.json). Only "
              "four of 8,473 test images are misclassified: A→G, C→J, B→O, and Q→P (true → "
              "predicted), visible as the four off-diagonal entries in an otherwise "
              "perfectly diagonal matrix. These residual confusions involve hand configurations "
              "whose normalised landmarks nearly coincide; with temporal voting in live mode, a "
              "single-frame confusion of this kind is additionally filtered before a letter can "
              "enter a sentence.")
    figure(doc, "confusion", 6, "Confusion Matrix on the Held-out Test Set", width=5.8)

    heading(doc, "6.5", "Comparative Analysis")
    para(doc, "Table 6.4 compares the shipped model against harder variants of the same held-out "
              "set: mirrored signs (other-hand performance) and strongly augmented copies "
              "(rotation, scale, and doubled/tripled landmark jitter applied to test vectors "
              "after training). Table 6.5 places the system qualitatively against the surveyed "
              "literature; accuracy percentages from other papers are not reproduced because their "
              "tasks, vocabularies, and datasets differ and are therefore not directly comparable "
              "— inventing a numeric ranking across incompatible benchmarks would be misleading.")
    table_caption(doc, 6, "Robustness Evaluation on the Held-out Test Set")
    add_table(doc, ["Evaluation condition", "Accuracy", "Errors / 8,473"], [
        ["Clean held-out test set", f"{META['testAccuracy']*100:.2f}%", "4"],
        ["Mirrored test set (other hand / selfie mirror)", f"{META['mirroredTestAccuracy']*100:.2f}%", "2"],
        ["Augmented: rotation ±25°, scale, jitter σ=0.02", f"{META['robustnessAugTestAccuracy']*100:.2f}%", "6"],
        ["Augmented: rotation ±35°, scale, jitter σ=0.03", "99.30%", "59"],
    ], col_widths=[2.8, 1.5, 1.9], font=10.5)
    figure(doc, "comparison", 6, "Robustness Comparison on the Held-out Test Set", width=5.6)
    table_caption(doc, 6, "Comparison with Existing Approaches")
    add_table(doc, ["Approach", "Reported basis", "Relation to SignVision"], [
        ["Image CNNs [4], [5]", "Isolated-sign image datasets", "SignVision replaces pixels with landmarks for invariance; Das et al.'s pose-feature finding supports this choice"],
        ["Continuous SLT [2], [3]", "PHOENIX continuous-signing corpora", "Different task (fluent translation); SignVision targets the alphabet prerequisite"],
        ["Landmark Transformers [6]", "MediaPipe landmark sequences", "Same representation principle; SignVision uses a static-sign MLP for browser speed"],
        ["Sensor/glove systems (surveyed in 2.2)", "Instrumented gloves / markers", "Rejected: cost and intrusiveness unsuitable for classrooms"],
        ["Proposed SignVision", "42,745 ISL images → landmarks; 8,473 held-out", "99.95% clean / 99.98% mirrored / 99.93% augmented-±25°; runs in browser, no server"],
    ], col_widths=[1.8, 1.9, 2.6], font=9.5)

    heading(doc, "6.6", "Visualization of Results")
    para(doc, "The visual evidence is distributed as follows: Figure 6.1 (training/validation "
              "curves) shows rapid convergence without an overfitting upturn; Figure 6.2 (confusion "
              "matrix) shows errors confined to four isolated cells; Figure 6.3 (robustness bars) "
              "shows accuracy remaining above 99.3% even under ±35° rotation with tripled tracker "
              "noise; Figures 5.1–5.2 and Appendix C show the running application producing a "
              "100%-confidence prediction with tracked landmarks for a real dataset photograph. "
              "Browser spot checks recorded during development (Appendix B) additionally verified "
              "mirrored photographs and chart tap-to-zoom crops through the actual web UI.")

    heading(doc, "6.7", "Discussion of Results")
    para(doc, "The results support the central hypothesis of Section 4.1: normalised hand-landmark "
              "geometry is a sufficient and highly learnable representation for the ISL manual "
              "alphabet. Three findings stand out. First, held-out accuracy of 99.95% with no class "
              "below 99.5% recall shows the representation separates even similar signs (including "
              "the two-handed configurations present in 45% of the data). Second, mirrored-test "
              "accuracy (99.98%) proves the mirror augmentation achieved handedness invariance — "
              "essential in a classroom where both left- and right-handed students sign, and where "
              "selfie cameras mirror the image. Third, graceful degradation under strong synthetic "
              "perturbation (99.30% at ±35° with σ=0.03 jitter, roughly triple the training noise) "
              "suggests the decision boundaries have margin rather than memorising exact coordinates. "
              "Practically, inference cost is negligible beside the tracker, so the system runs "
              "smoothly on ordinary hardware and preserves privacy by construction.")

    heading(doc, "6.8", "Limitations of the Proposed System")
    for b in [
        ("Near-duplicate optimism. ", "A random split of a photograph dataset contains near-identical frames of the same sign sessions, so 99.95% is an optimistic estimate for entirely new signers, rooms, and cameras. The augmented/mirrored evaluations mitigate but do not eliminate this concern; a signer-disjoint evaluation would be stricter and is recommended future work."),
        ("Alphabet scope. ", "The system recognises static letters and digits only. Continuous ISL — movement, signing-space location, facial grammar, and co-articulation between signs — is not modelled, so fluent conversation still requires word-level sequence recognition (Chapter 7)."),
        ("Tracker dependence. ", "If MediaPipe cannot resolve a hand (too small in frame, occluded, motion-blurred, strong back-light, or a photograph of a screen/chart at small scale), no prediction is possible. The UI detects and explains this state, and tap-to-zoom helps chart photographs, but tiny chart symbols remain fundamentally hard input."),
        ("Regional variation. ", "ISL signs vary by region and school. The model encodes the dataset's standard forms; the documented fine-tuning pipeline (README) addresses local adaptation but requires collecting representative photographs."),
        ("Deployment dependencies. ", "First load needs internet for the MediaPipe WASM runtime (the landmark model itself is local), and camera use requires a secure context (HTTPS or localhost)."),
    ]:
        bullet(doc, b[1], bold_prefix=b[0])

# ----------------------------------------------------------------------
# CHAPTER 7
# ----------------------------------------------------------------------
def chapter7(doc):
    chapter(doc, 7, "Conclusion and Future Scope")
    heading(doc, "7.1", "Conclusion")
    para(doc, "SignVision addresses a concrete communication barrier faced by deaf and mute students "
              "in Indian colleges by recognising ISL alphabet signs and numbers from a live camera "
              "or an uploaded photograph and converting them into readable, speakable text. By "
              "classifying MediaPipe hand landmarks — wrist-centred and size-normalised — instead of "
              "raw pixels, the system achieves 99.95% accuracy on 8,473 held-out test images, "
              "99.98% on mirrored other-hand signs, and 99.93% under strong augmentation, while "
              "running entirely in the browser with no backend and no private data leaving the "
              "device. Temporal voting, confidence display, sentence building, and text-to-speech "
              "turn single-frame classification into a usable classroom communication aid. All "
              "objectives of Section 1.4 are met at the alphabet level, with limitations stated "
              "honestly in Section 6.8.")
    heading(doc, "7.2", "Major Contributions")
    for t in [
        "A reproducible end-to-end ISL alphabet recognition pipeline — dataset download, landmark extraction for 42,745 images, landmark-space augmentation, MLP training, JSON export — with numerical proof that browser inference matches the trained model (parity < 10⁻⁶).",
        "Empirical demonstration that a compact MLP (127–256–128–35) over normalised two-hand landmarks reaches 99.95% held-out accuracy, with either-hand invariance (99.98% mirrored) obtained through feature-space mirror augmentation.",
        "A privacy-preserving browser application combining live camera and photo input, tap-to-zoom chart reading, temporal voting, sentence building, and Indian-English text-to-speech, requiring no server or specialised hardware.",
        "Honest evaluation methodology: untouched test fold, per-class metrics, confusion matrix, mirrored and strongly augmented robustness tests, and explicit documentation of the near-duplicate caveat — rather than a bare accuracy claim.",
    ]:
        bullet(doc, t)
    heading(doc, "7.3", "Future Enhancements")
    for t in [
        "Word-level and continuous ISL: collect or reuse ISLRTC dictionary videos [7], extract landmark sequences, and train a sequence model (LSTM or Transformer in the spirit of [2], [3], [6]) so that common words and short phrases are recognised as units rather than spelled letter by letter.",
        "Signer-disjoint evaluation and local fine-tuning: record photographs of the target college's own deaf students signing, add them (with the documented folder-to-parquet conversion) to training, and measure accuracy on held-out students rather than held-out photographs.",
        "Two-way communication: add a text/speech-to-ISL-avatar or reference-sign playback mode so hearing users can also respond visually, using licensed ISL reference media.",
        "Robustness hardening: detection-confidence adaptation for low light, explicit handling of occluded second hands, and on-screen hand-size guidance that verifies the hand fills enough of the frame before voting.",
        "Packaging: an installable Progressive Web App / offline-first bundle (vendoring the MediaPipe WASM runtime) so the tool works without internet after first load, plus Tamil/Kannada interface text for regional classrooms.",
    ]:
        bullet(doc, t)

# ----------------------------------------------------------------------
# REFERENCES (IEEE)
# ----------------------------------------------------------------------
def references(doc):
    p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(12)
    _set_run(p.add_run("REFERENCES"), 16, True)
    refs = [
        "K. Goyal and A. Singh, “Indian Sign Language Recognition System for Differently-able People,” Journal on Today's Ideas – Tomorrow's Technologies, 2014. DOI: 10.15415/jotitt.2014.22011.",
        "N. C. Camgoz, S. Hadfield, O. Koller, H. Ney, and R. Bowden, “Neural Sign Language Translation,” in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2018, pp. 8188–8197. DOI: 10.1109/CVPR.2018.00812.",
        "N. C. Camgoz, O. Koller, S. Hadfield, and R. Bowden, “Sign Language Transformers: Joint End-to-End Sign Language Recognition and Translation,” in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2020. DOI: 10.1109/CVPR42600.2020.01004.",
        "M. Malge, V. Deshmukh, and H. Kharpate, “Indian Sign Language Recognition,” International Journal of Science and Research (IJSR), 2022. DOI: 10.21275/SR22325125614.",
        "S. Das, S. K. Biswas, and B. Purkayastha, “Occlusion Robust Sign Language Recognition System for Indian Sign Language Using CNN and Pose Features,” Research Square preprint, 2023. DOI: 10.21203/rs.3.rs-2801772/v1.",
        "C. Luna-Jimenez, A. Gil-Martin, R. Kleinlein, D. San-Segundo, and F. Fernandez-Martinez, “Interpreting Sign Language Recognition using Transformers and MediaPipe Landmarks,” in Proc. Int. Conf. Multimodal Interaction (ICMI), 2023. DOI: 10.1145/3577190.3614143.",
        "Indian Sign Language Research and Training Centre (ISLRTC), “Indian Sign Language Dictionary,” Government of India Open Data Portal. [Online]. Available: https://data.gov.in",
        "Google AI Edge, “Hand Landmarker — MediaPipe Tasks,” Google AI for Developers documentation. [Online]. Available: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker",
        "Google Research, “MediaPipe Hands — On-device Real-time Hand Tracking,” MediaPipe documentation. [Online]. Available: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker",
        "I. Goodfellow, Y. Bengio, and A. Courville, Deep Learning. Cambridge, MA, USA: MIT Press, 2016.",
        "F. Chollet, Deep Learning with Python. New York, NY, USA: Manning, 2018.",
        "\"Hemg/Indian_sign_language_dataset,\" Hugging Face Datasets repository. [Online]. Available: https://huggingface.co/datasets/Hemg/Indian_sign_language_dataset",
        "F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011. (MLPClassifier documentation: https://scikit-learn.org/stable/modules/neural_networks.html)",
    ]
    for i, r in enumerate(refs, 1):
        para(doc, f"[{i}]  {r}", space_after=4)

# ----------------------------------------------------------------------
# APPENDICES + BIBLIOGRAPHY
# ----------------------------------------------------------------------
def appendices(doc):
    # Appendix A
    p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(12)
    _set_run(p.add_run("APPENDIX A: SOURCE CODE (IMPORTANT MODULES)"), 16, True)
    para(doc, "Excerpts below are verbatim from the project sources in isl-sign-vision/ (see the "
              "repository for complete files).")
    para(doc, "A.1  Feature extraction — train/extract.py (Python training side)", bold=True, space_before=8)
    code_block(doc, segment(os.path.join(PROJECT, "train", "extract.py"),
                            "def feats_from_hands", "def _worker", max_lines=22))
    para(doc, "A.2  Feature extraction and MLP forward pass — app.js (browser inference side)", bold=True, space_before=8)
    code_block(doc, segment(os.path.join(PROJECT, "app.js"), "function featsFromHands", "/* ---------- MLP", max_lines=24))
    code_block(doc, segment(os.path.join(PROJECT, "app.js"), "function predict(x)", "function topK", max_lines=24))
    para(doc, "A.3  Augmentation including mirror — train/train.py", bold=True, space_before=8)
    code_block(doc, segment(os.path.join(PROJECT, "train", "train.py"), "def mirror(X)", "def main", max_lines=20))
    para(doc, "A.4  Datasets and model export are driven by train/download_dataset.sh, "
              "train/extract.py and train/train.py as described in Sections 5.4–5.6; "
              "train/parity_check.js verifies browser/train parity (Appendix B).", italic=True)

    # Appendix B
    p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(12)
    _set_run(p.add_run("APPENDIX B: ADDITIONAL EXPERIMENTAL RESULTS"), 16, True)
    cu = EXP["curves"]
    table_caption(doc, 6, "Training History Snapshot (every 10 epochs, replication run)")
    rows = []
    for ep in [1, 10, 20, 30, 40, 50, 60, 70]:
        i = ep - 1
        rows.append([ep, f"{cu['train_acc'][i]:.4f}", f"{cu['val_acc'][i]:.4f}",
                     f"{cu['train_loss'][i]:.4f}", f"{cu['val_loss'][i]:.4f}"])
    # register under List-of-Tables key convention (Table 6.5 numbering continues)
    add_table(doc, ["Epoch", "Train Acc.", "Val. Acc.", "Train Loss", "Val. Loss"], rows, font=10.5)
    para(doc, "B.1  Browser/train parity check (train/parity_check.js, Node.js): all 200 test "
              "vectors reproduced scikit-learn probabilities with maximum absolute difference "
              "≈ 5×10⁻⁷ and identical argmax on every row — “PARITY OK”.", space_before=6)
    para(doc, "B.2  Browser end-to-end spot checks (headless Chromium, real MediaPipe Tasks "
              "runtime, dataset photographs through the upload UI): original photographs of "
              "signs A, B, K, 5, Z recognised 5/5 at 100% confidence; horizontally mirrored "
              "copies of the same photographs recognised 5/5 at 100%; an extended set "
              "(C, D, E, H, M, O, R, T, X, 3) recognised 9/10 (M read as S at 66% for that "
              "particular photograph). Live-camera path verified with a Chromium fake media "
              "device (correct “no hand” guidance, no page errors). An earlier build pairing "
              "training landmarks with the legacy browser tracker scored 3/5 on the same "
              "photographs, which motivated the unified Tasks model (Section 4.7).")
    para(doc, "B.3  Whole-chart photograph test: a 554×554 alphabet-chart image yielded zero "
              "detected hands at full frame (also at 2×/3× upscale) in Python, while zoomed "
              "single-symbol crops yielded detections at 70–100% confidence — the empirical "
              "basis for tap-to-zoom cropping (Sections 4.9, 6.8).")

    # Appendix C
    p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(12)
    _set_run(p.add_run("APPENDIX C: SAMPLE INPUT AND OUTPUT"), 16, True)
    para(doc, "C.1  Sample input: a dataset photograph of the ISL sign for “B” (128×128 source, "
              "uploaded through the web UI). Sample output: prediction “B” at 100% confidence "
              "with the 21-landmark hand skeleton drawn over the image (Figure C.1). The same "
              "photograph mirrored horizontally — simulating the other hand or a selfie camera — "
              "is likewise predicted “B” at 100%.")
    figure(doc, "shot_upload", "C", "Sample Output: Image-Upload Prediction for Sign “B”")
    figure(doc, "shot_report", "C", "Sample Output: Model Report Section (live accuracy from model.json)")
    para(doc, "C.2  Live-mode sample behaviour (verified with a fake camera device in headless "
              "Chromium): with no hand in frame the application displays “No hand found — bring "
              "your hand closer (fill half the frame), palm to camera, well lit” and does not "
              "alter the sentence; with a hand held steady, agreeing confident frames lock the "
              "letter into the sentence builder after ≈12 frames.")

    # Bibliography
    p = doc.add_paragraph(); p.paragraph_format.page_break_before = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(12)
    _set_run(p.add_run("BIBLIOGRAPHY"), 16, True)
    bib = [
        "I. Goodfellow, Y. Bengio, and A. Courville, Deep Learning. Cambridge, MA, USA: MIT Press, 2016.",
        "F. Chollet, Deep Learning with Python. New York, NY, USA: Manning, 2018.",
        "C. M. Bishop, Pattern Recognition and Machine Learning. New York, NY, USA: Springer, 2006.",
        "J. VanderPlas, Python Data Science Handbook. Sebastopol, CA, USA: O'Reilly, 2016.",
        "F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
        "Google AI Edge, “Hand Landmarker (MediaPipe Tasks),” developer documentation. [Online]. Available: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker",
        "Google, “MediaPipe Tasks Vision — JavaScript API (@mediapipe/tasks-vision).” [Online]. Available: https://www.npmjs.com/package/@mediapipe/tasks-vision",
        "MDN Web Docs, “Web Speech API,” Mozilla. [Online]. Available: https://developer.mozilla.org/en-US/docs/Web/API/Web_Speech_API",
        "Hugging Face, “Hemg/Indian_sign_language_dataset.” [Online]. Available: https://huggingface.co/datasets/Hemg/Indian_sign_language_dataset",
        "Indian Sign Language Research and Training Centre (ISLRTC), Indian Sign Language Dictionary resources via data.gov.in. [Online]. Available: https://data.gov.in",
    ]
    for b in bib:
        para(doc, b, space_after=4)

# ----------------------------------------------------------------------
# Main assembly
# ----------------------------------------------------------------------
def main():
    global FIGS
    paths = build_diagrams()
    FIGS = {
        "system": (paths["system"], ""), "training": (paths["training"], ""),
        "preprocessing": (paths["preprocessing"], ""), "model": (paths["model"], ""),
        "inference": (paths["inference"], ""), "curves": (paths["curves"], ""),
        "confusion": (paths["confusion"], ""), "comparison": (paths["comparison"], ""),
        "shot_hero": (os.path.join(ASSETS, "screenshot_hero.png"), ""),
        "shot_upload": (os.path.join(ASSETS, "screenshot_upload.png"), ""),
        "shot_report": (os.path.join(ASSETS, "screenshot_report.png"), ""),
    }
    doc = Document()
    # default Normal style = academic defaults
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"; st.font.size = Pt(12)
    st.paragraph_format.line_spacing = 1.5
    st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    setup_cover_section(doc)
    cover_page(doc)
    new_section(doc, numbering_fmt="upperRoman", restart=1)     # preliminary, i..
    preliminary(doc)
    new_section(doc, numbering_fmt="decimal", restart=1)        # main body, 1..
    chapter1(doc)
    chapter2(doc)
    chapter3(doc)
    chapter4(doc)
    chapter5(doc)
    chapter6(doc)
    chapter7(doc)
    references(doc)
    appendices(doc)
    doc.core_properties.title = TITLE
    doc.core_properties.author = "Siddesh V M (1SI24AD403)"
    doc.save(OUT)
    print("saved", OUT)
    print("figures:", FIG_COUNT, "tables:", TABLE_NO)

if __name__ == "__main__":
    main()

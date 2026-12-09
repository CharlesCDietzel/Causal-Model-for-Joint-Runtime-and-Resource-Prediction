#!/usr/bin/env python3
"""Build the 12-minute TCPP talk: presentation/TCPP_presentation.pptx.

    uv run --no-project --with python-pptx --with xlsxwriter python presentation/build_deck.py

The results slides (11-13), the takeaway slide (14) and the backup slides
(15-16) read presentation/results.json, the final evaluation of 2026-12-08;
slide 17 shows results/evaluation-scores/figures-final/size_by_job.png.
Colors and fonts come from the deck's theme
(Cambria headings, Calibri body), so Design > Variants restyles everything.
"""
import json
import re
import uuid
import zipfile
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE, MSO_THEME_COLOR
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
OUT = HERE / "TCPP_presentation.pptx"
RESULTS = json.loads((HERE / "results.json").read_text())

# ----------------------------------------------------------------- theme --
THEME = {
    "name": "TCPP",
    "head": "Cambria",
    "body": "Calibri",
    "colors": {
        "dk1": "1F2A30",      # body text
        "lt1": "FFFFFF",      # background
        "dk2": "15303D",      # dark slides
        "lt2": "EEF2F4",      # card tint
        "accent1": "D9532B",  # ember: memory pressure, TCPP
        "accent2": "1F7A8C",  # teal: structure, headings
        "accent3": "8A97A0",  # gray: baselines, arrows
        "accent4": "E9A23B",  # amber: highlights on dark slides
        "accent5": "4F6470",  # slate: secondary text
        "accent6": "C9D4DA",  # light rules and outlines
        "hlink": "1F7A8C",
        "folHlink": "D9532B",
    },
}
T = MSO_THEME_COLOR
TEXT, BG, DARK, LIGHT = T.TEXT_1, T.BACKGROUND_1, T.TEXT_2, T.BACKGROUND_2
EMBER, TEAL, GRAY, AMBER, SLATE, RULE = (T.ACCENT_1, T.ACCENT_2, T.ACCENT_3,
                                         T.ACCENT_4, T.ACCENT_5, T.ACCENT_6)
TIER_COLORS = [SLATE, TEAL, EMBER, DARK]

SW, SH = 13.333, 7.5          # 16:9 canvas, inches
M = 0.6                       # side margin
CW = SW - 2 * M               # content width
I = Inches

# ------------------------------------------------------------- helpers --


def set_color(fmt, c):
    if isinstance(c, str):
        fmt.rgb = RGBColor.from_string(c)
    else:
        fmt.theme_color = c


def box(sl, x, y, w, h, fill=None, line=None, lw=1.0, shape=MSO_SHAPE.RECTANGLE,
        radius=0.08, dash=False, name=None):
    s = sl.shapes.add_shape(shape, I(x), I(y), I(w), I(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        set_color(s.fill.fore_color, fill)
    if line is None:
        s.line.fill.background()
    else:
        s.line.width = Pt(lw)
        set_color(s.line.color, line)
        if dash:
            s.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


TOKEN = re.compile(r"(\*\*|\{_[^}]*\}|\{\^[^}]*\})")


def _runs(text, base):
    """Split 'a **bold** M{_e}' into styled runs (bold toggles, sub/superscripts)."""
    bold, out = base["bold"], []
    for tok in TOKEN.split(text):
        if not tok:
            continue
        if tok == "**":
            bold = not bold
        elif tok.startswith("{_"):
            out.append((tok[2:-1], dict(base, bold=bold, baseline=-25000)))
        elif tok.startswith("{^"):
            out.append((tok[2:-1], dict(base, bold=bold, baseline=30000)))
        else:
            out.append((tok, dict(base, bold=bold)))
    return out


def _style_run(r, o):
    f = r.font
    f.size = Pt(o["size"])
    f.bold = o["bold"]
    f.italic = o["italic"]
    set_color(f.color, o["color"])
    if o["font"] == "head":
        f.name = "+mj-lt"
    if o.get("baseline"):
        r._r.get_or_add_rPr().set("baseline", str(o["baseline"]))


ALIGN = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}
ANCHOR = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}


def _fill_paragraph(p, spec, base):
    if isinstance(spec, str):
        spec = {"t": spec}
    o = dict(base)
    o.update({k: v for k, v in spec.items() if k in base})
    p.alignment = ALIGN[spec.get("align", base["align"])]
    if spec.get("after", base["after"]):
        p.space_after = Pt(spec.get("after", base["after"]))
    if spec.get("before"):
        p.space_before = Pt(spec["before"])
    if spec.get("bullet"):
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(I(0.22))))
        pPr.set("indent", str(-int(I(0.22))))
        bc = etree.SubElement(pPr, qn("a:buClr"))
        sc = etree.SubElement(bc, qn("a:schemeClr"))
        sc.set("val", spec.get("bullet_color", "accent3"))
        etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
        etree.SubElement(pPr, qn("a:buChar")).set("char", "•")
    for txt, ro in _runs(spec["t"], o):
        r = p.add_run()
        r.text = txt
        _style_run(r, ro)


def text(sl, x, y, w, h, paras, size=14, color=TEXT, bold=False, italic=False,
         font="body", align="l", anchor="t", after=0, margin=0.0, name=None):
    """Text box; paras is a string or a list of strings / dicts (t, size, color,
    bold, italic, font, align, bullet, after, before)."""
    tb = sl.shapes.add_textbox(I(x), I(y), I(w), I(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = I(margin)
    tf.vertical_anchor = ANCHOR[anchor]
    base = dict(size=size, color=color, bold=bold, italic=italic, font=font,
                align=align, after=after)
    if isinstance(paras, (str, dict)):
        paras = [paras]
    for i, spec in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        _fill_paragraph(p, spec, base)
    if name:
        tb.name = name
    return tb


def badge(sl, x, y, d, label, fill=TEAL, color=BG, size=16, name=None):
    s = box(sl, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL, name=name)
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    _style_run(r, dict(size=size, bold=True, italic=False, color=color, font="body"))
    return s


def arrow(sl, x1, y1, x2, y2, color=GRAY, w=1.75, name=None):
    c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(x1), I(y1), I(x2), I(y2))
    c.line.width = Pt(w)
    set_color(c.line.color, color)
    tail = etree.SubElement(c.line._get_or_add_ln(), qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    if name:
        c.name = name
    return c


def slide_number(sl, dark=False):
    tb = sl.shapes.add_textbox(I(SW - M - 0.6), I(7.0), I(0.6), I(0.3))
    tb.name = "Slide number"
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    fld = etree.SubElement(p._p, qn("a:fld"))
    fld.set("id", "{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}")
    fld.set("type", "slidenum")
    rPr = etree.SubElement(fld, qn("a:rPr"))
    rPr.set("lang", "en-US")
    rPr.set("sz", "1100")
    sf = etree.SubElement(etree.SubElement(rPr, qn("a:solidFill")), qn("a:schemeClr"))
    sf.set("val", "accent6" if dark else "accent5")
    etree.SubElement(fld, qn("a:t")).text = str(len(prs.slides))


def title(sl, txt, dark=False, width=CW):
    t = sl.shapes.title
    t.left, t.top, t.width, t.height = I(M), I(0.45), I(width), I(0.75)
    t.text_frame.text = txt
    _style_run(t.text_frame.paragraphs[0].runs[0],
               dict(size=36, bold=True, italic=False, color=BG if dark else TEXT, font="head"))


def dark_background(sl):
    sl.background.fill.solid()
    sl.background.fill.fore_color.theme_color = DARK


# --------------------------------------------------------------- deck --

prs = Presentation()
prs.slide_width, prs.slide_height = I(SW), I(SH)

# Title Only layout (index 5): title at the content margin, left aligned,
# Cambria 36 bold, so new slides added in PowerPoint match the built ones.
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
for lay in (prs.slide_layouts[5], prs.slide_layouts[1]):
    ph = lay.placeholders[0]
    ph.left, ph.top, ph.width, ph.height = I(M), I(0.45), I(CW), I(0.75)
    txBody = ph._element.find(qn("p:txBody"))
    new_lst = etree.fromstring(
        f'<a:lstStyle xmlns:a="{A_NS}"><a:lvl1pPr algn="l"><a:defRPr sz="3600" b="1">'
        '<a:solidFill><a:schemeClr val="tx1"/></a:solidFill><a:latin typeface="+mj-lt"/>'
        "</a:defRPr></a:lvl1pPr></a:lstStyle>")
    old = txBody.find(qn("a:lstStyle"))
    if old is not None:
        txBody.replace(old, new_lst)
    else:
        txBody.insert(1, new_lst)
    bp = txBody.find(qn("a:bodyPr"))
    for k in ("lIns", "tIns", "rIns", "bIns"):
        bp.set(k, "0")
    bp.set("anchor", "ctr")
body_ph = prs.slide_layouts[1].placeholders[1]
body_ph.left, body_ph.top, body_ph.width, body_ph.height = I(M), I(1.5), I(CW), I(5.2)

L_TITLE, L_TITLE_ONLY = prs.slide_layouts[0], prs.slide_layouts[5]
SECTIONS = []          # (name, first slide index)


def new_slide(section=None, layout=None):
    sl = prs.slides.add_slide(layout or L_TITLE_ONLY)
    if section:
        SECTIONS.append((section, len(prs.slides) - 1))
    return sl


# ============================================================ 1 Title ==
sl = new_slide("Opening", L_TITLE)
dark_background(sl)
t = sl.shapes.title
t.left, t.top, t.width, t.height = I(0.8), I(1.5), I(7.6), I(2.6)
t.text_frame.text = "Causal Modeling for Joint Runtime and Resource Prediction"
t.text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM
t.text_frame.margin_left = t.text_frame.margin_right = 0
t.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
_style_run(t.text_frame.paragraphs[0].runs[0],
           dict(size=42, bold=True, italic=False, color=BG, font="head"))
st = sl.placeholders[1]
st.left, st.top, st.width, st.height = I(0.8), I(4.35), I(7.6), I(1.4)
tf = st.text_frame
tf.margin_left = tf.margin_right = 0
tf.vertical_anchor = MSO_ANCHOR.TOP
_fill_paragraph(tf.paragraphs[0], {"t": "Tiered Causal Performance Prediction (TCPP)"},
                dict(size=22, color=AMBER, bold=True, italic=False, font="body", align="l", after=10))
_fill_paragraph(tf.add_paragraph(), {"t": "Charles Dietzel  ·  CS 555 Research Project"},
                dict(size=16, color=RULE, bold=False, italic=False, font="body", align="l", after=0))
# Motif: the four tiers as a stack of chips.
tiers = ["Configuration", "Data volumes", "Resource state", "Outcomes"]
for i, name in enumerate(tiers):
    y = 1.45 + i * 1.2
    box(sl, 9.2, y, 3.33, 0.75, fill=BG, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        radius=0.2, name=f"Tier chip {i}")
    badge(sl, 9.32, y + 0.125, 0.5, str(i), fill=TIER_COLORS[i], size=15)
    text(sl, 9.98, y, 2.45, 0.75, [{"t": f"Tier {i}", "size": 11, "color": SLATE},
                                   {"t": name, "size": 16, "bold": True}], anchor="m")
    if i < 3:
        arrow(sl, 10.865, y + 0.79, 10.865, y + 1.16, color=RULE, w=2)
slide_number(sl, dark=True)
sl.notes_slide.notes_text_frame.text = (
    "[~0:20] Hi, I'm Charles. My project asks a practical question for anyone who runs "
    "a cluster: before a job runs, can we predict how long it will take and how much of "
    "each resource it needs, including for job sizes we've never run? My approach is "
    "called Tiered Causal Performance Prediction, or TCPP. The four tiers on the right "
    "are the structure of the model, and we'll come back to them.")

# ========================================================== 2 Problem ==
sl = new_slide("Problem and background")
title(sl, "Clusters must size jobs they have never run")
box(sl, M, 1.5, 5.0, 5.15, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05,
    name="Question card")
text(sl, M + 0.35, 1.85, 4.3, 4.6, [
    {"t": "A new job arrives.", "size": 16, "color": SLATE, "after": 6},
    {"t": "How many machines and how much memory should it get, and how long will it take?",
     "size": 24, "font": "head", "after": 18},
    {"t": "It has never run at full scale", "bullet": True, "after": 8},
    {"t": "Only small, cheap profiling runs are affordable", "bullet": True, "after": 8},
    {"t": "Operators need runtime **and** resource use, together", "bullet": True},
], size=16, name="Question")
cards = [
    ("Heterogeneous hardware",
     "Different jobs bottleneck on different parts: cores, memory, disk, network or GPU."),
    ("Too little vs. too much",
     "Under-allocate and the job fails or crawls; over-allocate and other jobs wait."),
    ("Performance cliffs",
     "At a memory limit, data spills to disk or is recomputed. K-Means ran 1.7–3× slower."),
    ("Tiny training runs",
     "Profiling uses a few % of the input, so predictions must extrapolate far."),
]
cw, chh, gx = (CW - 5.0 - 0.4 - 0.3) / 2, (5.15 - 0.3) / 2, M + 5.0 + 0.4
for i, (hd, desc) in enumerate(cards):
    cx, cy = gx + (i % 2) * (cw + 0.3), 1.5 + (i // 2) * (chh + 0.3)
    box(sl, cx, cy, cw, chh, fill=BG, line=RULE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        radius=0.06, name=f"Difficulty {i + 1}")
    badge(sl, cx + 0.25, cy + 0.27, 0.5, str(i + 1), fill=EMBER if i == 2 else TEAL)
    text(sl, cx + 0.9, cy + 0.22, cw - 1.1, 0.6, hd, size=17, bold=True, anchor="m")
    text(sl, cx + 0.25, cy + 0.98, cw - 0.5, chh - 1.15, desc, size=16)
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "[~0:50] Here's the setting. A user submits a job, maybe a new Spark analytics job "
    "or a training run, and the cluster has to decide what to give it. Ideally we'd know "
    "the runtime and resource use for each candidate allocation, but the job has never "
    "run at full size, and we can only afford a few small test runs.\n"
    "Four things make this hard. Hardware varies, and different jobs bottleneck on "
    "different components. Allocation errors cost in both directions. Performance is not "
    "smooth: when a job hits a memory limit it changes behavior. In our measurements "
    "K-Means ran 1.7 to 3 times slower under memory pressure. And the test runs are tiny, "
    "so whatever model we fit has to extrapolate a long way.")

# ===================================================== 3 Spark memory ==
sl = new_slide()
title(sl, "Running out of memory changes Spark's behavior")
text(sl, M, 1.45, 6.8, 0.4, "How Spark runs a job", size=17, bold=True, color=TEAL)
stages = [("Stage 1", "scan input"), ("Stage 2", "aggregate"), ("Stage 3", "write output")]
for i, (s1, s2) in enumerate(stages):
    x = M + i * 2.5
    box(sl, x, 1.95, 1.8, 0.75, fill=LIGHT, line=RULE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        radius=0.12, name=f"Spark stage {i + 1}")
    text(sl, x, 1.95, 1.8, 0.75, [{"t": s1, "bold": True}, {"t": s2, "size": 13, "color": SLATE}],
         size=15, align="c", anchor="m")
    if i < 2:
        arrow(sl, x + 1.85, 2.325, x + 2.45, 2.325)
        text(sl, x + 1.8, 2.37, 0.7, 0.3, "shuffle", size=11, color=SLATE, align="c")
text(sl, M, 2.9, 6.8, 0.6,
     "Each stage runs one task per data partition on N = m·e·c{_e} task slots, "
     "so n{_k} tasks take about n{_k}/N **waves**.", size=15)
for j in range(12):
    first = j < 8
    box(sl, M + j * 0.42, 3.62, 0.34, 0.34, fill=TEAL if first else LIGHT,
        line=None if first else TEAL, lw=1.25, name=f"Task {j + 1}")
text(sl, M, 4.0, 3.3, 0.3, "wave 1: N = 8 slots busy", size=12, color=SLATE)
text(sl, M + 8 * 0.42, 4.0, 1.8, 0.3, "wave 2", size=12, color=SLATE)
text(sl, M, 4.5, 6.8, 0.4, "Executor memory (heap M{_e})", size=17, bold=True, color=TEAL)
segs = [("Reserved", 0.95, GRAY, BG), ("Execution", 2.25, TEAL, BG),
        ("Storage", 2.25, SLATE, BG), ("User", 1.35, RULE, TEXT)]
x = M
for lab, w, fc, tc in segs:
    box(sl, x, 4.98, w - 0.04, 0.6, fill=fc, name=f"Heap: {lab}")
    text(sl, x, 4.98, w - 0.04, 0.6, lab, size=14, bold=True, color=tc, align="c", anchor="m")
    x += w
text(sl, M + 0.95, 5.65, 4.5, 0.75, [
    "Unified pool U{_e} = f{_spark} · (M{_e} − 300 MiB)",
    {"t": "f{_spark} = 0.6 by default; execution and storage share it", "size": 13,
     "color": SLATE}], size=14)
# Right: what happens when the pool fills.
box(sl, 7.85, 1.45, SW - M - 7.85, 5.2, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
    radius=0.05, name="Regime card")
rx, rw = 8.2, SW - M - 8.2 - 0.35
text(sl, rx, 1.7, rw, 0.45, "When the pool fills up", size=19, bold=True)
text(sl, rx, 2.3, rw, 1.0, [
    {"t": "Execution full → **spill**", "size": 16, "after": 2},
    "Sorts and aggregations write their buffers to disk, then merge them back."], size=14)
text(sl, rx, 3.35, rw, 1.0, [
    {"t": "Storage full → **evict**", "size": 16, "after": 2},
    "Cached partitions are dropped, then recomputed or reread from disk."], size=14)
text(sl, rx, 4.3, rw, 0.85, "1.7–3×", size=50, bold=True, color=EMBER, font="head",
     anchor="m")
text(sl, rx, 5.12, rw, 0.55, "K-Means slowdown at ρ = 1.5–3 on 8 machines",
     size=14, color=SLATE)
text(sl, rx, 5.7, rw, 0.7, "Small, memory-rich profiling runs never enter either regime.",
     size=15, bold=True, italic=True)
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "[~1:00] Quick background, since not everyone works with Spark. A Spark job is a DAG "
    "of stages separated by shuffles. Each stage runs one task per data partition on N "
    "slots: machines times executors times cores. So a stage runs in waves.\n"
    "Each executor's heap holds a unified memory pool, by default 60% of the heap after "
    "a 300 MiB reserve, shared by execution memory (hash tables, sort buffers) and storage "
    "memory (cached data).\n"
    "When the pool fills, two things happen. Execution spills buffers to disk, and storage "
    "evicts cached partitions that later have to be recomputed or reread. Both change "
    "runtime sharply; for K-Means at full size we measured 1.7 to 3x, and 4.9x with a 5 GiB "
    "heap. And neither ever happens in the "
    "small, memory-rich runs you'd normally use for profiling.")

# ======================================================= 4 Prior work ==
sl = new_slide()
title(sl, "Prior work covers pieces of the problem")
cols = ["Runtime", "Resource use", "Runtime at resource limits",
        "Extrapolates to larger scale", "Multi-machine scaling"]
x0, aw, ew = M, 2.75, 2.95
capw = (CW - aw - ew) / len(cols)
hy, hh, rh = 1.45, 0.85, 0.63
text(sl, x0, hy, aw, hh, "Approach", size=14, bold=True, color=SLATE, anchor="b")
text(sl, x0 + aw, hy, ew, hh, "Examples", size=14, bold=True, color=SLATE, anchor="b")
for j, c in enumerate(cols):
    text(sl, x0 + aw + ew + j * capw, hy, capw, hh, c, size=13, bold=True, color=SLATE,
         align="c", anchor="b")
F, P, N = "full", "part", "none"
rows = [
    ("Scaling-law models", "Ernest, Bell, PerfOrator", [F, N, N, P, F]),
    ("Historical / collaborative", "C3O, Bellamy, Enel", [F, N, N, N, F]),
    ("Memory predictors", "Tsai et al., Ruya, KS+", [N, F, P, P, F]),
    ("GPU predictors", "DNNPerf, TraPPM, GPUMemNet", [F, F, N, P, N]),
    ("Causal performance model", "Unicorn", [F, P, N, P, N]),
    ("TCPP (this work)", "Tiered SCM + scaling laws", [F, F, F, F, F]),
]
for i, (ap, ex, marks) in enumerate(rows):
    y = hy + hh + 0.1 + i * rh
    last = i == len(rows) - 1
    if last:
        box(sl, x0, y + 0.04, CW, rh - 0.08, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
            radius=0.15, name="TCPP row")
    else:
        ln = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(x0), I(y + rh), I(x0 + CW),
                                     I(y + rh))
        ln.line.width = Pt(0.75)
        set_color(ln.line.color, RULE)
        ln.name = f"Row rule {i + 1}"
    text(sl, x0 + 0.15, y, aw - 0.15, rh, ap, size=15, bold=True, anchor="m")
    text(sl, x0 + aw, y, ew, rh, ex, size=14, color=SLATE, anchor="m")
    for j, mk in enumerate(marks):
        cx = x0 + aw + ew + j * capw + capw / 2
        cy = y + rh / 2
        col = EMBER if last else TEAL
        if mk == F:
            box(sl, cx - 0.13, cy - 0.13, 0.26, 0.26, fill=col, shape=MSO_SHAPE.OVAL,
                name=f"{ap}: {cols[j]}: yes")
        elif mk == P:
            box(sl, cx - 0.13, cy - 0.13, 0.26, 0.26, fill=BG, line=col, lw=2,
                shape=MSO_SHAPE.OVAL, name=f"{ap}: {cols[j]}: partly")
        else:
            box(sl, cx - 0.12, cy - 0.015, 0.24, 0.03, fill=RULE,
                name=f"{ap}: {cols[j]}: no")
ly = hy + hh + 0.1 + len(rows) * rh + 0.2
box(sl, x0, ly + 0.07, 0.2, 0.2, fill=TEAL, shape=MSO_SHAPE.OVAL, name="Legend: yes")
text(sl, x0 + 0.28, ly, 1.3, 0.34, "addressed", size=12, color=SLATE, anchor="m")
box(sl, x0 + 1.6, ly + 0.07, 0.2, 0.2, fill=BG, line=TEAL, lw=2, shape=MSO_SHAPE.OVAL,
    name="Legend: partly")
text(sl, x0 + 1.88, ly, 1.3, 0.34, "partly", size=12, color=SLATE, anchor="m")
box(sl, x0 + 2.85, ly + 0.155, 0.2, 0.03, fill=RULE, name="Legend: no")
text(sl, x0 + 3.13, ly, 1.6, 0.34, "not addressed", size=12, color=SLATE, anchor="m")
text(sl, x0 + 4.8, ly, CW - 4.8, 0.34,
     "Our reading of each line of work's stated limitations", size=12, color=SLATE,
     italic=True, align="r", anchor="m")
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "[~0:50] There's a lot of prior work, in four main lines. Scaling-law models like "
    "Ernest fit a formula in input size and machine count from small runs. They're cheap, "
    "but they predict runtime only, and they extrapolate poorly when behavior changes "
    "with scale. Historical approaches such as C3O and Bellamy learn from other users' "
    "runs; that data is biased by how users pick configurations, and it doesn't help a "
    "truly new job. Memory predictors estimate memory but not what memory scarcity does "
    "to runtime. GPU predictors model one GPU, not scaling across GPUs or machines. "
    "Unicorn is the one causal performance model; it learns its structure from data and "
    "doesn't target distributed scaling.\n"
    "TCPP's claim: a structural causal model plus mechanism-based scaling laws, predicting "
    "runtime and resources jointly for distributed jobs.\n"
    "(Ratings summarize the limitations discussed in the report's related-work section.)")

# ========================================================= 5 Key idea ==
sl = new_slide()
title(sl, "Key idea: treat memory pressure as a cause")
text(sl, M, 1.4, CW, 0.65,
     "**Why correlation fails:** a model fit only to memory-rich runs extrapolates "
     "smoothly, straight past the cliff.", size=17)
cwid = (CW - 0.4) / 2
# Left card: SCMs.
box(sl, M, 2.2, cwid, 4.45, fill=BG, line=RULE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
    radius=0.05, name="SCM card")
text(sl, M + 0.3, 2.4, cwid - 0.6, 0.45, "Structural causal models", size=19, bold=True,
     color=TEAL)
nodes = [("x", "config"), ("V", "volumes"), ("ρ", "pressure"), ("T", "runtime")]
for i, (sym, lab) in enumerate(nodes):
    nx = M + 0.55 + i * 1.4
    badge(sl, nx, 3.05, 0.62, sym, fill=TIER_COLORS[i], size=18)
    text(sl, nx - 0.3, 3.72, 1.22, 0.3, lab, size=12, color=SLATE, align="c")
    if i < 3:
        arrow(sl, nx + 0.67, 3.36, nx + 1.35, 3.36)
text(sl, M + 0.3, 4.2, cwid - 0.6, 2.35, [
    {"t": "Each variable is set by its parents: Y{_i} = f{_i}(parents, noise)",
     "bullet": True, "after": 8},
    {"t": "Intervention **do(x)**: fix the configuration, then run the graph forward",
     "bullet": True, "after": 8},
    {"t": "Answers “what happens if I run it this way?”, not “what correlated with runtime?”",
     "bullet": True},
], size=15)
# Right card: memory pressure.
rx0 = M + cwid + 0.4
box(sl, rx0, 2.2, cwid, 4.45, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05,
    name="Pressure card")
text(sl, rx0 + 0.3, 2.4, cwid - 0.6, 0.45, "Memory pressure sets the regime", size=19,
     bold=True, color=EMBER)
text(sl, rx0 + 0.3, 2.95, cwid - 0.6, 0.45,
     "ρ = memory demand ÷ available memory = (a·W + C) / U{_e}", size=15)
for i, (lab, cap) in enumerate([("Full-size run", 1.4), ("Profiling run", 0.35)]):
    yy = 3.65 + i * 0.7
    text(sl, rx0 + 0.3, yy, 1.5, 0.45, lab, size=14, bold=True, anchor="m")
    box(sl, rx0 + 1.85, yy + 0.06, 2 * cap, 0.33, fill=EMBER, name=f"{lab}: demand")
    box(sl, rx0 + 1.85, yy, cap, 0.45, line=TEXT, lw=2, dash=True, name=f"{lab}: capacity")
    pill = box(sl, rx0 + 4.75, yy + 0.04, 0.8, 0.37, fill=DARK,
               shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5, name=f"{lab}: rho")
    text(sl, rx0 + 4.75, yy + 0.04, 0.8, 0.37, "ρ = 2", size=14, bold=True, color=BG,
         align="c", anchor="m")
text(sl, rx0 + 0.3, 5.0, cwid - 0.6, 0.3,
     "Dashed box = available memory; bar = demand; a = tasks at once per executor", size=12, color=SLATE)
text(sl, rx0 + 0.3, 5.4, cwid - 0.6, 1.15, [
    {"t": "Same ρ, same regime, at a fraction of the cost.", "bold": True, "after": 4},
    "Profiling shrinks Spark's memory fraction to reach ρ ≈ 0.8, 1.25, 2 and 4 "
    "on one-machine runs of under a minute."], size=15)
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "[~1:00] Why do existing models miss these cliffs? If every training run fits in "
    "memory, the model learns a relationship that holds only in that regime, and it "
    "extrapolates smoothly right past the cliff.\n"
    "TCPP uses a structural causal model. Each variable is a function of its causal "
    "parents, and a question like 'what if I run with this configuration?' is an "
    "intervention, do(x): set the configuration and push it forward through the graph.\n"
    "The key insight is that what determines the regime isn't input size itself but "
    "memory pressure: memory demand over available memory. A small run with "
    "proportionally less memory has the same pressure, and so the same spill or eviction "
    "behavior, at a tiny fraction of the cost. So TCPP deliberately shrinks Spark's memory "
    "fraction during profiling to hit pressures of 0.8, 1.25, 2 and 4.")

# ========================================================= 6 Skeleton ==
sl = new_slide("TCPP")
title(sl, "TCPP's four-tier causal skeleton")
tw, tg = 2.65, (CW - 4 * 2.65) / 3
tier_vars = [
    ("Configuration", ["Input size s, data traits d", "Job parameters p",
                       "Machines m, machine type h", "Executor cores and memory M{_e}, "
                       "fraction f{_spark}", "Co-location load L",
                       "GPU: count, batch, sharding"]),
    ("Data volumes", ["Stage input, shuffle and output volumes V{_k}", "Task count n{_k}",
                      "Cached data C",
                      {"t": "Set by s, d, p only, never by machines or memory",
                       "italic": True, "color": SLATE, "before": 6}]),
    ("Resource state", ["Working set W{_k}", "Memory pressure ρ{_k}", "Spill S{_k}",
                        "GC share g{_k}", "Recomputed share r{_k}", "GPU memory pressure"]),
    ("Outcomes", ["Stage runtime T{_k}", "Job runtime T", "CPU utilization",
                  "Peak memory M{_peak}", "Memory requirement M{_req}",
                  "GPU step time, OOM risk"]),
]
for i, (nm, items) in enumerate(tier_vars):
    x = M + i * (tw + tg)
    box(sl, x, 1.45, tw, 0.8, fill=TIER_COLORS[i], shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        radius=0.12, name=f"Tier {i} header")
    text(sl, x, 1.45, tw, 0.8, [{"t": f"Tier {i}", "size": 12}, {"t": nm, "bold": True}],
         size=18, color=BG, align="c", anchor="m")
    box(sl, x, 2.35, tw, 3.3, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05,
        name=f"Tier {i} variables")
    paras = [dict(it, bullet=False) if isinstance(it, dict) else
             {"t": it, "bullet": True, "after": 5} for it in items]
    text(sl, x + 0.15, 2.5, tw - 0.3, 3.05, paras, size=15)
    if i < 3:
        arrow(sl, x + tw + 0.06, 1.85, x + tw + tg - 0.06, 1.85, w=2.25)
rules = [
    "**Acyclic by tier.** Edges only point to higher tiers, so do(x) is one forward pass.",
    "**Physics, not data.** Machines and memory never change what a job computes.",
    "**Open where unknown.** Tier-2 edges are left to constrained causal discovery.",
]
rw3 = (CW - 0.6) / 3
for i, r in enumerate(rules):
    x = M + i * (rw3 + 0.3)
    box(sl, x, 5.85, rw3, 0.85, fill=BG, line=RULE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        radius=0.1, name=f"Skeleton rule {i + 1}")
    text(sl, x + 0.2, 5.85, rw3 - 0.4, 0.85, r, size=14, anchor="m")
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "[~1:00] Here's the model's structure. Tier 0 is the configuration: input size and "
    "data traits, job parameters, machines, executor memory and so on. Tier 1 is data "
    "volumes per stage: input, shuffle, output, and task counts. Tier 2 is resource "
    "state: working set, memory pressure, spill, GC, recomputation. Tier 3 is outcomes: "
    "stage and job runtime, CPU use, peak memory, and the memory requirement.\n"
    "Variables are per stage, k: a Spark stage, or a phase of a GPU training step.\n"
    "Three rules shape the graph. Edges only point up-tier, so intervening on the "
    "configuration is just a forward pass. Machines and memory can't change what a job "
    "computes, so they never point into volumes (that's why adaptive query execution is "
    "disabled). And edges among the Tier-2 mediators are left open for constrained "
    "discovery with the PC algorithm, which needs about 30 jobs; until then TCPP uses "
    "this default skeleton.")

# ======================================================== 7 Equations ==
sl = new_slide()
title(sl, "Most equations encode known mechanisms")
text(sl, M, 1.4, CW, 0.4,
     "**Stage runtime:** Ernest's input-over-machines model, extended to each stage's "
     "volumes, waves and memory regime", size=15)
terms = [("Overhead", 1.35, SLATE, "θ{_0} + θ{_w}"), ("Per task", 1.25, SLATE, "w·θ{_t}"),
         ("Compute", 2.3, TEAL, "w·θ{_1}·v"), ("Recompute", 1.75, EMBER, "θ{_r}·r·v"),
         ("Spill", 1.75, EMBER, "w·θ{_4}·S / B{_disk}"),
         ("Remote shuffle", 1.95, TEAL, "w·θ{_5}·V{_sh} / B{_net}"),
         ("Coordination", CW - 10.35, SLATE, "θ{_2} log m + θ{_3} m")]
x = M
for lab, w, c, eq in terms:
    box(sl, x, 1.9, w - 0.04, 0.62, fill=c, name=f"Runtime term: {lab}")
    text(sl, x, 1.9, w - 0.04, 0.62, lab, size=14, bold=True, color=BG, align="c",
         anchor="m")
    text(sl, x, 2.57, w - 0.04, 0.35, eq, size=13, color=SLATE, align="c")
    x += w
text(sl, M, 2.97, CW, 0.35,
     "Ember terms are zero in memory-rich runs: exactly what ordinary small profiling "
     "runs never show.", size=13, italic=True, color=SLATE)
kinds = [
    ("Accounting identities", "fixed, never learned",
     ["Memory pool, pressure, waves, job makespan, GPU state bytes",
      "True by construction, so they cost no data"]),
    ("Known scaling laws", "chosen from term libraries",
     ["Volume power laws, Ernest's terms, ring all-reduce",
      "Forward-chaining selection: fit on smaller runs, score on the largest"]),
    ("Regime functions", "found by symbolic regression",
     ["Spill amount and GC share, which have no published form",
      "Dimensionless inputs; must rise with ρ; complexity ≤ 15"]),
]
kw = (CW - 0.6) / 3
for i, (hd, sub, items) in enumerate(kinds):
    x = M + i * (kw + 0.3)
    box(sl, x, 3.5, kw, 2.35, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05,
        name=f"Equation kind {i + 1}")
    badge(sl, x + 0.25, 3.72, 0.5, str(i + 1), fill=[SLATE, TEAL, EMBER][i])
    text(sl, x + 0.9, 3.68, kw - 1.05, 0.6,
         [{"t": hd, "size": 17, "bold": True}, {"t": sub, "size": 13, "color": SLATE}],
         anchor="m")
    text(sl, x + 0.25, 4.45, kw - 0.5, 1.3,
         [{"t": it, "bullet": True, "after": 6} for it in items], size=15)
text(sl, M, 6.05, CW, 0.6,
     "Forms are shared per operator type (join, sort, scan…) across jobs; the plausible "
     "forms are kept and stacked, so intervals widen where they disagree.", size=14)
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "[~1:00] What goes on the edges? As much known mechanism as possible. Stage runtime "
    "extends Ernest's model: scheduling overhead and warm-up, per-task cost, compute per "
    "byte, recomputing evicted cache, spill write and reread, remote shuffle reads, and "
    "Ernest's coordination terms in machine count. The ember terms are the memory-regime "
    "terms, which are zero in every memory-rich run.\n"
    "Equations come in three kinds. Accounting identities are just true: the memory pool "
    "size, pressure, waves, the makespan along the stage DAG. Known scaling laws come from "
    "term libraries, and the form is picked by forward-chaining validation: train on the "
    "smaller runs and score on the largest, which favors forms that extrapolate. Spill and "
    "GC have no published form, so TCPP finds them with symbolic regression (PySR), "
    "constrained to dimensionless inputs and forms that increase with pressure.\n"
    "Forms are learned per operator type across jobs, so a new job reuses them, and when "
    "several forms fit, all are kept and stacked, so uncertainty grows where they "
    "disagree.")

# ========================================================= 8 Workflow ==
sl = new_slide()
title(sl, "From ~30 cheap runs to predictions with intervals")
steps = [
    ("Profile", [
        {"t": "**Phase A** · 1 machine, 14–19 runs", "after": 1},
        {"t": "3 small inputs, then shrunk memory: ρ ≈ 0.8 → 4 at 4 heap sizes",
         "color": SLATE, "after": 7},
        {"t": "**Phase B** · 12–15 runs", "after": 1},
        {"t": "D-optimal mix of 1–8% on 2, 4 and 8 machines, each twice", "color": SLATE,
         "after": 7},
        {"t": "**Phase C** · optional", "after": 1},
        {"t": "Not needed in this evaluation", "color": SLATE}]),
    ("Discover forms", [
        {"t": "Pool runs across jobs by **operator type**: join, sort, scan, iteration…",
         "bullet": True, "after": 7},
        {"t": "Pick each node's form from its term library or symbolic regression",
         "bullet": True, "after": 7},
        {"t": "New jobs reuse the forms of the operators they combine", "bullet": True}]),
    ("Fit", [
        {"t": "Node by node, in graph order: least squares, robust and censored fits",
         "bullet": True, "after": 7},
        {"t": "Every task is an observation, so ~12 parameters per stage stay identifiable",
         "bullet": True, "after": 7},
        {"t": "Noise model from residuals and replicate runs", "bullet": True}]),
    ("Query", [
        {"t": "Intervene: do(x)", "bullet": True, "after": 7},
        {"t": "1,000 forward passes with sampled noise", "bullet": True, "after": 7},
        {"t": "Median, p95 and 90% interval for every outcome", "bullet": True, "after": 7},
        {"t": "Guard flags outside the profiled range", "bullet": True}]),
]
sw4, sg = 2.8, (CW - 4 * 2.8) / 3
for i, (hd, body) in enumerate(steps):
    x = M + i * (sw4 + sg)
    box(sl, x, 1.45, sw4, 3.95, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05,
        name=f"Step {i + 1}: {hd}")
    badge(sl, x + 0.2, 1.65, 0.55, str(i + 1), fill=EMBER if i == 0 else TEAL, size=17)
    text(sl, x + 0.88, 1.65, sw4 - 1.0, 0.55, hd, size=19, bold=True, anchor="m")
    text(sl, x + 0.2, 2.4, sw4 - 0.4, 2.9, body, size=14)
    if i < 3:
        arrow(sl, x + sw4 + 0.03, 1.925, x + sw4 + sg - 0.03, 1.925, w=2)
stats = [("26–34", 1.6, "profiling runs per job, at ≤ 8% of full input"),
         ("≤ 1.2", 1.25, "node-hours of profiling per job"),
         ("0", 0.45, "changes to job code: a Spark listener records everything")]
for i, (num, nw, lab) in enumerate(stats):
    x = M + i * (rw3 + 0.3)
    text(sl, x, 5.7, nw, 0.9, num, size=36, bold=True, color=EMBER, font="head",
         anchor="m")
    text(sl, x + nw + 0.15, 5.7, rw3 - nw - 0.15, 0.9, lab, size=15, anchor="m")
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "[~1:00] End to end, TCPP has four steps. First, profiling. Phase A runs on one "
    "machine: three small input fractions with plenty of memory, then the largest of "
    "those again with shrunken memory, at four heap sizes, to reach the spill and "
    "eviction regimes. Phase B adds multi-machine runs, picked by D-optimal design as in "
    "Ernest, so the machine-count terms are identifiable; here each was run twice. Phase "
    "C can add runs where uncertainty is highest; we didn't need it.\n"
    "Second, form discovery, pooled across jobs by operator type. Third, the fit: each "
    "node is fitted on its observed parents in graph order. Treating each task as an "
    "observation keeps the dozen or so parameters per stage identifiable from a few runs. "
    "Fourth, queries: intervene, run a thousand forward passes, report medians and "
    "intervals.\n"
    "In total, 26 to 34 runs per job, all at 8% of the input or less, at most 1.2 "
    "node-hours each, and no changes to the job's code. (Implementation: ~17k lines of "
    "Python on JAX/NumPyro, plus a Scala SparkListener. A joint NUTS fit is implemented "
    "but did not converge, so the results use the modular fit.)")

# ========================================================== 9 Queries ==
sl = new_slide()
title(sl, "Questions become interventions on the graph")
queries = [
    ("Runtime and memory under config x?", "One forward pass under do(x)"),
    ("Smallest memory that won't slow it down?",
     "Bisect M{_e} to within 5% of unlimited memory; never below ρ = 1 or the OOM floor"),
    ("Cheapest configuration meeting deadline D?",
     "Search machine type, m and M{_e}; keep p95 runtime ≤ D; minimize median cost"),
    ("What does changing one setting do?",
     "Paired do(x{_2}) − do(x{_1}) on shared posterior draws"),
    ("Why is it slow?", "Split each stage time into its terms; report the dominant one"),
    ("Largest batch that fits on the GPU?",
     "Solve the GPU memory equation for batch size, with a 10% margin"),
]
qh, qgap, qw = 0.77, 0.1, 8.0
for i, (q, a) in enumerate(queries):
    y = 1.45 + i * (qh + qgap)
    box(sl, M, y, qw, qh, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12,
        name=f"Query {i + 1}")
    text(sl, M + 0.2, y, 3.55, qh, q, size=15, bold=True, anchor="m")
    text(sl, M + 3.95, y, qw - 4.15, qh, a, size=14, anchor="m")
gx0 = M + qw + 0.35
box(sl, gx0, 1.45, SW - M - gx0, 6 * qh + 5 * qgap, fill=DARK,
    shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05, name="Guard flags card")
text(sl, gx0 + 0.3, 1.7, SW - M - gx0 - 0.6, 4.8, [
    {"t": "Guard flags", "size": 19, "bold": True, "color": AMBER, "after": 4},
    {"t": "Each answer also says when not to trust it:", "color": RULE, "after": 10},
    {"t": "Input over 10× the largest profiled run", "bullet": True, "after": 8},
    {"t": "Predicted ρ > 1, but no profiled run got there", "bullet": True, "after": 8},
    {"t": "Unseen machine type or parameter", "bullet": True, "after": 8},
    {"t": "A node fell back to its reference form", "bullet": True, "after": 8},
    {"t": "Plausible forms disagree, so run Phase C here", "bullet": True},
], size=15, color=BG)
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "[~0:40] Because it's a causal model, TCPP answers more than 'predict runtime from "
    "features'. Every question is an intervention plus forward passes: runtime and memory "
    "for a configuration; the smallest memory that doesn't slow the job, by bisection, "
    "but never below the point where it starts to spill or the floor where it runs out of "
    "memory, because the runtime model has no profiled runs to trust down there; "
    "the cheapest configuration that meets a deadline at the 95th percentile; the effect "
    "of changing one setting, as a paired difference that cancels most parameter "
    "uncertainty; why a job is slow, by decomposing stage time into its terms; and the "
    "largest GPU batch that fits.\n"
    "Each answer also carries guard flags, for example when a query predicts memory "
    "pressure above 1 but no profiling run ever reached that regime.")

# ======================================================= 10 Eval setup ==
sl = new_slide("Evaluation")
title(sl, "Evaluation: three splits and a memory sweep")
qw2, qh2 = (CW - 0.3) / 2, 2.45
quads = [
    ("Testbed", [
        "Chameleon Cloud: 8 compute_zen5_grado nodes (AMD EPYC 4545P, 16 cores, "
        "64 GiB, NVMe)",
        "4 executors × 4 cores per node; generous heap 9.1 GiB",
        "164 profiling runs, then 94 test runs after the freeze: 2.6 hours, 22 SU"]),
    ("Workloads", [
        "**Iterative ML, cached:** K-Means, logistic regression",
        "**Shuffle-heavy:** TPC-DS query 25, PageRank",
        "**Control:** Sort",
        "Full size: 130 GiB of points, a 103 GiB graph, TPC-DS at scale factor 100"]),
    ("Baselines", [
        "**Runtime:** Ernest, Bell, C3O, Bellamy, black-box GBM; the best single method "
        "per split",
        "**Peak memory:** KS+, Ruya",
        "Baselines and their settings frozen before any test run"]),
    ("Splits", [
        "**Interpolation:** held-out grid points, ≤ 8% of full input",
        "**Size extrapolation:** train ≤ 8%, test 16–100%",
        "**Regime extrapolation:** test runs past ρ = 1, at ≥ 16%",
        "**Memory sweep:** bisect the heap to find each job's memory requirement",
        {"t": "Not run in time: machine-type transfer, cold start, GPU", "italic": True,
         "color": SLATE}]),
]
for i, (hd, items) in enumerate(quads):
    x, y = M + (i % 2) * (qw2 + 0.3), 1.45 + (i // 2) * (qh2 + 0.3)
    box(sl, x, y, qw2, qh2, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05,
        name=f"Setup: {hd}")
    text(sl, x + 0.3, y + 0.2, qw2 - 0.6, 0.45, hd, size=18, bold=True, color=TEAL)
    text(sl, x + 0.3, y + 0.72, qw2 - 0.6, qh2 - 0.85,
         [dict(it, bullet=True, after=4) if isinstance(it, dict) else
          {"t": it, "bullet": True, "after": 4} for it in items], size=14)
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "[~0:50] The evaluation ran on Chameleon Cloud, on eight AMD EPYC nodes. Workloads "
    "were chosen where baselines should struggle (iterative ML with caching, "
    "shuffle-heavy SQL and graph jobs), plus Sort as a control where Ernest-style models "
    "already do well.\n"
    "Baselines are the published runtime predictors plus a black-box gradient-boosted "
    "model as a correlational control; for each split we compare against whichever single "
    "baseline does best over the whole split. The baselines and their settings were "
    "frozen before any test run was collected, and every test run came after the freeze: "
    "94 of them in one 2.6-hour run.\n"
    "Three splits each test one claim: interpolation; extrapolating from 8% of the input "
    "to 100%; and extrapolating into the memory regime past rho = 1. The memory sweep "
    "measures each job's true memory requirement by bisecting the heap. Machine-type "
    "transfer, cold start and the GPU experiments were planned but didn't fit in the time.")


# ---------------------------------------------------------- chart helper --
def column_chart(sl, x, y, w, h, cats, series, colors, ymax=None, title_text=None,
                 label_fmt='0"%"', name=None):
    cd = CategoryChartData()
    cd.categories = cats
    for nm, vals in series:
        cd.add_series(nm, vals)
    gf = sl.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, I(x), I(y), I(w), I(h), cd)
    if name:
        gf.name = name
    ch = gf.chart
    ch.has_title = bool(title_text)
    if title_text:
        ch.chart_title.text_frame.text = title_text
        r = ch.chart_title.text_frame.paragraphs[0].runs[0]
        r.font.size = Pt(14)
        r.font.bold = True
        r.font.color.theme_color = TEXT
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(12)
    ch.font.size = Pt(12)
    ch.font.color.theme_color = TEXT
    plot = ch.plots[0]
    plot.gap_width = 70
    plot.overlap = -10
    for s, c in zip(plot.series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.theme_color = c
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = label_fmt
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(11)
    va = ch.value_axis
    va.minimum_scale = 0
    if ymax:
        va.maximum_scale = ymax
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor.from_string(THEME["colors"]["accent6"])
    va.major_gridlines.format.line.width = Pt(0.75)
    va.format.line.fill.background()
    va.tick_labels.number_format = '0"%"'
    va.tick_labels.number_format_is_linked = False
    va.tick_labels.font.size = Pt(12)
    va.has_title = True
    va.axis_title.text_frame.text = "Runtime MAPE"
    va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
    va.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(12)
    ca.format.line.color.rgb = RGBColor.from_string(THEME["colors"]["accent6"])
    return gf


def cell(c, txt, size=12, bold=False, color=TEXT, fill=None, align="l", italic=False):
    c.margin_left = c.margin_right = I(0.06)
    c.margin_top = c.margin_bottom = I(0.03)
    c.vertical_anchor = MSO_ANCHOR.MIDDLE
    if fill is None:
        c.fill.background()
    else:
        c.fill.solid()
        set_color(c.fill.fore_color, fill)
    p = c.text_frame.paragraphs[0]
    p.alignment = ALIGN[align]
    for t_, o in _runs(txt, dict(size=size, bold=bold, italic=italic, color=color,
                                  font="body")):
        r = p.add_run()
        r.text = t_
        _style_run(r, o)


def table(sl, x, y, cols, rows, row_h=0.45, head_h=0.45, size=13, bold_first_col=True,
          bold_col=None, name=None):
    """cols: [(header, width)]; rows: lists of strings. Column 0 left, others centered."""
    gt = sl.shapes.add_table(len(rows) + 1, len(cols), I(x), I(y),
                             I(sum(w for _, w in cols)), I(head_h + row_h * len(rows)))
    if name:
        gt.name = name
    tb = gt.table
    for j, (h, w) in enumerate(cols):
        tb.columns[j].width = I(w)
        cell(tb.cell(0, j), h, size=size, bold=True, color=BG, fill=DARK,
             align="l" if j == 0 else "c")
    tb.rows[0].height = I(head_h)
    for i, row in enumerate(rows, start=1):
        tb.rows[i].height = I(row_h)
        f = LIGHT if i % 2 == 0 else BG
        for j, v in enumerate(row):
            cell(tb.cell(i, j), v, size=size, fill=f, align="l" if j == 0 else "c",
                 bold=(j == 0 and bold_first_col) or j == bold_col)
    return gt


pct = lambda v: f"{v:.1f}%"

# ========================================================= 11 Results ==
rm = RESULTS["runtime_mape_by_split"]
splits = [("interpolation", "Interpolation"), ("size_extrapolation", "Size extrap."),
          ("regime_extrapolation", "Regime extrap.")]


def margin(tcpp, base):
    """'29% lower' or '12% higher': TCPP's error relative to the baseline's."""
    d = round(100 * (1 - tcpp / base))
    return f"{d}% lower" if d >= 0 else f"{-d}% higher"


sl = new_slide()
title(sl, "Results: runtime error by split")
cw11 = 6.6
column_chart(sl, M, 1.45, cw11, 4.5,
             [f"{lab} ({rm[k]['runs']} runs)" for k, lab in splits],
             [("TCPP", [rm[k]["tcpp"] for k, _ in splits]),
              ("Best baseline", [rm[k]["best_baseline"] for k, _ in splits])],
             (EMBER, GRAY), ymax=25, label_fmt='0.0"%"', name="Runtime MAPE chart")
tx = M + cw11 + 0.35
tcols = [("Split", 1.3), ("TCPP", 0.8), ("Best baseline", 1.4), ("TCPP's error", 1.68)]
table(sl, tx, 1.45, tcols,
      [[lab, pct(rm[k]["tcpp"]), f"{pct(rm[k]['best_baseline'])} {rm[k]['baseline_name']}",
        margin(rm[k]["tcpp"], rm[k]["best_baseline"])] for k, lab in splits],
      row_h=0.6, size=13, bold_col=3, name="Runtime comparison table")
text(sl, tx, 1.45 + 0.45 + 3 * 0.6 + 0.2, sum(w for _, w in tcols), 1.8, [
    {"t": "**Regime:** " + margin(rm["regime_extrapolation"]["tcpp"],
                                  rm["regime_extrapolation"]["best_baseline"])
     + ", the smallest margin: on jobs that barely slow down past ρ = 1, Ernest is "
     "already close.", "after": 6},
    {"t": "Best baseline = the single method with the lowest error over the whole split, "
     "from Ernest, Bell, C3O, Bellamy and a black-box GBM, all frozen before evaluation.",
     "color": SLATE, "size": 12}], size=14)
box(sl, M, 6.1, CW, 0.8, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.15,
    name="Headline box")
text(sl, M + 0.3, 6.1, CW - 0.6, 0.8, "**Headline:** " + RESULTS["runtime_headline"],
     size=16, anchor="m", name="Runtime headline")
slide_number(sl)
ri, rs, rr = (rm[k] for k in ("interpolation", "size_extrapolation",
                              "regime_extrapolation"))
sl.notes_slide.notes_text_frame.text = (
    "[~1:00] Here are the runtime results, each split on runs collected after the freeze, "
    "against the best baseline of that split.\n"
    f"In interpolation TCPP is at {pct(ri['tcpp'])}, against {pct(ri['best_baseline'])} "
    f"for the best baseline, {ri['baseline_name']}: "
    f"{margin(ri['tcpp'], ri['best_baseline'])} error.\n"
    "Size extrapolation is the central claim: train only on runs at 8% of the input or "
    f"less and predict up to the full input, 12.5 times larger. TCPP is at "
    f"{pct(rs['tcpp'])} against {rs['baseline_name']}'s {pct(rs['best_baseline'])}, "
    f"{margin(rs['tcpp'], rs['best_baseline'])}, and no job is above "
    f"{RESULTS['size_worst_job']:.0f}%.\n"
    f"Past the memory limit TCPP is at {pct(rr['tcpp'])} against "
    f"{rr['baseline_name']}'s {pct(rr['best_baseline'])}, "
    f"{margin(rr['tcpp'], rr['best_baseline'])}. That's the smallest of the three "
    "margins: on jobs that barely slow down when memory runs short, Ernest's 'no penalty' "
    "guess is already close.\n"
    "On every split, each prediction is scaled by the model's own error on the nearest "
    "calm profiling run: same job and machine count, closest input size. That's the "
    "abduction step of a counterfactual query, so the structural model only has to "
    "predict what changes from that run.")

# ===================================================== 12 Per-job ======
pj = RESULTS["per_job_mape"]
jobs = ["K-Means", "Log. reg.", "TPC-DS q25", "PageRank", "Sort"]
sl = new_slide()
title(sl, "Per job: TCPP wins where behavior changes with scale")
hw = (CW - 0.4) / 2
for i, (k, ttl) in enumerate([("size_extrapolation", "Size extrapolation: train ≤ 8%, "
                                                     "test 16–100%"),
                              ("regime_extrapolation", "Regime extrapolation: past ρ = 1")]):
    column_chart(sl, M + i * (hw + 0.4), 1.4, hw, 4.15, jobs,
                 [("TCPP", pj[k]["tcpp"]), ("Ernest (best baseline)", pj[k]["ernest"])],
                 (EMBER, GRAY), ymax=70, title_text=ttl, name=f"Per-job chart: {k}")
ps, pr = pj["size_extrapolation"], pj["regime_extrapolation"]
f0 = lambda v: f"{v:.0f}%"
callouts = [
    ("K-Means", f"{f0(ps['tcpp'][0])} vs {f0(ps['ernest'][0])} extrapolating size; "
                f"{f0(pr['tcpp'][0])} vs {f0(pr['ernest'][0])} past ρ = 1. TCPP models the "
                "cache eviction that Ernest cannot see."),
    ("Smooth scalers", "Logistic regression, Sort, query 25: within a few points of Ernest "
                       "either way, on both extrapolation splits."),
    ("PageRank", f"{f0(ps['tcpp'][3])} vs {f0(ps['ernest'][3])} extrapolating size: its "
                 "spilling runs are underpredicted, mostly outside the interval."),
]
for i, (hd, body) in enumerate(callouts):
    x = M + i * (rw3 + 0.3)
    box(sl, x, 5.7, rw3, 1.15, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08,
        name=f"Per-job callout {i + 1}")
    text(sl, x + 0.2, 5.7, rw3 - 0.4, 1.15,
         [{"t": hd, "bold": True, "color": EMBER if i == 0 else TEAL, "after": 2}, body],
         size=14, anchor="m")
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "[~1:00] Broken down by job, the gain is where the evaluation plan predicted it. "
    "K-Means caches its points, and as the input grows the cache stops fitting and "
    "partitions are recomputed every iteration. Ernest extrapolates the small runs "
    f"smoothly and misses by {f0(ps['ernest'][0])}; TCPP models the eviction and is at "
    f"{f0(ps['tcpp'][0])}. Past the memory limit it's {f0(pr['tcpp'][0])} against "
    f"{f0(pr['ernest'][0])}. What's left on K-Means past the limit is garbage collection: "
    "with the heap full of cache it takes 20 to 48% of task time, and no profiling run "
    "came near that.\n"
    "On the smooth scalers (logistic regression, Sort and query 25) Ernest's formula is "
    "already right, and the two are within a few points either way. Query 25's spill "
    "cost had been fitted on tiny spills and blew up at full size; capping it at a few "
    "disk passes per byte took query 25 past the memory limit from 20% to "
    f"{f0(pr['tcpp'][2])}.\n"
    f"PageRank is behind Ernest extrapolating size, {f0(ps['tcpp'][3])} against "
    f"{f0(ps['ernest'][3])}: its full-size runs spill heavily, TCPP underpredicts them, and "
    "only 1 of 6 falls inside the interval.")

# ==================================================== 13 Results, mem ==
pm, nb = RESULTS["peak_memory_by_split"], RESULTS["no_baseline_results"]
split_names = {"interpolation": "interpolation", "size_extrapolation": "size extrapolation",
               "regime_extrapolation": "regime extrapolation"}
cards = [dict(key=f"peak_memory_{k}", value=margin(v["tcpp"], v["best_baseline"]),
              label=f"Peak-memory error, {split_names[k]}",
              status=f"TCPP {pct(v['tcpp'])} vs {v['baseline_name']} {pct(v['best_baseline'])}",
              beats=True)
         for k, v in pm.items() if not k.startswith("_")]
cards += [dict(c, status=c["detail"], beats=False) for c in nb]
sl = new_slide()
title(sl, "Results: peak memory and uncertainty")
sw3, sh3 = (CW - 0.6) / 3, 2.2
for i, c in enumerate(cards):
    x, y = M + (i % 3) * (sw3 + 0.3), 1.45 + (i // 3) * (sh3 + 0.3)
    box(sl, x, y, sw3, sh3, fill=BG, line=RULE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        radius=0.06, name=f"Stat: {c['key']}")
    text(sl, x + 0.3, y + 0.12, sw3 - 0.6, 0.8, c["value"],
         size=40 if len(c["value"]) <= 6 else 30, bold=True,
         color=EMBER if c["beats"] else SLATE, font="head", anchor="m",
         name=f"Value: {c['key']}")
    text(sl, x + 0.3, y + 0.95, sw3 - 0.6, 0.4, c["label"], size=15, bold=True)
    text(sl, x + 0.3, y + 1.52, sw3 - 0.6, 0.6, c["status"], size=13,
         color=TEAL if c["beats"] else SLATE, bold=c["beats"])
text(sl, M, 6.25, CW, 0.7, "**Takeaway:** " + RESULTS["memory_takeaway"], size=16,
     anchor="m", name="Memory takeaway")
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "[~1:00] Memory and uncertainty. Peak memory is the strongest result: on every split "
    "TCPP's error is 74 to 83% lower than the best memory baseline's. Past the memory "
    "limit it's 13% against 68% for KS+, and Ruya is above 100%.\n"
    "The bottom row has no baseline to compare against. The memory-requirement query is "
    f"off by a median {nb[0]['value']}. It never answers below the heap where memory "
    "pressure reaches 1 or below the floor where the job runs out of memory, since the "
    "runtime model has never seen a run there. K-Means is still about a quarter low: its "
    "slowdown below the knee is garbage collection, which profiling never reached.\n"
    "The baselines give point predictions only; TCPP gives intervals. They hold every "
    "interpolation run, which says they are a little wide there, and 80% of runs in both "
    "extrapolation splits, a little below the nominal 90%. The full "
    "Bayesian fit with NUTS didn't converge, so these intervals come from the point fit "
    "plus run-to-run noise, without parameter uncertainty.")

# ======================================================= 14 Takeaways ==
ch_hl = RESULTS["conclusion_headline"]
sl = new_slide("Wrap-up")
dark_background(sl)
title(sl, "Takeaways", dark=True)
points = [
    "**Causal structure + known mechanisms** leave few constants to learn, fitted from "
    "~30 small runs per job",
    "**Memory-shrink profiling** exposes the spill and eviction regimes that small runs "
    "normally hide",
    "**Extrapolation is where it pays:** "
    + margin(rm["size_extrapolation"]["tcpp"], rm["size_extrapolation"]["best_baseline"])
    + " error than the best baseline, with the largest gain on cached iterative ML",
]
for i, p in enumerate(points):
    y = 1.55 + i * 1.12
    badge(sl, M, y + 0.05, 0.55, str(i + 1), fill=EMBER, size=17)
    text(sl, M + 0.85, y, 6.0, 0.95, p, size=17, color=BG, anchor="t")
text(sl, M, 4.95, 6.85, 1.85, [
    {"t": "Limitations and next steps", "size": 16, "bold": True, "color": AMBER,
     "after": 4},
    {"t": "Profile at full heap occupancy: GC and disk-cache costs never showed up",
     "bullet": True, "after": 3},
    {"t": "Joint NUTS fit did not converge: badly scaled parameters",
     "bullet": True, "after": 3},
    {"t": "Not yet tested: machine-type transfer, cold start, GPU training",
     "bullet": True, "after": 3},
    {"t": "Query plans held fixed; one homogeneous 8-node cluster", "bullet": True},
], size=14, color=RULE)
hx = 8.0
box(sl, hx, 1.55, SW - M - hx, 3.3, fill=BG, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
    radius=0.05, name="Headline result card")
text(sl, hx + 0.3, 1.75, SW - M - hx - 0.6, 2.95, [
    {"t": "Headline result", "size": 15, "bold": True, "color": SLATE, "after": 8},
    {"t": ch_hl.replace("K-Means", "K\u2011Means"), "size": 21, "font": "head"},
], name="Headline result")
text(sl, hx, 5.3, SW - M - hx, 1.0, "Questions?", size=40, bold=True, color=BG,
     font="head", anchor="m")
slide_number(sl, dark=True)
sl.notes_slide.notes_text_frame.text = (
    "[~0:40] To wrap up: encoding causal structure and known mechanisms leaves very few "
    "constants to learn, so about 30 small runs per job suffice. Shrinking memory during "
    "profiling lets small runs show the regimes that full-size runs hit. And extrapolating "
    f"from 8% of the input to the full input, TCPP's error is "
    f"{margin(rs['tcpp'], rs['best_baseline'])} than the best baseline's, and "
    f"{margin(ps['tcpp'][0], ps['ernest'][0])} on K-Means.\n"
    "What's not there yet: small profiling runs never fill the heap, so garbage collection "
    "and disk-backed caches at full size are invisible to the fit, and that caps both the "
    "regime result and the memory-requirement query. Profiling some runs at full heap "
    "occupancy is the next step. The joint NUTS fit didn't converge, because its "
    "parameters span nine orders of magnitude; and machine-type transfer, cold start and "
    "GPU training are still untested. Thanks, happy to take questions.")

# ===================================================== 15 Backup =======
sl = new_slide("Backup")
title(sl, "Backup: every baseline")
ab, mb = RESULTS["all_baselines"], RESULTS["peak_memory_baselines"]
names = [("interpolation", "Interpolation"), ("size_extrapolation", "Size extrapolation"),
         ("regime_extrapolation", "Regime extrapolation")]
text(sl, M, 1.4, CW, 0.4, "Runtime MAPE", size=17, bold=True, color=TEAL)
table(sl, M, 1.85, [("Split", 2.7)] + [(c, (CW - 2.7) / 6) for c in ab["_columns"]],
      [[lab] + [pct(v) for v in ab[k]] for k, lab in names], bold_col=1,
      name="Runtime baselines table")
text(sl, M, 3.85, CW, 0.4, "Peak executor memory MAPE", size=17, bold=True, color=TEAL)
table(sl, M, 4.3, [("Split", 2.7)] + [(c, (CW - 2.7) / 6) for c in mb["_columns"]],
      [[lab] + [pct(v) for v in mb[k]] for k, lab in names], bold_col=1,
      name="Memory baselines table")
text(sl, M, 6.3, CW, 0.55,
     "Bellamy's test runs are at larger inputs or new memory settings than any training "
     "run, so it answers from its pretrained model. C3O's GBM-only and optimistic models, "
     "reported beside the set: 17–60%.", size=12, color=SLATE)
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "Backup for Q&A. Every frozen runtime baseline and every memory baseline on each "
    "split. The best baseline is chosen once per split, over all jobs, as frozen before "
    "evaluation.")

# ===================================================== 16 Backup =======
ms = RESULTS["memory_sweep"]
sl = new_slide()
title(sl, "Backup: memory sweep")
table(sl, M, 1.45, [(c, w) for c, w in zip(ms["_columns"], (2.4, 2.3, 1.6, 1.2))],
      ms["rows"], row_h=0.5, size=14, name="Memory sweep table")
text(sl, M + 7.9, 1.45, CW - 7.9, 4.5, [
    {"t": "How the knee is measured", "bold": True, "size": 16, "color": TEAL, "after": 6},
    {"t": "Full input on 8 machines, f{_spark} = 0.6", "bullet": True, "after": 5},
    {"t": "5 runs per job, bisecting the heap M{_e} in log scale", "bullet": True,
     "after": 5},
    {"t": "Knee: smallest heap within 5% of the generous runs' median runtime",
     "bullet": True, "after": 5},
    {"t": "A failed run counts as too slow", "bullet": True}], size=14)
text(sl, M, 4.65, 7.5, 1.9, [
    {"t": f"Median error {RESULTS['no_baseline_results'][0]['value']}. No baseline "
     "predicts the memory requirement.", "bold": True, "after": 6},
    {"t": "* Query 25's knee is at or below the smallest heap allowed (2.8 GiB), the floor "
     "TCPP now answers with. PageRank spills even at 40% with the largest heap a node "
     "allows, so its knee cannot be measured.", "size": 13, "color": SLATE}], size=15)
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "Backup for Q&A. The memory requirement is the smallest heap whose runtime stays "
    "within 5% of the runtime with generous memory. TCPP's answer is the largest of three: "
    "its runtime bisection, the heap where memory pressure reaches 1, and the floor below "
    "which the job runs out of memory. Below pressure 1 the runtime model has no profiled "
    "runs at full heap occupancy, so it isn't trusted there.\n"
    "K-Means is still about a quarter low: below its knee, garbage collection rises with "
    "the share of the heap the cache fills, and no profiling run filled it that far. "
    "Logistic regression's cache is MEMORY_AND_DISK, and the model treats rereading it "
    "from disk as free, so the bound at pressure 1 is conservative there rather than "
    "modelled: it asks for about a quarter more than needed.")

# ================================================ 17 Backup: sweep fig ==
FIGS = HERE.parent / "results" / "evaluation-scores" / "figures-final"
sl = new_slide()
title(sl, "Backup: memory sweep runs")
pic = sl.shapes.add_picture(str(FIGS / "sweep.png"), I(M), I(1.6), width=I(CW))
pic.name = "Memory sweep figure"
pic._element.nvPicPr.cNvPr.set(
    "descr", "Runtime over the generous run's runtime against executor memory for K-Means, "
    "logistic regression, TPC-DS query 25 and Sort at full input: sweep runs, the measured "
    "knee bracket, the 5% tolerance line and TCPP's memory requirement.")
text(sl, M, 1.6 + CW * 717 / 2583 + 0.3, CW, 0.9, [
    "Each × is a sweep run; the shaded band is the measured knee's bracket and the dashed "
    "line the 5% tolerance. The blue line is TCPP's answer, never below ρ = 1 or the "
    "out-of-memory floor. K-Means slows 15–29% above ρ = 1 from garbage collection alone."],
     size=14, color=SLATE)
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "Backup for Q&A: the sweep runs behind the memory-requirement numbers. Sort's runtime "
    "jumps as soon as it spills; logistic regression slows gradually as its cache moves to "
    "disk; K-Means slows before it spills at all, from garbage collection as the cache "
    "fills the heap.")

# ===================================================== 18 Backup =======
sl = new_slide()
title(sl, "Backup: runtime against input size")
FIG = FIGS / "size_by_job.png"
pic = sl.shapes.add_picture(str(FIG), I(M), I(1.7), width=I(CW))
pic.name = "Size extrapolation figure"
pic._element.nvPicPr.cNvPr.set(
    "descr", "Runtime against input size for each of the five jobs on 8 machines: "
    "training runs up to 8% shaded, test runs at 16, 40 and 100% with TCPP's median "
    "and 90% interval and Ernest's prediction.")
text(sl, M, 1.7 + CW * 737 / 3223 + 0.3, CW, 0.9, [
    "Training runs (gray) up to 8% of the input; observed test runs (×), TCPP's median "
    "and 90% interval (blue) and Ernest (orange) at 16, 40 and 100%, on 8 machines. "
    "K-Means is where Ernest's straight line fails."], size=14, color=SLATE)
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "Backup for Q&A: the size-extrapolation predictions run by run. Log axes; the shaded "
    "band is the training range.")

# ===================================================== 19 Backup =======
sl = new_slide()
title(sl, "Backup: where TCPP fell short, and what changed")
cols18 = RESULTS["investigation"]
ch18 = 4.85
for i, c in enumerate(cols18):
    x = M + i * (rw3 + 0.3)
    box(sl, x, 1.45, rw3, ch18, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04,
        name=f"Investigation: {c['name']}")
    text(sl, x + 0.25, 1.6, rw3 - 0.5, 0.45, c["name"], size=18, bold=True, color=TEAL)
    text(sl, x + 0.25, 2.05, rw3 - 0.5, 0.5, c["measure"], size=13, color=SLATE)
    text(sl, x + 0.25, 2.55, rw3 - 0.5, 0.6, c["result"], size=24, bold=True, font="head",
         color=EMBER if c["improved"] else SLATE, anchor="m",
         name=f"Investigation result: {c['name']}")
    text(sl, x + 0.25, 3.3, rw3 - 0.5, ch18 - 1.95, [
        {"t": "Cause", "bold": True, "after": 2},
        *[{"t": t, "bullet": True, "after": 3} for t in c["cause"]],
        {"t": "Change", "bold": True, "after": 2, "before": 6},
        *[{"t": t, "bullet": True, "after": 3} for t in c["change"]],
    ], size=13)
text(sl, M, 1.45 + ch18 + 0.15, CW, 0.5, "**Shared cause:** " + RESULTS["investigation_shared"],
     size=15, anchor="m", name="Investigation shared cause")
slide_number(sl)
sl.notes_slide.notes_text_frame.text = (
    "Backup for Q&A. After the evaluation, each place where TCPP fell short was traced "
    "to its cause. "
    "The shared one: profiling runs are small, so they never fill the heap, and garbage "
    "collection and disk-backed caches at full size never appear in the training data. "
    "Fitting them to the test runs would be tuning on the test set, so the fix is more "
    "profiling at full heap occupancy, not a different form.\n"
    "The two changes adopted use training data only: the anchor to the nearest calm "
    "profiled run, and a cap on the spill cost of a few disk passes per byte. The memory "
    "requirement now never answers below memory pressure 1 or the out-of-memory floor. "
    "The spill cap and the bounds were chosen after seeing the test errors.")

# ------------------------------------------------------------ sections --
P14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
pres_el = prs.part._element
sld_ids = [s.get("id") for s in pres_el.find(qn("p:sldIdLst"))]
ext_lst = pres_el.find(qn("p:extLst"))
if ext_lst is None:
    ext_lst = etree.SubElement(pres_el, qn("p:extLst"))
ext = etree.SubElement(ext_lst, qn("p:ext"))
ext.set("uri", "{521415D9-36F7-43E2-AB2F-B90AF26B5E84}")
sec_lst = etree.SubElement(ext, f"{{{P14}}}sectionLst", nsmap={"p14": P14})
bounds = [i for _, i in SECTIONS] + [len(sld_ids)]
for (name, start), end in zip(SECTIONS, bounds[1:]):
    sec = etree.SubElement(sec_lst, f"{{{P14}}}section")
    sec.set("name", name)
    sec.set("id", "{" + str(uuid.uuid5(uuid.NAMESPACE_URL, "tcpp-" + name)).upper() + "}")
    ids = etree.SubElement(sec, f"{{{P14}}}sldIdLst")
    for sid in sld_ids[start:end]:
        etree.SubElement(ids, f"{{{P14}}}sldId").set("id", sid)

prs.core_properties.title = "Causal Modeling for Joint Runtime and Resource Prediction"
prs.core_properties.author = "Charles Dietzel"
prs.save(OUT)

# --------------------------------------------- write the theme's colors --
c = THEME["colors"]
clr = (f'<a:clrScheme name="{THEME["name"]}">'
       + "".join(f'<a:{k}><a:srgbClr val="{c[k]}"/></a:{k}>'
                 for k in ("dk1", "lt1", "dk2", "lt2", "accent1", "accent2", "accent3",
                           "accent4", "accent5", "accent6", "hlink", "folHlink"))
       + "</a:clrScheme>")
tmp = OUT.with_suffix(".tmp")
with zipfile.ZipFile(OUT) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if re.fullmatch(r"ppt/theme/theme\d+\.xml", item.filename):
            xml = data.decode("utf-8")
            xml = re.sub(r"<a:clrScheme .*?</a:clrScheme>", clr, xml, count=1, flags=re.S)
            xml = re.sub(r'(<a:majorFont>\s*<a:latin typeface=")[^"]*', r"\g<1>" + THEME["head"], xml)
            xml = re.sub(r'(<a:minorFont>\s*<a:latin typeface=")[^"]*', r"\g<1>" + THEME["body"], xml)
            xml = re.sub(r'(<a:theme [^>]*name=")[^"]*', r"\g<1>" + THEME["name"], xml, count=1)
            data = xml.encode("utf-8")
        zout.writestr(item, data)
tmp.replace(OUT)
print(f"wrote {OUT} ({len(prs.slides)} slides)")

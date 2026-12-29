"""Build the manuscript in IEEE journal format. Every result is read from results/, never typed in.

    python paper/build_paper.py paper/Leakage_Free_AQI_Forecasting.docx
    python paper/build_paper.py paper/IEEE_Access_submission.docx Access-Template-2024.docx

The second form fills the official IEEE Access Word template, which is linked in the journal's submission checklist.
"""
import json
import re
import sys
import unicodedata
from copy import deepcopy
from pathlib import Path

import docx
import pandas as pd
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL, WD_TAB_ALIGNMENT as TAB
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from references_harvard import HARVARD

R = Path("results")
pt = pd.read_csv(R / "summary_point.csv").set_index(["horizon", "model"])
lk = pd.read_csv(R / "leakage_audit.csv").set_index(["model", "bucket_input", "split"])
sg = pd.read_csv(R / "significance.csv").set_index(["horizon", "A", "B"])
iv = pd.read_csv(R / "summary_interval.csv").set_index(["horizon", "method"])
gap = pd.read_csv(R / "interval_gap.csv").set_index(["horizon", "by", "method"])
al = pd.read_csv(R / "alerts.csv").set_index(["horizon", "rule"])
sl = pd.read_csv(R / "slices.csv").set_index(["horizon", "slice", "model"])
ab = pd.read_csv(R / "ablation_h24.csv").set_index("variant")
on = {h: json.loads((R / f"online_h{h}.json").read_text()) for h in (1, 6, 24, 72)}
info = {h: json.loads((R / f"info_h{h}.json").read_text())["n"] for h in (1, 6, 24, 72)}
H = (1, 6, 24, 72)
cat = lambda name: pd.concat([pd.read_csv(R / f"recent_{name}_h{h}.csv") for h in H])
rp = cat("point").set_index(["horizon", "model"])
rs = cat("significance").set_index(["horizon", "A", "B"])
ri = cat("interval").set_index(["horizon", "model", "margin"])
rn = json.loads((R / "recent_info_h24.json").read_text())
fc = json.loads((R / "aqi_formula_check.json").read_text())
FZ, RT, WX, UP, NN, HF = "Frozen 2015-18", "Retrained 2025-26", "+ weather", "+ weather + upwind", "Wide & Deep (full)", "Hybrid (full)"
ec = pd.read_csv(R / "error_by_category.csv").set_index(["horizon", "period", "model", "category"])
ss = pd.read_csv(R / "station_skill.csv").set_index(["horizon", "period", "model"])
cp = pd.read_csv(R / "capped_aqi.csv").set_index("horizon")
ae = pd.read_csv(R / "alert_episodes.csv").set_index(["horizon", "period", "model", "rule"])
fv = json.loads((R / "aqi_formula_variants.json").read_text())
pb = {h: pd.read_csv(R / f"interval_published_h{h}.csv").set_index("method") for h in H}
pm = {h: pd.read_csv(R / f"pm25_h{h}.csv").set_index("model") for h in H}
sm = {h: pd.read_csv(R / f"lgb_sample_h{h}.csv").iloc[0] for h in H}
fu = {(p, h): pd.read_csv(R / f"severe_followup_{p}_h{h}.csv").set_index(["model", "map"]) for p in (2019, 2026) for h in (24, 72)}
sv = {(p, h): pd.read_csv(R / f"severe_{p}_h{h}.csv").set_index("model") for p in (2019, 2026) for h in (24, 72)}
gr = pd.read_csv(R / "severe_groups_2026_h24.csv").set_index(["split", "group", "model"])
rl = pd.read_csv(R / "severe_reliability_2026_h24.csv").set_index(["model", "map", "bin"])
CUR, SEV, REG, GFS, PAT, GRA = "Current hybrid forecast", "Exceedance model", "+ regional inputs", "+ weather forecasts", "Patch transformer", "Graph transformer"
FIX, ROL, OWN = "fixed map", "rolling map", "own probability"
b4 = lambda x: f"{x:.4f}"
sd = lambda p, h, m, k: (lambda q: neg(f"{q['diff']:+.4f} ({q.low95:+.4f} to {q.high95:+.4f})"))(fu[p, h].loc[(m, k)])
sdt = lambda p, h, m, k: sd(p, h, m, k).replace(" (", ", 95% interval ").rstrip(")")
win = {h: pd.read_csv(R / f"winter_h{h}.csv").set_index(["limit", "model", "map"]) for h in (24, 72)}
MAPS = {"own": "own probability", "fixed": "fixed map", "rolling": "rolling map"}
unc = {k: pd.read_csv(R / f"uncertainty_{k}.csv").replace({"map": MAPS}).set_index(["model", "map"]) for k in ("2019", "2026", "winter")}
warn = {k: pd.read_csv(R / f"warnings_{k}.csv").set_index(["rule", "model"]) for k in ("2019", "2026", "winter")}
val = pd.read_csv(R / "value_winter.csv").set_index(["cost_loss", "model"])
tp = {k: pd.read_csv(R / f"tuned_point_{k}.csv").set_index("model") for k in ("2019", "2026")}
ho = pd.read_csv(R / "holdout.csv").set_index(["truth", "limit", "model", "map"])
hg = pd.read_csv(R / "holdout_groups.csv").set_index(["truth", "by", "group"])
CA, PA, FR = "computed AQI", "published AQI", "frozen"
pt3 = pd.read_csv(R / "published_truth.csv").set_index(["period", "truth", "model", "map"])
tl = {k: pd.read_csv(R / f"tail_losses_{k}.csv").set_index("model") for k in (2019, 2026)}
rep = pd.read_csv(R / "replay.csv").set_index("scenario")
late = pd.read_csv(R / "late_outcomes.csv").set_index("extra delay (days)")
cost = json.loads((R / "computing_cost.json").read_text())
lchk = pd.read_csv(R / "leakage_checks.csv")
ck = json.loads((R / "aqi_checks.json").read_text())
cases = pd.read_csv(R / "risk_cases.csv")
shp = pd.read_csv(R / "risk_shap_2026.csv", index_col=0)
RO, WO, WF, WR = "rolling map", "own probability", "fixed map", "base rate corrected"
OLDC, OLDP = "Risk model 2015-18", "Point forecast 2015-18"
iv3 = lambda a, b, c, n=4: neg(f"{a:+.{n}f} ({b:+.{n}f} to {c:+.{n}f})")
ivt = lambda a, b, c, n=4: neg(f"{a:+.{n}f}, 95% interval {b:+.{n}f} to {c:+.{n}f}")
ACI, PID = "Adaptive conformal inference", "Conformal PID (without scorecaster)"
OURS = "Proposed (tracking, per category)"
rc = pd.read_csv(R / "recent_coverage_by_category.csv").set_index(["horizon", "method"])
neg = lambda t: t.replace("-", "−")
rsk = lambda h, m: 1 - rp.loc[(h, m), "MAE"] / rp.loc[(h, "Persistence"), "MAE"]
rng = lambda v: f"{100 * min(v):.0f}–{100 * max(v):.0f}%"
def ci(h, a, b):
    x = rs.loc[(h, a, b)]
    return f"{x['diff']:+.2f} ({x.low:+.2f} to {x.high:+.2f})".replace("-", "−")
A, W, L, P_, G = "Equal average", "Wide & Deep", "LightGBM", "Persistence", "Regime gate"
leak = lambda b, s, m="Hybrid", c="R2": lk.loc[(m, b, s), c]
look = lk.loc["Bucket lookup table (no sensors)"].iloc[0]
chg = lambda h: f"{on[h]['test_MAE']['Online hybrid'] - on[h]['test_MAE'][A]:+.2f}".replace("-", "−")
pc = lambda v, d=0: f"{100 * v:.{d}f}%"

ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX", "XXI", "XXII", "XXIII", "XXIV", "XXV", "XXVI", "XXVII", "XXVIII", "XXIX", "XXX", "XXXI", "XXXII", "XXXIII", "XXXIV", "XXXV"]
SIMPLE = sys.argv[2:] == ["simple"]                        # plain single-column article, numbered citations, nothing moved to a supplement
APR = SIMPLE or sys.argv[2:] == ["elsevier"]               # single column; "elsevier" adds line numbers and author-year citations
TEMPLATE = sys.argv[2] if len(sys.argv) > 2 and not APR else None      # official IEEE Access Word template
COL = 6.5 if APR else 3.34 if TEMPLATE else 3.5            # column width in inches
SIZES = {10: 11, 9: 10, 8: 10, 7.5: 9, 24: 17, 11: 12} if SIMPLE else {10: 12, 9: 12, 8.5: 10.5, 8: 10, 7.5: 9, 24: 17, 11: 12}
pts = lambda size: Pt(SIZES.get(size, size) if APR else size)          # sizes in the text are those of the two-column layout
d = docx.Document(TEMPLATE)
if not TEMPLATE:
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Times New Roman", pts(10)
    st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Times New Roman")
    st.paragraph_format.space_after, st.paragraph_format.line_spacing = Pt(0), 1.0
    for lvl in (1, 2):
        h = d.styles[f"Heading {lvl}"]
        h.font.name, h.font.size, h.font.bold, h.font.italic = "Times New Roman", pts(10), APR and lvl == 1, lvl == 2
        h.font.small_caps, h.font.color.rgb = lvl == 1 and not APR, RGBColor(0, 0, 0)
        rf = h.element.get_or_add_rPr().get_or_add_rFonts()
        for k in [k for k in rf.attrib if "Theme" in k]:
            del rf.attrib[k]
        rf.set(qn("w:hAnsi"), "Times New Roman"); rf.set(qn("w:ascii"), "Times New Roman")
        h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(9 if lvl == 1 else 6), Pt(4 if lvl == 1 else 3)
        h.paragraph_format.alignment, h.paragraph_format.keep_with_next = AL.CENTER if lvl == 1 and not APR else AL.LEFT, True


def no_line_number(p):
    """For spacers and pictures; pPr children have a fixed order."""
    pr, x = p._p.get_or_add_pPr(), OxmlElement("w:suppressLineNumbers")
    later = [c for c in pr if c.tag in {qn(f"w:{t}") for t in ("spacing", "ind", "jc", "rPr", "tabs", "sectPr")}]
    later[0].addprevious(x) if later else pr.append(x)


def unnumbered(p):
    """Numbers are typed, so that Word, LibreOffice and the text references always agree."""
    pr = p._p.get_or_add_pPr().get_or_add_numPr()
    pr.get_or_add_ilvl().val, pr.get_or_add_numId().val = 0, 0
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(0), Inches(0)
    return p


if TEMPLATE:
    body = d.element.body
    first, _, later = [x for x in body.iter(qn("w:sectPr"))][:3]    # one column; two columns; two columns with running header
    for x in list(body):
        body.remove(x)
    body.append(later)
    refs = {x.tag.split("}")[1]: x for x in later.findall(qn("w:footerReference")) + later.findall(qn("w:headerReference"))}
    for kind in ("footerReference", "headerReference"):             # page 1 keeps the front header; later pages get the running one
        first.find(qn(f"w:{kind}")).set(qn("w:type"), "first")
        run = OxmlElement(f"w:{kind}")
        run.set(qn("w:type"), "default"); run.set(qn("r:id"), refs[kind].get(qn("r:id")))
        first.insert(0, run)
    first.find(qn("w:docGrid")).addprevious(OxmlElement("w:titlePg"))
    used = set(re.findall(r'r:id="(rId\d+)"', first.xml + later.xml))
    for rid, rel in list(d.part.rels.items()):
        if rid not in used and rel.reltype.rsplit("/", 1)[-1] in ("image", "oleObject", "hyperlink", "header", "footer"):
            del d.part.rels[rid]
    for rid in used:
        for t in d.part.rels[rid].target_part.element.iter(qn("w:t")):
            t.text = (t.text or "").replace("Author Name", "[First Author] et al.").replace("2017", "XXXX")
            t.text = re.sub(r"Preparation of Papers.*", "Leakage-Aware Probabilistic AQI Forecasting", t.text)
        for t in list(d.part.rels[rid].target_part.element.iter(qn("w:t"))):
            if (t.text or "").strip().isdigit():                    # the template has a typed page number here
                n = OxmlElement("w:fldSimple")
                n.set(qn("w:instr"), " PAGE ")
                run = t.getparent()                                 # keep the tab before the number in its own run
                run.addnext(n)
                copy = OxmlElement("w:r")
                if run.find(qn("w:rPr")) is not None:
                    copy.append(deepcopy(run.find(qn("w:rPr"))))
                copy.append(t)
                n.append(copy)
after_heading = [True]


def page(section, columns):
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin, section.bottom_margin = Inches(.75), Inches(1)
    section.left_margin = section.right_margin = Inches(.625)
    c = section._sectPr.find(qn("w:cols"))
    if c is None:
        c = OxmlElement("w:cols")
        section._sectPr.append(c)
    c.set(qn("w:num"), str(columns)); c.set(qn("w:space"), "360")


# Moved to a separate file in the IEEE Access version, to stay clearly under the journal's 20 pages
EXTRA = ("Test MAE for hourly", "MAE of the equal average", "Further point baselines", "Alert rules on July", "Tuned risk classifiers", "episode_example.png") if (TEMPLATE or APR) and not SIMPLE else ()
extra = docx.Document()
extra.styles["Normal"].font.name, extra.styles["Normal"].font.size = "Times New Roman", Pt(10)
is_extra = lambda name: name.startswith(EXTRA) if EXTRA else False


def number(kind, key):
    """Number of the table whose caption, or the figure whose file name, starts with key, in order of appearance."""
    source = Path(__file__).read_text(encoding="utf-8")
    names = re.findall(r'^table\("Table \d+: ([^"]+)"' if kind == "T" else r'^figure\("([^"]+)"', source, re.M)
    hits = [i for i, n in enumerate(names, 1) if n.startswith(key)]
    assert len(hits) == 1, (kind, key, hits)
    name = names[hits[0] - 1]
    n = 1 + sum(is_extra(x) == is_extra(name) for x in names[:hits[0] - 1])
    word = "Table" if kind == "T" else "Fig."
    return f"{word} S{n}" if is_extra(name) else f"{word} {ROMAN[n] if kind == 'T' and not APR else n}"


def ieee(text):
    """Section 4.4 -> Section IV-D; @T<caption start> and @F<file name> -> Table and Fig. numbers."""
    text = re.sub(r"@([TF])<([^>]+)>", lambda m: number(m[1], m[2]), text)
    if APR:
        text = re.sub(r"\b(I|II|III|IV|V)-([A-R])\b", lambda m: f"{ROMAN.index(m[1])}.{ord(m[2]) - 64}", text)
        text = re.sub(r"\bV-\s*([A-R])\b", lambda m: f"5.{ord(m[1]) - 64}", text)
        return text.replace("Table I lists", "Table 1 lists").replace("Section III", "Section 3")
    roman = lambda m: f"{ROMAN[int(m[1])]}-{chr(64 + int(m[2]))}"
    return re.sub(r"Sections? \d\.\d( and \d\.\d)?", lambda m: re.sub(r"(\d)\.(\d)", roman, m[0]), text)


def para(text, align=AL.JUSTIFY, size=10, bold=False, after=4, keep=False, indent=True):
    """[n] marks a citation; numbers are assigned at the end, in order of first use."""
    p = d.add_paragraph()
    p.alignment = align
    f = p.paragraph_format
    f.space_after, f.keep_with_next = Pt(after), keep
    if APR and not SIMPLE and size in (9, 10) and d is not extra:
        f.line_spacing = 1.5
        p.alignment = AL.LEFT if align == AL.JUSTIFY else align
    if TEMPLATE and size == 10:
        p.style, f.space_after = d.styles["PARA" if after_heading[0] else "PARA_Indent"], Pt(0)
        after_heading[0] = False
    elif indent and align == AL.JUSTIFY:
        f.first_line_indent = Inches(.17)
    for part in re.split(r"(\[[\d,]+\])", ieee(text)):
        if part:
            t = p.add_run(part)
            t.font.size, t.bold = pts(size), bold
            if re.fullmatch(r"\[[\d,]+\]", part):
                cites.append(t)
                before = p.runs[-2] if len(p.runs) > 1 else None
                if before and not before.text.endswith(" "):
                    before.text += " "
    return p


cites = []
_eq = iter(range(1, 99))


def eq(text):
    p = d.add_paragraph()
    f = p.paragraph_format
    f.space_before, f.space_after = Pt(4), Pt(6)
    f.tab_stops.add_tab_stop(Inches(COL / 2 - .1), TAB.CENTER)
    f.tab_stops.add_tab_stop(Inches(COL), TAB.RIGHT)
    for t, slanted in (("\t" + text, True), (f"\t({next(_eq)})", False)):
        t = p.add_run(t)
        t.italic, t.font.size = slanted, Pt(9) if TEMPLATE and len(text) > 55 else pts(10)


_tables, _figures, _extra_tables, _extra_figures = (iter(range(1, 99)) for _ in range(4))


def in_extra(draw):
    """Send a table or figure of EXTRA to the supplementary file."""
    def wrapped(first, *rest, **kw):
        global d, COL
        if not is_extra(re.sub(r"^Table \d+: ", "", first)):
            return draw(first, *rest, **kw)
        d, COL, keep = extra, 5.5, (d, COL)
        try:
            draw(first, *rest, **kw)
        finally:
            d, COL = keep
    return wrapped


@in_extra
def table(caption, head, rows, widths):
    """Caption above in small capitals; anything after its first sentence becomes a note below."""
    title, _, note = re.sub(r"^Table \d+: ", "", caption).partition(". ")
    if SIMPLE:
        p = para(f"Table {next(_tables)}: {title.rstrip('.')}.", AL.CENTER, 8, after=4, keep=True)
        p.paragraph_format.space_before = Pt(10)
    elif APR:
        p = para("Table " + (f"S{next(_extra_tables)}" if d is extra else str(next(_tables))), AL.LEFT, 8, bold=True, after=0, keep=True)
        p.paragraph_format.space_before = Pt(10)
        para(title.rstrip(".") + ".", AL.LEFT, 8, after=3, keep=True)
    else:
        p = para("TABLE " + (f"S{next(_extra_tables)}" if d is extra else ROMAN[next(_tables)]), AL.CENTER, 8, after=0, keep=True)
        p.paragraph_format.space_before = Pt(8)
        para(title.rstrip("."), AL.CENTER, 8, after=3, keep=True).runs[0].font.small_caps = True
    t = d.add_table(rows=1 + len(rows), cols=len(head))
    t.alignment, t.autofit = 1, False
    m = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        x = OxmlElement(f"w:{side}")
        x.set(qn("w:w"), "30"); x.set(qn("w:type"), "dxa")
        m.append(x)
    t._tbl.tblPr.find(qn("w:tblLook")).addprevious(m)
    widths = [w * (COL - .02) / sum(widths) for w in widths]
    wide = lambda w: (1.2 if APR else 1) * (.05 + sum(.075 if c.isupper() or c in "mw%&" else .034 if c in "iltjfr.,:-()1" else .054 for c in w))
    least = [max(wide(w) for row in [head, *rows] for w in str(row[j]).split() or [""]) for j in range(len(head))]      # no break inside a word
    short = sum(max(0, a - w) for a, w in zip(least, widths))
    room = sum(max(0, w - a) for a, w in zip(least, widths))
    widths = [a if w < a else w - (w - a) * min(1, short / room) if room else w for a, w in zip(least, widths)]
    for j, w in enumerate(widths):
        t.columns[j].width = Inches(w)
    for i, row in enumerate([head, *rows]):
        tr = t.rows[i]._tr.get_or_add_trPr()
        tr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            tr.append(OxmlElement("w:tblHeader"))
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.width = Inches(widths[j])
            q = c.paragraphs[0]
            q.alignment = AL.LEFT if j == 0 else AL.CENTER
            q.paragraph_format.space_after = Pt(1)
            q.paragraph_format.keep_with_next = i < len(rows) or bool(note)
            u = q.add_run(ieee(str(v)))
            u.font.size, u.bold = pts(7.5), i == 0
            b = OxmlElement("w:tcBorders")
            for side in (["top", "bottom"] if i == 0 else ["bottom"] if i == len(rows) else []):
                x = OxmlElement(f"w:{side}")
                for k, z in (("val", "single"), ("sz", "6"), ("color", "000000")):
                    x.set(qn(f"w:{k}"), z)
                b.append(x)
            c._tc.get_or_add_tcPr().append(b)
    para(note, AL.CENTER if SIMPLE and len(note) < 110 else AL.LEFT, 7.5 if note else 4, after=8 if note else 2).paragraph_format.space_before = Pt(2)
    if not note:
        d.paragraphs[-1].paragraph_format.line_spacing = Pt(6)
        no_line_number(d.paragraphs[-1])


@in_extra
def figure(name, caption, width=COL):
    p = d.add_paragraph()
    p.alignment, p.paragraph_format.keep_with_next, p.paragraph_format.space_before = AL.CENTER, True, Pt(6)
    no_line_number(p)
    p.add_run().add_picture(str(R / "figures" / name), width=Inches(4.3 if APR else COL - .03))
    text = re.sub(r"^Figure \d+: ", "", caption)
    p._p.xpath(".//wp:docPr")[0].set("descr", text)
    if d is extra:
        para(f"{'Fig.' if APR else 'FIGURE'} S{next(_extra_figures)}.  {text}", AL.JUSTIFY, 8, after=8, indent=False)
    elif TEMPLATE:
        c = unnumbered(d.add_paragraph(style="Fig Caption"))
        c.add_run(f"FIGURE {next(_figures)}.  {text}")
        c.paragraph_format.space_after = Pt(8)
    else:
        para(f"Figure {next(_figures)}: {text}" if SIMPLE else f"Fig. {next(_figures)}.  {text}", AL.CENTER if SIMPLE and len(text) < 110 else AL.JUSTIFY, 8, after=8, indent=False)


_sub = {"n": 0}


def h1(t):
    m = re.match(r"(\d)\. (.*)", t)
    _sub["n"] = 0
    after_heading[0] = True
    if TEMPLATE:
        p = unnumbered(d.add_paragraph((f"{ROMAN[int(m[1])]}. {m[2]}" if m else t).upper(), style="H1"))
        p.paragraph_format.keep_with_next = True
        return
    _sub["chapter"] = m[1] if m else ""
    d.add_heading(t if APR else f"{ROMAN[int(m[1])]}. {m[2]}" if m else t, 1)


def h2(t):
    _sub["n"] += 1
    words = re.sub(r"^\d\.\w ", "", t).split()
    small = {"a", "and", "for", "in", "of", "the", "to", "was", "with", "not", "by"}
    if APR:
        d.add_heading(f"{_sub['chapter']}.{_sub['n']}. {' '.join(words)}", 2)
        return
    if TEMPLATE:
        after_heading[0] = True
        p = unnumbered(d.add_paragraph(f"{chr(64 + _sub['n'])}. {' '.join(words).upper()}", style="H2_Cont"))
        p.paragraph_format.keep_with_next, p.paragraph_format.space_before = True, Pt(9)
        return
    d.add_heading(f"{chr(64 + _sub['n'])}. " + " ".join(w if w in small and i else w[0].upper() + w[1:] for i, w in enumerate(words)), 2)

if TEMPLATE or APR:
    extra.add_paragraph().add_run("Supplementary Material").bold = True
    extra.add_paragraph("Leakage-Aware Probabilistic Air Quality Forecasting under Temporal Distribution Shift: High-Pollution Risk Assessment in India. The tables and the figure are discussed in the main article, which also defines all terms.")

# ------------------------------------------------------------------ front matter
TITLE = "Leakage-Aware Probabilistic Air Quality Forecasting under Temporal Distribution Shift: High-Pollution Risk Assessment in India"
NAMES = "[FIRST AUTHOR]¹, [SECOND AUTHOR]¹, and [THIRD AUTHOR]²"
PLACES = ("¹[Department, institution, city, country]", "²[Department, institution, city, country]")
CONTACT = "Corresponding author: [name and e-mail address]"
if TEMPLATE:
    for t, style in (("Date of publication xxxx 00, 0000, date of current version xxxx 00, 0000.", "DOP"), ("Digital Object Identifier 10.1109/ACCESS.XXXX.Doi Number", "DOI"), (TITLE, "Paper Title"), (NAMES, "AU"),
                     (PLACES[0], "PI_No Space"), (PLACES[1], "PI_No Space"), (CONTACT, "PI_No Space"), ("[Funding statement: “This work was supported in part by ... under Grant ...”, or delete this line.]", "PI")):
        d.add_paragraph(t, style=style)
elif APR:
    page(d.sections[0], 1)
    d.sections[0].left_margin = d.sections[0].right_margin = d.sections[0].top_margin = Inches(1)
    side = AL.CENTER if SIMPLE else AL.LEFT
    para(TITLE, side, 24, bold=not SIMPLE, after=12)
    para(NAMES.replace("¹", "ᵃ").replace("²", "ᵇ"), side, 11, after=6)
    for t in PLACES:
        para(t.replace("¹", "ᵃ ").replace("²", "ᵇ "), side, 8, after=0)
    para(CONTACT, side, 8, after=12)
    n = OxmlElement("w:lnNumType")
    n.set(qn("w:countBy"), "1"); n.set(qn("w:restart"), "continuous")
    if not SIMPLE:
        d.sections[0]._sectPr.find(qn("w:cols")).addprevious(n)
    foot = d.sections[0].footer.paragraphs[0]
    foot.alignment = AL.CENTER
    n = OxmlElement("w:fldSimple")
    n.set(qn("w:instr"), " PAGE ")
    foot._p.append(n)
else:
    para(TITLE, AL.CENTER, 24, after=10)
    page(d.sections[0], 1)
    para(NAMES, AL.CENTER, 11, after=4)
    for t in PLACES:
        para(t, AL.CENTER, 8, after=0)
    para(CONTACT, AL.CENTER, 8, after=12)
    page(d.add_section(WD_SECTION.CONTINUOUS), 2)
worst_a, worst_s = gap.loc[(24, "category", "Adaptive, regime"), "max"], gap.loc[(24, "category", "Static, pooled"), "max"]
e24 = ec.loc[(24, "2019-20", "Hybrid", "Above 300")]
own, best = fu[2026, 24].loc[(GFS, OWN)], fu[2026, 24].loc[(CUR, ROL)]
W24 = win[24]
wo, wh, wold = W24.loc[(300, GFS, WO)], W24.loc[(300, CUR, RO)], W24.loc[(300, OLDC, WO)]
hA, hC, hF, hPA = (ho.loc[(CA, 300, *k)] for k in (("A", "own"), ("C", "own"), (FR, "own"), ("pointA", "weekly")))
pF, pFw, pPw = (ho.loc[(PA, 300, *k)] for k in ((FR, "own"), (FR, "weekly, published"), ("pointA", "weekly, published")))
abst = para(f"Air pollution warnings need probabilities that stay reliable when seasons, years and even the definition of the index change. We study forecasts of the Indian Air Quality Index (AQI) up to 72 h ahead, using only information available at each forecast time. An audit shows that an earlier hybrid "
          f"owed its R² of {leak(True, 'random'):.2f} to a leaked input; without it R² is {leak(False, 'chronological'):.2f} on later dates. A leakage-free hybrid lowers 24 h error by {pc(pt.loc[(24, A), 'skill_vs_persistence'])} against persistence, but is {-e24.bias:.0f} points too low above an AQI of 300 (Very Poor or Severe), so we forecast the risk of exceeding 300. "
          f"A variant chosen on 2026 data failed a planned test on another winter, because its training data held no full winter. That suggested two hypotheses, which we fixed in advance and tested on {hA.hours / 1e6:.1f} million forecasts from July 2020 to December 2024 that the project had never used. Both hold: a classifier trained on an older full year beats one trained on the latest half year "
          f"(Brier score {hC.brier:.4f} against {hA.brier:.4f}), and one frozen since 2018 beats a recent point forecast with weekly recalibration ({hF.brier:.4f} against {hPA.brier:.4f}), though it only matches one trained on all years since 2018. The published hourly AQI, however, averages hourly sub-indices and exceeds 300 less often than the written rule. Against it the frozen probabilities are too high ({pF.brier:.4f}) until they are recalibrated weekly on published values ({pFw.brier:.4f}). "
          "We therefore recommend training on full years and recalibrating weekly. False alarms remain frequent.", size=9, bold=True, after=4)
kw = para("Air quality index, conformal prediction, data leakage, distribution shift, early warning, probabilistic forecasting" if APR else
          "Air quality index, calibration, conformal prediction, data leakage, distribution shift, early warning, probabilistic forecasting", size=9, bold=True, after=6)
for p, word, style in ((abst, "Abstract", "Abstract"), (kw, "Index Terms", "IT")):
    if APR:
        p.runs[0].bold, p.paragraph_format.first_line_indent = False, Inches(0)
        x = p.insert_paragraph_before().add_run("Keywords" if word == "Index Terms" else word)
        x.bold = True
        continue
    lead, x = p.runs[0], p.add_run(word.upper() + " " if TEMPLATE else word + "—")
    if TEMPLATE:
        p.style, p.paragraph_format.space_after, p.paragraph_format.first_line_indent = d.styles[style], None, None
        lead.bold = lead.font.size = None
        x._r.get_or_add_rPr().get_or_add_rStyle().val = "H5CharChar"
    else:
        x.bold, x.italic, x.font.size = True, True, Pt(9)
    lead._r.addprevious(x._r)
if TEMPLATE:
    d.add_paragraph()._p.get_or_add_pPr().append(first)


h1("1. Introduction")
para("Air pollution is one of the most serious risks to urban health in India, driven by industry, traffic, biomass burning and winter weather "
     "that traps pollutants near the ground. Reliable forecasts of the Air Quality Index (AQI) let authorities and residents act before exposure happens. Deep recurrent models[1], "
     "spatio-temporal attention[2], graph convolution[3] and optimised hybrids[4] have all been proposed for this purpose, and reported accuracy is often very high.")
para("High accuracy is only useful if it survives deployment. Two common design choices can break that link. The first is target leakage, where an input "
     "contains information that would not exist at prediction time; it has been documented across many fields that use machine learning[29]. The second is random "
     "splitting of time series, which places almost identical neighbouring hours in both training and test sets. An earlier version of this work had both problems: "
     "it used the AQI category as a model input and split rows at random. It also estimated the AQI from pollutants measured in the same hour, which is not a forecast.")
para("A third problem is less often discussed. Average accuracy says little about the hours that harm people, and a warning is only useful if its stated probability can be believed in a new season or a new year. We use “high pollution” for an AQI above 300, which joins the official "
     "categories Very Poor (301–400) and Severe (above 400)[40]. Table I lists the questions of this paper and where they are answered.")
table("Table 0: Research questions and answers.", ["Question", "Test", "Answer"],
      [["1. How much reported skill is leakage?", "Rebuilt experiment (V-A)", "R² falls from 0.95 to 0.56 on later dates"],
       ["2. How far does honest skill reach?", "Two later periods, up to 72 h (V-B, V-H)", "Moderate, at every horizon"],
       ["3. Can a risk classifier beat the point forecast?", "Planned, two periods (V-I)", "In one of two"],
       ["4. Does the best variant hold in an unscored winter?", "Planned (V-L)", "No"],
       ["5. Do full seasons in training matter more than recency?", "Planned, independent holdout (V-O)", "Yes"],
       ["6. Do probabilities survive a change of definition?", "Published AQI as outcome (V-P)", "Only with weekly recalibration"],
       ["7. Can the loss function repair low forecasts?", "Descriptive (V-Q)", "It moves the bias, not the skill"],
       ["8. Are warnings useful and feasible live?", "Cost–loss and replay (V-M, V-R)", "For cheap actions; late data hurt"]], [1.7, 1.6, 1.3])
para("Together the parts form a leakage-aware framework for probabilistic forecasts under distribution shift. The base models, conformal prediction and isotonic calibration are known methods; what is new is their combination under strict rules on what is known when, and the evidence on when it fails:")
for t in ("Automated leakage checks for cleaning, features, outcomes, splits and calibration, each shown to catch a planted leak, and a measure of how much of a published-style score came from each shortcut.",
          "A test of two hypotheses on an independent holdout of eighteen quarters, 2020–2024, with the plan published first: seasonal coverage of the training data matters more than its age.",
          "Evidence that the published hourly AQI and the written rule differ, and that this changes which probabilities can be trusted.",
          "Three further planned tests of the risk of AQI above 300, including one that overturned our own exploratory finding because of calibration, not ranking.",
          "A comparison of online conformal rules under a realistic feedback delay, showing that a separate margin per AQI category matters more than the update rule."):
    p = para(t, after=3)
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(.25), Inches(-.15)
    p.runs[0].text = "• " + p.runs[0].text

h1("2. Related work")
para("Deep learning for AQI. Hybrid recurrent networks that join long short-term memory (LSTM) and gated recurrent units (GRU) have been applied to Delhi[1] and to cities in Bangladesh[22]. Convolutional and recurrent "
     "hybrids have been used for Indian cities[13] and with satellite-derived variables[12]. ADNNet adds attention to a feed-forward network[9], and other work combines attention, "
     "autoregressive integrated moving average (ARIMA) models, quantum-inspired optimisation and XGBoost[4]. For hourly data in Azamgarh, a feed-forward network was the most accurate of six deep models[6]. Surveys note inconsistent "
     "datasets and limited explainability as open problems[7,10].")
para("Big data systems. Spark has been used for AQI classification[14]. SmartAirQ describes governance and "
     "infrastructure for urban air quality data[20]. Multi-step forecasts have been built from decomposition and deep echo state networks on hourly pollution data[23].")
para("Tabular and hybrid models. Wide & Deep networks combine memorisation through a linear part with generalisation through a deep part[30]. LightGBM is an efficient gradient boosting "
     "method for tabular data[31]. We keep both as base models.")
para("Uncertainty. Conformalised quantile regression turns quantile forecasts into intervals with finite-sample coverage when data are exchangeable[32]. Adaptive conformal inference drops "
     "that assumption by updating the error level online[33], and conformal proportional–integral–derivative (PID) control tracks the score quantile directly[34]. Online conformal methods have also been studied for multi-step "
     "forecasts, where outcomes arrive late[35]. Conformal intervals have already been added to spatio-temporal models of pollutants at Delhi stations[37] and to graph-based support vector regression[38], so conformal prediction for Indian air quality is not new in itself. Our interval method builds on this work. Its specific addition is to combine quantile tracking, a separate margin per AQI category and a strict "
     "feedback delay, evaluated on pollution data under real distribution shift. Related risk-control methods motivate the alert rule[36].")

para("Severe events. Comparing models only on hours that turned out extreme rewards those that always forecast high, a trap known as the forecaster's dilemma[41]. Probability forecasts for a threshold, scored on all hours with a proper score such as "
     "the Brier score[42], avoid it. Classifier outputs are often recalibrated on held-out data, for example with isotonic regression[43], which assumes that those data resemble the period of use. Transformers[44] applied to patches of a time series are a strong recent "
     "approach to forecasting[45]; we use them as baselines, together with a linear network that has outperformed several of them[47] and a convolutional network[48].")
para("Changing base rates. When an event becomes more common but its signature stays the same, a classifier's probabilities can be corrected with the ratio of the old and new rates[49]. Seasons change the rate of high pollution more than tenfold, so this theory is directly relevant here.")

h1("3. Data")
para("We use hourly station data from the Central Pollution Control Board (CPCB), published on Kaggle[26,27]. The file has 2,589,083 rows from 110 stations between 1 January 2015 and "
     "1 July 2020, with 12 pollutants, the AQI and its category. AQI is present in 2,018,893 rows from 109 stations. Xylene is missing in 80% of rows, NH₃ in 48% and PM10 in 43%.")
para("The original study removed every row with a missing value. This keeps 203,693 rows (8%) from only 20 stations, so its results did not describe the national network. We keep every row "
     "with an AQI value. LightGBM handles missing inputs directly, and the neural network receives a missingness flag for each incomplete feature.")
table("Table 1: Chronological split. Counts are for the 24 h horizon.", ["Part", "Period", "Rows", "Use"],
      [["Training", "Jan 2015 – Dec 2018", f"{info[24]['train']:,}", "Fit base models"],
       ["Gate blocks", "Jan – Jun 2019, alternate 14-day blocks", f"{info[24]['gate']:,}", "Early stopping, combination"],
       ["Calibration blocks", "Jan – Jun 2019, the other blocks", f"{info[24]['calib']:,}", "Interval margins, tuning"],
       ["Test", "Jul 2019 – Jun 2020", f"{info[24]['test']:,}", "Final evaluation"]], [1.3, 2.5, .9, 1.6])
para("@T<Chronological split> gives the split. A row belongs to a part only if both its origin and its target time fall inside it, so no outcome crosses a boundary. The test year covers all seasons and includes the national lockdown "
     "that began on 25 March 2020. Thirty-two test stations have no training data.")

para("For 2025–2026 we also use archived weather forecasts from the Global Forecast System (GFS) of the US National Oceanic and Atmospheric Administration (NOAA)[46]: the run at 00 Coordinated Universal Time (UTC) on each of 678 days, leads 6 to 102 h, on a grid of 1°. We extract "
     "temperature, relative humidity, wind and mixing height at each station. A run counts as available six hours after it starts.")

pubc, unt, eff = ck["published"], ck["units"], ck["effect"]
figure("stations.png", "Figure 0: Stations of the 2026 test, coloured by the share of hours with AQI above 300, and share of missing pollutant readings in hours that have a valid AQI.")
para(f"Computed AQI. The OpenAQ archive[39], with the stations in @F<stations.png>, holds concentrations but no AQI, so we compute it by the official rule[40]: 24 h means with at least 16 values, 8 h means with at least 6 for CO and O₃, linear interpolation between the official breakpoints without rounding, at least three pollutants including PM2.5 or PM10, and a cap of 500. "
     f"We check it against two references (@T<Agreement>, @F<bland>): the AQI column of the Kaggle file ({fc['hours'] / 1e6:.1f} million hours), and the hourly AQI that CPCB published for the same station and hour in 2025–2026 ({ck['recent']['capped at 500']['hours'] / 1e6:.1f} million hours at {ck['recent']['stations']} stations), taken from a public copy of CPCB's own archive[56].")
yr = pd.read_csv(R / "aqi_definition_by_year.csv")
q5, q6, dfi = pubc["capped at 500"], ck["recent"], ck["definitions"]["index"]
PUB = (pubc, q6, dfi)
table("Table 0: Agreement of the computed AQI with two references. The first two columns follow the written rule; the last averages hourly sub-indices instead. The reference is the AQI column of the Kaggle file for 2015–2020 and CPCB's published value for 2025–2026, capped at 500. Limits of agreement are the mean difference plus or minus 1.96 standard deviations. κ is Cohen's.",
      ["Measure", "Kaggle, 2015–2020", "CPCB, 2025–2026", "CPCB, hourly sub-indices"],
      [[n, *[f(a) for a in PUB]] for n, f in (
          ("Mean absolute difference", lambda a: f"{a['capped at 500']['MAE']:.1f}"), ("Root mean square difference", lambda a: f"{a['capped at 500']['RMSE']:.1f}"),
          ("Mean difference (computed − reference)", lambda a: neg(f"{a['capped at 500']['bias']:+.1f}")), ("Limits of agreement", lambda a: neg(f"{a['capped at 500']['limits_low']:.0f} to {a['capped at 500']['limits_high']:.0f}")),
          ("Same category", lambda a: pc(a["category"]["agree"])), ("κ", lambda a: f"{a['category']['kappa']:.2f}"),
          ("Reference above 300, computed too", lambda a: pc(a["above 300"]["sensitivity"])), ("Computed above 300, reference too", lambda a: pc(a["above 300"]["precision"])),
          ("Reference above 400, computed too", lambda a: pc(a["above 400"]["sensitivity"])), ("Computed above 400, reference too", lambda a: pc(a["above 400"]["precision"])))], [1.7, .8, .8, 1.1])
figure("bland_altman.png", "Figure 0: Difference between the computed and the reference AQI against their mean. Solid line: mean difference; dashed lines: limits of agreement. Darker cells hold more hours.")
para(f"The check found a difference in definition. In 2025–2026 the published hourly value is reproduced closely (mean absolute difference {dfi['capped at 500']['MAE']:.1f}, same category in {pc(dfi['category']['agree'])} of hours) if each hour is first turned into a sub-index and the sub-indices are averaged. The written rule averages the concentrations first. The two agree when air is steady and differ when it varies within the day, "
     f"because the PM2.5 scale is steep between 90 and 120 µg/m³ and flat above 130. The written rule therefore gives {q6['above 300']['computed'] / q6['above 300']['published'] - 1:.0%} more hours above 300 than CPCB published. At a sample of stations the sub-index average also fits CPCB's values better in every year from 2018 to 2024 (mean absolute difference {yr['MAE index'].min():.1f} to {yr['MAE index'].max():.1f}, against {yr['MAE written'].min():.1f} to {yr['MAE written'].max():.1f}).")
para(f"The Kaggle column behaves differently. It fits the written rule to {fv['both']:.1f} points once 8 h maxima are used for CO and O₃ and the NO₂ table is applied to NOx. It therefore appears to have been computed by the file's compiler rather than published by CPCB, and results for 2019–2020 refer to that column.")
para("We keep the written rule as the main outcome, because the plans of all tests were fixed with it, and score the main comparisons again with the published AQI as the outcome (Section V-P). “Above 300” always joins Very Poor and Severe; results for the Severe category alone, above 400, are labelled as such.")
ut = pd.read_csv(R / "unit_table.csv")
old_u = ut[ut.label != "µg/m³"].set_index("pollutant")
one = ut[ut.label == "µg/m³"].set_index("pollutant")
urow = lambda v: old_u.loc[v] if v in old_u.index else one.loc[v]
table("Table 0: Units. OpenAQ values divided by the values in CPCB's archive for the same station and hour, 2025–2026. Brackets hold the 5th to 95th percentile of station medians.",
      ["Pollutant", "CPCB unit", "OpenAQ label", "Ratio of values", "Treatment"],
      [[{"PM2.5": "PM2.5", "NO2": "NO₂", "SO2": "SO₂", "O3": "O₃"}.get(v, v), urow(v)["CPCB unit"], {"ppb": "ppb, later µg/m³"}.get(urow(v).label, urow(v).label), f"{urow(v)['median ratio']:.2f} ({urow(v)['station p5']:.2f}–{urow(v)['station p95']:.2f})",
        "None; label wrong" if v in ("NO", "NO2", "SO2") else "÷1000 after the change" if v == "CO" else "None"] for v in ("PM2.5", "PM10", "NO", "NO2", "SO2", "O3", "CO")], [.7, .75, 1.1, 1.2, 1.2])
para(f"Units. @T<Units> compares the values. The archive labelled NO, NO₂, SO₂ and CO as ppb until December 2026. Its numbers equal those in CPCB's archive, which gives them in µg/m³ (CO in mg/m³), so the ppb label was wrong and no conversion is needed. The identity between NOx, NO and NO₂ holds in these units at only {unt['before']['mass']} of {unt['stations']} stations; at the others CPCB's own values are not consistent with each other. "
     f"This matters little here, because particles alone put the AQI above 300 in {pc(eff['above 300: set by particles'], 1)} of cases.")
para(f"Independent holdout. The same public copy of CPCB's archive[56] covers July 2020 to December 2024, years that no part of this project had used. We use {hA.hours / 1e6:.2f} million forecasts, one every three hours at each station, with the seven pollutants, their history and the calendar as inputs. The archive is labelled as UTC, but its hours match ours only as Indian time at the start of the hour, so we move each reading to the end of its hour.")

h1("4. Method")
figure("framework.png", "Figure 0: The framework. Everything above the check must be known at the forecast time t. Outcomes return only after h hours.")
h2("4.1 Leakage audit")
para("@F<framework.png> shows the whole framework. For the audit, we rebuild the original model: pollutants of the current hour as input, the published 16–12 unit Wide & Deep network, the published LightGBM settings and a blending weight chosen on validation data. "
     "We cross the category input (present or removed) with three test designs: random rows, the latest 5% of dates, and stations held out entirely. As a reference we include a lookup table "
     "that predicts the median AQI of each category and uses no sensor data. Hyperparameters were not searched again, so scores differ slightly from the original.")
h2("4.2 Forecasting task and features")
para("At origin t, each model predicts the AQI at t + h for h = 1, 6, 24 and 72 hours. Inputs are the 12 pollutants and the AQI at t, nine AQI lags up to 168 h, rolling means and deviations over 6, 24 and "
     "72 h, rolling pollutant means, recent trends, the mean AQI of the other stations in the same state, and the calendar of the target hour. The AQI category is never used as an input feature from the file; the category "
     "at t, derived from the known current AQI, may be used. An automated test corrupts all data after a cut-off and checks that no earlier feature changes.")
h2("4.3 Base models and combination")
para("All models predict the change from the current AQI and minimise absolute error. The Wide & Deep network has a wide part (current category by state, and target hour) and a deep part (128 and 64 units). "
     "We compare the individual models with four ways of combining them: the equal average; one global weight per horizon, as in the original study; a regime gate, a small softmax network that sets weights "
     "for each forecast from the current category, trend, volatility and model disagreement; and an online hybrid, which updates weights and a bias term after deployment. Persistence, a "
     "climatological median and a GRU are baselines. The GRU was trained on a random sample of 300,000 sequences because of compute limits.")
h2("4.4 Delay-aware regime-adaptive intervals")
para("Two LightGBM models give raw 5% and 95% quantiles, l and u. The conformity score measures how far an outcome falls outside them[32]:")
eq("s(t) = max{ l(t) − y(t+h),  y(t+h) − u(t) }")
para("Each AQI category r at the origin has its own margin q(r), initialised as the 90% conformal quantile of its calibration scores. The interval is [l − q(r), u + q(r)]. After "
     "deployment, the margin follows the observed miss rate:")
eq("q(r) ← q(r) + η · ( m(r, t−h) − α ),   α = 0.10")
para("where m(r, t−h) is the share of forecasts issued at hour t − h in category r that missed. A forecast issued at s is scored at s + h, so it can influence other forecasts only from "
     "that hour on. The margin grows when intervals miss too often and shrinks otherwise. No model is retrained. The step size η is chosen by replaying the calibration blocks. Comparing "
     "static with adaptive and pooled with per-category margins gives a two-by-two ablation.")
para("We also compare with two published online rules. Adaptive conformal inference (ACI)[33] moves the error level and reads the margin from the calibration scores. Conformal PID control[34] tracks the margin and adds an integral of past errors; "
     "we leave out its optional model of the scores. Both are run with one margin and with one margin per category. All methods share the same quantile models, calibration blocks and feedback delay, and each tunes its settings by replaying the calibration blocks. "
     "The category is always that of the AQI when the forecast is issued, because the later category is unknown at that time.")
h2("4.5 Alerts with a set detection rate")
para("Among hours when the AQI is at most 300, an event is an AQI above 300 at t + h. An alert fires when the hybrid forecast exceeds a threshold. The threshold is the largest value that would have missed "
     "at most 20% of calibration events, with a finite-sample correction. This target was fixed before the test data were examined for this task. We also test an adaptive version that uses the tracking rule of Section 4.4.")
para("Hours within one pollution episode are not separate warnings, so we also count episodes: runs of hours above 300 at a station, joined when gaps are 6 h or less. An episode is caught if an alert issued before it began pointed to an hour inside it.")
h2("4.6 Evaluation")
para("We report the mean absolute error (MAE), root mean square error (RMSE) and coefficient of determination (R²), averaged over three random seeds for trained models (one for the GRU). Differences in MAE carry 95% confidence intervals from a bootstrap that resamples whole weeks, since hours and stations within "
     "a week are dependent. Intervals are judged by coverage, width and the Winkler score, where lower is better; differences between interval methods use the same weekly bootstrap.")
h2("4.7 Implementation")
ds = json.loads((R / "dask_scaling.json").read_text())
para(f"Feature construction runs in parallel by station with Dask and processes all 2.59 million rows in {ds['4']:.1f} s with four workers, against {ds['1']:.1f} s with one, a speed-up of "
     f"{ds['1'] / ds['4']:.1f}. At this data size, the transfer of data between processes limits the gain. All experiments ran on a four-core CPU. The original paper also described Spark and multi-GPU training; "
     "the Spark session in that code never processed data, so we make no claims about either.")

h2("4.8 Risk of high pollution")
para("The risk classifier is a LightGBM classifier for the event y(t+h) > 300, with the same inputs as the point forecast. Two versions add inputs in turn: regional inputs (the share of other stations in the region above 200 and 300, their 90th percentile, and the national share), "
     "and GFS forecasts averaged over the 24 h that end at t + h (wind, temperature, humidity, mean and lowest mixing height, and wind speed times mixing height). A region is the state in the older file and a radius of 300 km in the recent one. As a simpler alternative, "
     "a point forecast is trained with a larger weight on outcomes above 300, chosen among 2, 4 and 8 on calibration data.")
para("Two deep baselines read 168 h of history for all stations at once, cut into daily patches. The patch transformer treats each station separately with two attention layers. The graph transformer adds two layers of attention between stations of the same region. Both "
     "predict the change in AQI and the risk probability at 24 and 72 h, on the same splits. They were trained on a CPU for at most 20 epochs with early stopping and one configuration, so they are fair but not exhaustively tuned.")
para("Scores become probabilities in three ways. The fixed map is an isotonic regression fitted on the calibration blocks. The rolling map is refitted every week on the outcomes of the last eight weeks that have already arrived. Finally, a classifier can use its own probability with no map. "
     "The hybrid's AQI forecast always needs a map.")
para("The models, the fixed map, the Brier score at 24 h and the criterion for success, an improvement whose 95% interval excludes zero in both test periods, were written down before training. The rolling map and the own probabilities were added after the first results and are "
     "exploratory. The test periods had been used earlier in this project for other models, so this was not a blind test.")
para("Winter test. After the exploratory analysis we wrote a second plan and published it in the repository before training. It names one procedure, the classifier with regional and weather inputs using its own probability, and one comparison, with the hybrid under the weekly map. Only the dates move: training February to July 2025, gate and calibration blocks in August and September, "
     "and a test on forecasts from October 2025 to March 2026. These months had served as training data before, but no model had been scored on them. The plan also names secondary tests: the limit of 400, 72 h, and a classifier trained on 2015–2018 and applied unchanged.")
para("Further baselines. LightGBM, XGBoost[54] and CatBoost[55] receive the same inputs, the same six random settings and the same 120,000 training rows for tuning on gate blocks, and are then refitted on all rows (one seed). DLinear[47] and a temporal convolutional network (TCN)[48] follow the training scheme of the transformers. The TCN reads the same inputs (one seed). DLinear forecasts from the AQI history alone, as published (three seeds); we replaced a first version with all inputs after seeing its test scores, because it failed in 2026 (24 h MAE 28.44), although it was better in 2019–2020 (30.64). "
     "We leave out seasonal ARIMA, which needs unbroken series; the AQI has long gaps at most stations.")

para("Holdout test. The plan for July 2020 to December 2024 was published before the table was built. For each of eighteen quarters, classifiers are trained on outcomes known before the quarter starts: the latest half year; the latest full year; an older full year, which ends one year before the quarter; and all data since 2018. The first three get the same number of rows. Every fifth week of a training window is held out for early stopping. "
     "The frozen classifier is the one trained on 2015–2018, unchanged. The first hypothesis is that the older full year beats the latest half year, each with its own probability. The second is that the frozen classifier with its own probability beats a point forecast trained on the latest half year under the weekly map. Both use the Brier score at 24 h, the weekly bootstrap and Holm's correction.")
para("Tail losses and thresholds. We refit the LightGBM point forecast with squared error, quantile losses at 0.6 to 0.9, and absolute error with weight 4 on outcomes above 300, and compare them with the classifier by precision, recall, F1 and the area under the precision–recall curve (PR-AUC). The expected calibration error (ECE) uses 20 bins of equal size.")
para("Replay. We issue forecasts for July to December 2026 as a live system would, with readings that arrive 1 to 12 h late, lost hours, or sensors that fail for three days on average, using the 2015–2018 models. If no current AQI can be computed, the last one of the past 24 h is used.")

h2("4.9 Formal setting and statistical conditions")
para("Let F(t) be all readings and forecasts published by hour t, and E = 1 if y(t+h) > c, with c = 300. A forecast is admissible only if every input is a function of F(t). The target of a risk model is")
eq("p(t) = P( y(t+h) > c | F(t) )")
para("Forecasts p with outcomes E are scored on all N test hours by the Brier score, which is proper: its expected value is lowest when p is the true probability.")
eq("BS = (1/N) Σ ( p − E )²  ≈  REL − RES + UNC")
para("With forecasts grouped in K = 20 bins of equal size, the terms are[50]")
eq("REL = Σ w(k) ( p̄(k) − Ē(k) )²,   RES = Σ w(k) ( Ē(k) − Ē )²")
para("and UNC = Ē(1 − Ē). REL measures wrong probabilities, RES the ability to separate risky from safe hours. A monotone map can repair REL but cannot raise RES much.")
para("Condition for a stable probability. If the inputs of events and of non-events keep their distributions and only the base rate moves from π to π′, the right probability p′ follows from the old one[49]:")
eq("logit p′ = logit p + logit π′ − logit π")
para("A model or map from a season with small π therefore states risks that are too low when π′ is large, even if it ranks hours perfectly.")
para("Long-run coverage. Summing the update of Section 4.4 over the T hours that gave feedback in category r leaves only the first and last margins:")
eq("(1/T) Σ m(r) − α = ( q(r, T) − q(r, 0) ) / ( η T )")
para("so the hourly miss rate approaches α whenever the margin stays bounded. This holds for the average over hours, for any sequence of data, but not for each hour or station.")
para("Tests. For two models the hourly loss difference is Δ, with hypotheses H₀: E[Δ] = 0 against H₁: E[Δ] ≠ 0. Hours within a week share weather, so we resample whole weeks, B = 1,000 or more times, and reject H₀ when the 95% percentile interval excludes zero. This is valid if Δ is roughly stationary and nearly independent between blocks[51]. "
     "We check that condition with blocks of two and four weeks, and by resampling stations, alone and together with weeks. For the family of planned comparisons in one period we also give p-values from a normal approximation, adjusted by Holm's method[52].")
para("Decisions. If acting costs C and avoids a loss L, acting pays when p > C/L. With s as the mean expense per hour, the relative value is[53]")
eq("V = ( s(climate) − s(forecast) ) / ( s(climate) − s(perfect) )")
para("where climate means always or never acting, whichever is cheaper. V = 1 is perfect, and V < 0 means the forecast does harm.")
h2("4.A Information available at the forecast time")
table("Table 0: Information audit. t is the forecast origin.", ["Item", "Rule", "Check"],
      [["Readings, lags, rolling means", "Hours up to t; no filling from later hours", "Test: later data corrupted, inputs unchanged"],
       ["Missing values", "Passed as missing, plus a flag for the network", "Test above"],
       ["Scaling, medians", "Fitted on training rows", "Code review"],
       ["Other stations", "Same hour t, own station left out", "Test"],
       ["GFS forecasts", "Latest 00 UTC run started at least 6 h before t", "Test"],
       ["Early stopping, tuning", "Gate blocks only", "Split manifest"],
       ["Fixed maps, margins", "Calibration blocks only", "Split manifest"],
       ["Weekly map, online margins", "Outcomes with t(issue) + h no later than the update", "Test: unknown outcomes altered, forecasts unchanged"],
       ["Splits", "Origin and target in the same part or block", "Test; dates in the split manifest"]], [1.2, 1.7, 1.5])
SHORT = {"Preprocessing": "Cleaning", "Splitting": "Splits"}
num = lambda v: f"{v:,.0f}" if float(v).is_integer() else f"{v:.3f}"
NM = ("Inputs changed by later readings, after cleaning", "Inputs changed by later readings", "Outcomes not equal to the AQI 24 h later, 2015–2019 (share)", "The same, 2025–2026", "The same, 2020–2024", "Rows crossing into the test, 2019–2020", "The same, 2026", "The same, winter", "Holdout windows reaching into the test (of 72)", "Forecasts changed by outcomes not yet known", "ROC area of the best single input")
PL = ("Stuck sensor blanked from its first hour", "Centred mean", "Shift by one row", "Shift by one row", "Shift by one row", "Random split", "Random split", "Random split", "Cut by issue time", "Map without delay", "Category of the outcome")
assert len(lchk) == 11 and lchk["passed"].all() and lchk["caught"].all()
table("Table 0: Automated leakage checks. Each check is repeated with a planted leak, which it must catch. All pass.", ["Stage", "Check", "Result", "Planted leak", "Result with leak"],
      [[SHORT.get(q.stage, q.stage), n, num(q.result), l, num(q["planted result"])] for (_, q), n, l in zip(lchk.iterrows(), NM, PL)], [.8, 1.7, .55, 1.2, .7])
lk0, lk1 = rep.loc["Complete and on time"], rep.loc["Cleaning that looks ahead (earlier tables)"]
para(f"@T<Information audit> lists what each input may use, and @T<Automated leakage> the automated checks; one uses the area under the receiver operating characteristic (ROC) curve. The first automated check found a flaw in our own code: a stuck sensor was blanked from its first repeated hour, although this is only known a day later. We corrected it for the holdout before any score was seen. The other results for 2025–2026 keep the old cleaning; for the 2015–2018 classifier on July to December 2026 the correction leaves the Brier score at {lk0.Brier:.4f} (before: {lk1.Brier:.4f}).")
para("One gap remains. Archived readings may include later corrections, which would make a live system somewhat worse than these results. Section V-R measures the effect of late readings. The gate and calibration blocks alternate in time, so a gate block can follow a calibration block; all of them end before the test period starts.")
para("ALGORITHM 1", AL.CENTER, 8, after=0, keep=True)
para("Issue and update at hour t", AL.CENTER, 8, after=2, keep=True).runs[0].font.small_caps = True
STEPS = ("Input: point models f₁, f₂; quantile models l, u; risk model g; margins q(r); map M; horizon h", "1:  for each forecast s with s + h = t: record its outcome y(t)", "2:  for each category r: q(r) ← q(r) + η ( m(r, t−h) − α )",
         "3:  if a new week starts: refit M on outcomes that arrived in the last 8 weeks", "4:  for each station: build x from F(t); r ← category of the AQI at t", "5:      point forecast ← AQI(t) + ( f₁(x) + f₂(x) ) / 2", "6:      interval ← [ l(x) − q(r), u(x) + q(r) ]",
         "7:      risk ← M( g(x) ), with g trained on at least one full year", "8:      warn if risk > C / L")
for i_, t in enumerate(STEPS):
    p = para(t, AL.LEFT, 8.5, after=8 if t is STEPS[-1] else 0, keep=t is not STEPS[-1], indent=False)
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(.25 + .12 * (len(t) > 3 and t[2:].startswith("      "))), Inches(-.2)
para("Algorithm 1 lists the work of each hour. Outcomes in steps 1 and 3 should be the values the user acts on, here the published AQI (Section V-P).")

h1("5. Results")
h2("5.1 How much of the original score was leakage")
sp = {"random": "Random rows", "chronological": "Later dates", "station": "New stations"}
table("Table 2: Original experiment with and without the AQI category as input.",
      ["Test design", "Category input", "Wide & Deep R²", "LightGBM R²", "Hybrid R²", "Hybrid MAE"],
      [[sp[s], "Yes" if b else "No", *[f"{leak(b, s, m):.3f}" for m in (W, L, "Hybrid")], f"{leak(b, s, 'Hybrid', 'MAE'):.1f}"]
       for s in sp for b in (True, False)]
      + [["Random rows", "Category only", "–", "–", f"{look.R2:.3f} (lookup)", f"{look.MAE:.1f}"]], [1.2, 1.1, 1.1, 1.0, 1.2, .9])
para(f"@T<Original experiment> gives the result. The rebuilt hybrid reaches R² = {leak(True, 'random'):.3f}, close to the 0.941 reported originally. The lookup table alone reaches {look.R2:.3f}, higher than the Wide & Deep network at "
     f"{leak(True, 'random', W):.3f}. Removing the category input lowers the hybrid to {leak(False, 'random'):.3f} and raises its MAE from {leak(True, 'random', 'Hybrid', 'MAE'):.1f} to "
     f"{leak(False, 'random', 'Hybrid', 'MAE'):.1f}. On later dates R² is {leak(False, 'chronological'):.3f}, although MAE is lower at {leak(False, 'chronological', 'Hybrid', 'MAE'):.1f} "
     "because the final period was cleaner and less variable. The same leak explains the near-perfect ROC curve reported before: for AQI above 200, the category input alone separates the classes exactly.")
h2("5.2 Forecast accuracy")
order = [P_, "Climatology", "GRU (24 h window)", L, W, "Global weight", G, A]
nm = {A: "Hybrid (equal average)", "Global weight": "Hybrid (global weight)", G: "Hybrid (regime gate)"}
table("Table 3: Test MAE (R²) by horizon, July 2019 to June 2020.", ["Model", *[f"{h} h" for h in H]],
      [[nm.get(m, m), *[f"{pt.loc[(h, m), 'MAE']:.2f} ({pt.loc[(h, m), 'R2']:.3f})" for h in H]] for m in order], [2.0, 1.1, 1.1, 1.1, 1.1])
c = lambda h, a, b: sg.loc[(h, a, b)]
s24 = c(24, A, P_)
para(f"@T<Test MAE (R²) by horizon> and @F<skill> give the accuracy. The equal average reduces MAE against persistence by {pc(pt.loc[(1, A), 'skill_vs_persistence'])}, {pc(pt.loc[(6, A), 'skill_vs_persistence'])}, "
     f"{pc(pt.loc[(24, A), 'skill_vs_persistence'])} and {pc(pt.loc[(72, A), 'skill_vs_persistence'])} at 1, 6, 24 and 72 h. At 24 h the difference is {-s24.MAE_A_minus_B:.2f} AQI points (95% interval "
     f"{-s24.ci_high:.2f} to {-s24.ci_low:.2f}). An R² of {pt.loc[(1, A), 'R2']:.2f} at 1 h is less impressive than it looks, because persistence already reaches {pt.loc[(1, P_), 'R2']:.2f}: the reported "
     "AQI is built from running averages and changes slowly. Skill should therefore be read against persistence, not from R² alone.")
para(f"Three checks support this result. The hybrid beats persistence at {ss.loc[(24, '2019-20', 'Hybrid'), 'better']:.0f} of {ss.loc[(24, '2019-20', 'Hybrid'), 'stations']:.0f} stations at 24 h. Capping the AQI at its official ceiling of 500, which {pc(cp.loc[24, 'share_above_500'], 1)} of "
     f"test hours exceed, changes the 24 h gain only from {pc(cp.loc[24, 'skill'], 1)} to {pc(cp.loc[24, 'skill_capped'], 1)}. And the GRU is not weaker merely because it saw fewer rows: LightGBM trained on a random sample of the same size, 300,000 rows, still reaches "
     f"{sm[1].MAE:.2f}, {sm[6].MAE:.2f}, {sm[24].MAE:.2f} and {sm[72].MAE:.2f}, below the GRU at every horizon. At 24 h this is slightly better than LightGBM on all rows, so more old data does not always help.")
figure("skill_by_horizon.png", "Figure 2: Reduction in MAE relative to persistence.", 5.6)
para("Averages hide the hours that matter most for health. @T<Error of the hybrid> splits the error by the AQI that followed.")
CT = ("Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe")
bias = lambda x: neg(f"{x.bias:+.1f}")
table("Table 0: Error of the hybrid by observed AQI category, July 2019 to June 2020. Ref. is the MAE of persistence. Bias is forecast minus observed.",
      ["Observed category", "Share of hours", "24 h MAE", "24 h ref.", "24 h bias", "72 h MAE", "72 h ref.", "72 h bias"],
      [[k, pc(ec.loc[(24, "2019-20", "Hybrid", k), "share"], 1), *[x for h in (24, 72) for q in [ec.loc[(h, "2019-20", "Hybrid", k)]] for x in (f"{q.MAE:.1f}", f"{q.Persistence:.1f}", bias(q))]] for k in CT],
      [1.3, .8, .7, .95, .7, .7, .95, .7])
w = lambda h, c="Above 300", per="2019-20", m="Hybrid": ec.loc[(h, per, m, c)]
para(f"The hybrid forecasts too low when the air is bad. For hours above 300 its 24 h bias is {bias(w(24))} points, and at 72 h {bias(w(72))}. It still has a lower error than persistence there ({w(24).MAE:.1f} against {w(24).Persistence:.1f} at 24 h). "
     "Models that minimise absolute error forecast a median, which pulls extreme values toward the centre. Point forecasts should therefore not be used alone to warn of high pollution; the intervals and the alert rule exist for that purpose.")
para("The AQI is itself built from averages over 8 and 24 h, so a forecast 6 h ahead shares most of its averaging window with data already known. As a check, we trained LightGBM to forecast hourly PM2.5, which has no such overlap.")
table("Table 0: Test MAE for hourly PM2.5, July 2019 to June 2020. Values in µg/m³.", ["Model", *[f"{h} h" for h in H]],
      [[n, *[f"{pm[h].loc[k, 'MAE']:.2f}" for h in H]] for k, n in (("Persistence", "Persistence"), ("Same hour, last known day", "Same hour, last known day"), ("LightGBM", "LightGBM"))], [2.4, .9, .9, .9, .9])
pg = [-pm[h].iloc[0]["diff"] / pm[h].loc[pm[h].iloc[0].best_reference, "MAE"] for h in H]
para(f"Against the better of the two references in @T<Test MAE for hourly>, error falls by {pc(pg[0])}, {pc(pg[1])}, {pc(pg[2])} and {pc(pg[3])}.")
h2("5.3 Complex combination does not help")
para(f"The regime gate improves on the equal average at 1 h by only {-c(1, G, A).MAE_A_minus_B:.3f} AQI points, is slightly worse at 6 h, and shows no clear difference at 24 and 72 h. A global weight behaves the same "
     f"way. The online hybrid, tuned on calibration data, changes MAE by {chg(1)}, {chg(6)}, "
     f"{chg(24)} and {chg(72)} at the four horizons. The two base models are similarly accurate, "
     "so there is little for a learned combination to exploit. This matches the well-known finding that simple averages are hard to beat, and we recommend the equal average.")
h2("5.4 Unseen stations and the lockdown")
sk = lambda h, s: 1 - sl.loc[(h, s, A), "MAE"] / sl.loc[(h, s, P_), "MAE"]
table("Table 4: MAE of the equal average, with reduction against persistence in brackets.", ["Test subset", *[f"{h} h" for h in H]],
      [[s, *[f"{sl.loc[(h, s, A), 'MAE']:.2f} ({pc(sk(h, s))})" for h in H]] for s in ("Seen stations", "Unseen stations", "Before lockdown", "Lockdown onward")],
      [1.7, 1.15, 1.15, 1.15, 1.15])
para("The hybrid beats persistence at the 32 unseen stations at every horizon (@T<MAE of the equal>). Their MAE is lower than at seen stations because their air was cleaner, so the reduction against persistence is the fairer measure. "
     f"From the lockdown onward, the gain at 72 h falls from {pc(sk(72, 'Before lockdown'))} to {pc(sk(72, 'Lockdown onward'))}. The model still helps, but its advantage shrinks when conditions change. "
     "This subset also differs in season, so the change cannot be attributed to the lockdown alone.")
h2("5.5 Prediction intervals")
ms = ["Raw quantiles", "Static, pooled", "Adaptive, pooled", "Static, regime", "Adaptive, regime"]
table("Table 5: 90% intervals. Worst gap is the largest coverage error in any AQI category, in percentage points.",
      ["Method", "24 h coverage", "24 h Winkler", "24 h worst gap", "72 h coverage", "72 h Winkler", "72 h worst gap"],
      [[m, *[x for h in (24, 72) for x in (pc(iv.loc[(h, m), "coverage"], 1), f"{iv.loc[(h, m), 'winkler']:.1f}", f"{100 * gap.loc[(h, 'category', m), 'max']:.1f}")]] for m in ms],
      [1.5, .8, .8, .8, .8, .8, .8])
para(f"@T<90% intervals. > and @F<interval_coverage.png> compare the intervals, and @F<episode> shows one episode. A single static margin looks acceptable overall at 72 h ({pc(iv.loc[(72, 'Static, pooled'), 'coverage'], 1)}) but hides errors of up to {100 * gap.loc[(72, 'category', 'Static, pooled'), 'max']:.0f} points "
     f"within a category. Of these variants, the adaptive per-category method has the lowest Winkler score at all four horizons and the smallest worst-category gap: {100 * gap.loc[(24, 'category', 'Adaptive, regime'), 'max']:.1f} points at 24 h and "
     f"{100 * gap.loc[(72, 'category', 'Adaptive, regime'), 'max']:.1f} at 72 h. Most of the gain comes from the per-category margins; online updating adds a further improvement. "
     f"At 72 h, coverage of {pc(iv.loc[(72, 'Adaptive, regime'), 'coverage'], 1)} is still slightly below target. Pooled adaptation alone keeps the average right but not the categories.")
worst = lambda h, m: f"{100 * pb[h].loc[m, 'gap']:.1f}"
wd = lambda h, m: "–" if m == OURS else neg(f"{pb[h].loc[m, 'winkler_diff']:+.1f} ({pb[h].loc[m, 'winkler_diff_low']:+.1f} to {pb[h].loc[m, 'winkler_diff_high']:+.1f})")
table("Table 0: Comparison with published online rules. Winkler difference is against the proposed rule, with a 95% interval; positive values favour the proposed rule.",
      ["Method", "24 h worst gap", "24 h Winkler difference", "72 h worst gap", "72 h Winkler difference"],
      [[n, *[x for h in (24, 72) for x in (worst(h, m), wd(h, m))]] for m, n in ((f"{ACI}, one margin", "ACI, one margin"), (f"{PID}, one margin", "PID, one margin"),
        (f"{ACI}, per category", "ACI, per category"), (f"{PID}, per category", "PID, per category"), (OURS, "Proposed, per category"))], [1.7, .8, 1.7, .8, 1.7])
para(f"With a single margin, both published rules in @T<Comparison with published> leave category errors of {min(100 * pb[h].loc[f'{m}, one margin', 'gap'] for h in (24, 72) for m in (ACI, PID)):.0f} to {max(100 * pb[h].loc[f'{m}, one margin', 'gap'] for h in (24, 72) for m in (ACI, PID)):.0f} points. With one margin per category they come close to the proposed rule, and no Winkler difference "
     "between the per-category versions is clear at 24 or 72 h. The proposed rule has the smallest worst gap in both columns, but the bootstrap intervals of those differences include zero. We therefore claim no advantage for the update rule itself: the gain comes from giving each "
     "AQI category its own margin. The proposed rule is simply the plainest of the three.")
figure("interval_coverage.png", "Figure 3: Coverage of 90% intervals at 24 h, by AQI category and by month.")
figure("episode_example.png", "Figure 4: 24 h forecasts during the autumn 2019 pollution episode at one Delhi station.")
h2("5.6 Early warning")
table("Table 6: Alerts for transitions into Very Poor air (AQI above 300).", ["Horizon", "Rule", "Detected", "Precision", "Hours with alert"],
      [[f"{h} h", r.replace(" %", "%"), pc(al.loc[(h, r), "detected"], 1), pc(al.loc[(h, r), "precision"], 1), pc(al.loc[(h, r), "alert_share"], 1)]
       for h in (6, 24, 72) for r in ("Forecast above 300", "Static 80 % rule", "Adaptive 80 % rule")], [.9, 1.9, 1.0, 1.0, 1.3])
m24 = pd.read_csv(R / "alerts_monthly.csv").query("horizon == 24 and rule == 'Static 80 % rule'")
para("Comparing the forecast with 300 misses most events (@T<Alerts for transitions>), because a forecast of the median is cautious about extremes. The calibrated rule meets its 80% target at every horizon over the year. The price is more false alarms: "
     f"at 24 h, precision falls from {pc(al.loc[(24, 'Forecast above 300'), 'precision'])} to {pc(al.loc[(24, 'Static 80 % rule'), 'precision'])}. The target holds on average, not every month: among months with at least 100 event hours, "
     f"24 h detection ranged from {pc(m24.detected.min())} to {pc(m24.detected.max())}. The adaptive version was steadier across months but issued more alerts, at 72 h in {pc(al.loc[(72, 'Adaptive 80 % rule'), 'alert_share'])} of hours, "
     "so we recommend the static rule.")
E = lambda h, rule, per="2019-20", m="Hybrid": ae.loc[(h, per, m, rule)]
FX, CL = "Forecast above 300", "Calibrated"
table("Table 0: Alerts counted by pollution episode, July 2019 to June 2020. A false run is a run of alerts with no hour above 300 among its target hours.",
      ["Horizon", "Rule", "Episodes caught", "Median warning", "False runs"],
      [[f"{h} h", k, pc(E(h, k).episodes_caught), f"{E(h, k).median_warning_h:.0f} h", pc(E(h, k).false_runs)] for h in (6, 24, 72) for k in (FX, CL)], [.8, 1.7, 1.1, 1.1, .9])
para(f"Counting {E(24, CL).episodes:,.0f} episodes instead of hours gives a similar picture (@T<Alerts counted>). At 24 h the calibrated rule catches {pc(E(24, CL).episodes_caught)} of episodes before they begin, against {pc(E(24, FX).episodes_caught)} for the plain rule, "
     f"and the median first warning comes {E(24, CL).median_warning_h:.0f} h ahead instead of {E(24, FX).median_warning_h:.0f} h. However, {pc(E(24, CL).false_runs)} of its alert runs are false.")
h2("5.7 Ablation and explanation")
f = ab.loc["Full model", "MAE"]
para(f"We removed parts of LightGBM at 24 h (one seed). Pollutant inputs and AQI history each lower MAE by about one point. Training on complete rows only, as in the original study, raises it by {ab.loc['Train on complete rows only', 'MAE'] - f:.2f}. Three choices we expected to help did not: "
     f"removing neighbour context, removing the calendar, and predicting the level instead of the change each gave slightly lower error ({ab.loc['No neighbour context', 'MAE']:.2f}, {ab.loc['No calendar', 'MAE']:.2f} and "
     f"{ab.loc['Predict level, not change', 'MAE']:.2f} against {f:.2f}). We did not change the model afterwards, because that would select it on the test set.")
gshare = shp.loc[[c for c in shp.index if c.startswith("gfs_")]].sum()
figure("risk_shap.png", "Figure 0: SHAP values of the 24 h risk classifier with weather forecasts, July to December 2026. Each point is one forecast.")
figure("risk_shap_groups.png", "Figure 0: Share of the total absolute SHAP value by input (%), for seasons, regions and outcomes, July to December 2026.")
figure("risk_cases.png", "Figure 0: (a) Combined contribution of forecast mixing height and ventilation. (b) An event given a high risk, built up from the average forecast. (c) The missed event with the median stated risk among October to December events given less than 20%.")
para(f"@F<risk_shap.png>, @F<risk_shap_groups.png> and @F<risk_cases.png> explain the risk classifier of Section 5.9 with SHapley Additive exPlanations (SHAP). The current AQI and recent PM2.5 dominate. Weather forecasts carry {pc(gshare['all'])} of the total contribution, {pc(gshare['Monsoon'])} in the monsoon and {pc(gshare['Post-monsoon'])} after it. Low mixing heights raise the stated risk, as expected. Before hours above 300 or 400 the model leans more on the current AQI and PM2.5 and less on the weather, so it mostly extends pollution that is already high. "
     f"The two single cases show the pattern behind misses: at {cases.station[1].split(' - ')[0]}, the AQI went from {cases.aqi_now[1]:.0f} to {cases.aqi_24h[1]:.0f} in a day while recent readings gave little sign of it, and the stated risk was {pc(cases.probability[1])}. These values describe how the model uses its inputs, not what causes pollution.")

h2("5.8 Does the 2015–2018 model still work in 2026?")
para("The Kaggle data end in 2020. For the present situation we use readings from 219 CPCB stations between 19 February 2025 and 24 December 2026 from OpenAQ[39], the newest available when this was written, with the AQI computed as in Section III. After removing impossible values and sensors stuck for a day or more, "
     "215 stations have at least half a year of valid AQI. CO was converted from µg/m³ where its label changed.")
para("Every model in this section uses the same inputs, computed the same way in both periods: seven pollutants, AQI history and the calendar. The frozen model is trained on 2015–2018 and never sees recent data. The retrained model uses "
     f"February 2025 to March 2026, with half of the hours drawn at random so that both training sets are of similar size ({rn['old_train']:,} and {rn['train']:,} rows). Alternate blocks of April to June 2026 serve for early stopping and "
     f"calibration, and July to 24 December 2026 is the test period ({rn['test']:,} rows at 24 h). We then add weather measured at the stations, and an upwind term: the mean AQI and PM2.5 of stations within 150 km, "
     "weighted by distance and by how closely each lies in the direction the wind comes from. Only weather observed at the forecast origin is used. Point results average the error of three random seeds; the interval and alert results use the first seed.")
rm = {"Persistence": "Persistence", FZ: "LightGBM, trained 2015–2018 (frozen)", RT: "LightGBM, trained 2025–2026", WX: "  + weather", UP: "  + weather + upwind neighbours", NN: "Wide & Deep, all inputs", HF: "Hybrid, all inputs"}
table("Table 8: Test MAE (R²), July to December 2026.", ["Model", *[f"{h} h" for h in H]],
      [[n, *[f"{rp.loc[(h, m), 'MAE']:.2f} ({rp.loc[(h, m), 'R2']:.3f})" for h in H]] for m, n in rm.items()], [2.5, 1.0, 1.05, 1.05, 1.05])
table("Table 9: Change in MAE between models, with 95% intervals. Negative values favour the first model.", ["Comparison", *[f"{h} h" for h in H]],
      [[n, *[ci(h, a, b) for h in H]] for n, a, b in (("Frozen vs persistence", FZ, "Persistence"), ("Retrained vs frozen", RT, FZ), ("Adding weather", WX, RT), ("Adding upwind", UP, WX), ("Hybrid vs frozen", HF, FZ))],
      [1.35, 1.3, 1.3, 1.3, 1.3])
para(f"@T<Test MAE (R²), July> gives the errors and @T<Change in MAE> the differences. The frozen model beats persistence at every horizon, by {rng([rsk(h, FZ) for h in H])}, although its training data ended seven and a half years before the test began. Retraining on recent data gives a small gain at 1 and 6 h "
     f"({-rs.loc[(1, RT, FZ), 'diff']:.2f} and {-rs.loc[(6, RT, FZ), 'diff']:.2f} points) and no clear gain at 24 or 72 h. Weather lowers error by {-rs.loc[(24, WX, RT), 'diff']:.2f} points at 24 h and {-rs.loc[(72, WX, RT), 'diff']:.2f} at 72 h, slightly raises it at 1 h, and makes no clear difference at 6 h. "
     f"The upwind term adds {-rs.loc[(6, UP, WX), 'diff']:.2f} points or less at 1 and 6 h and nothing clear beyond. The hybrid with all inputs is the most accurate at 1, 6 and 24 h; at 72 h it is not clearly better than the frozen model. "
     "Persistence is again a demanding reference: at 1 h it already reaches R² = " + f"{rp.loc[(1, 'Persistence'), 'R2']:.3f}.")
HB = "Hybrid"
table("Table 0: Further point baselines: 24 h MAE. One seed for the tuned libraries.", ["Model", "2019–20", "2026"],
      [[n, *[f"{tp[k].loc[n, 'MAE_common' if 'week' in n else 'MAE']:.2f}" for k in ("2019", "2026")]] for n in ("Persistence", "Same hour, one week before", "LightGBM, tuned", "XGBoost, tuned", "CatBoost, tuned")]
      + [[n, *[f"{fu[k, 24].loc[(n, FIX), 'MAE']:.2f}" if (n, FIX) in fu[k, 24].index else "–" for k in (2019, 2026)]] for n in ("DLinear", "TCN", "Patch transformer", "Graph transformer")]
      + [["Hybrid", *[f"{tp[k].loc[HB, 'MAE']:.2f}" for k in ("2019", "2026")]]], [2.2, .8, .8])
para("Tuning changes little (@T<Further point>): the six settings of each library differ by only a few percent on the gate blocks, and the three tuned libraries end within half a point of each other. The hybrid stays slightly ahead, by an amount too small to matter in practice. Repeating the value of a week ago is far worse than persistence, so a weekly cycle alone is no useful guide.")
table("Table 10: 90% intervals on July to December 2026. Worst gap is the largest coverage error in any AQI category, in percentage points.",
      ["Model and margin", "24 h coverage", "24 h Winkler", "24 h worst gap", "72 h coverage", "72 h Winkler", "72 h worst gap"],
      [[f"{m}, {g}", *[x for h in (24, 72) for x in (pc(ri.loc[(h, m, g), "coverage"], 1), f"{ri.loc[(h, m, g), 'winkler']:.1f}", f"{100 * ri.loc[(h, m, g), 'worst_category_gap']:.1f}")]]
       for m in ("Frozen", "Retrained") for g in ("static", "adaptive")], [1.5, .8, .8, .8, .8, .8, .8])
cov = lambda h, m, c: pc(rc.loc[(h, m), c], 1)
para(f"The adaptive rule lowers the Winkler score in every case (@T<90% intervals on>) and brings overall coverage closer to 90%. For the retrained model at 72 h it cuts the worst category gap from {100 * ri.loc[(72, 'Retrained', 'static'), 'worst_category_gap']:.1f} to "
     f"{100 * ri.loc[(72, 'Retrained', 'adaptive'), 'worst_category_gap']:.1f} points. It is not a full remedy: for the frozen model at 72 h the worst gap grows from {100 * ri.loc[(72, 'Frozen', 'static'), 'worst_category_gap']:.1f} to {100 * ri.loc[(72, 'Frozen', 'adaptive'), 'worst_category_gap']:.1f} points, "
     f"and at 24 h gaps of {100 * ri.loc[(24, 'Retrained', 'adaptive'), 'worst_category_gap']:.1f} and {100 * ri.loc[(24, 'Frozen', 'adaptive'), 'worst_category_gap']:.1f} points remain, larger than the {100 * worst_a:.1f} points found in Section 5.5. "
     f"The growth at 72 h comes from the Severe category, where the adaptive intervals cover {cov(72, 'Frozen, adaptive', 'Severe')} of outcomes: they are too wide, not too narrow. These hours are rare, so their margin receives few updates, and the estimate is uncertain "
     f"(95% interval of the worst gap: {100 * rc.loc[(72, 'Frozen, adaptive'), 'low']:.1f} to {100 * rc.loc[(72, 'Frozen, adaptive'), 'high']:.1f} points, against {100 * rc.loc[(72, 'Frozen, static'), 'low']:.1f} to {100 * rc.loc[(72, 'Frozen, static'), 'high']:.1f} for the static margin).")
z = lambda h, m: ec.loc[(h, "2026", m, "Above 300")]
para(f"High pollution remains the weak point. When the AQI exceeded 300 in 2026, the 24 h error was {z(24, FZ).Persistence:.1f} for persistence, {z(24, FZ).MAE:.1f} for the frozen model and {z(24, HF).MAE:.1f} for the hybrid, so the hybrid's lower average error does not extend to the worst hours. "
     f"The biases were {bias(z(24, FZ))} and {bias(z(24, HF))} points. The frozen model has a lower 24 h error than persistence at {ss.loc[(24, '2026', FZ), 'better']:.0f} of {ss.loc[(24, '2026', FZ), 'stations']:.0f} stations, and the hybrid at {ss.loc[(24, '2026', HF), 'better']:.0f}.")
E26 = lambda h, m, rule=CL: E(h, rule, "2026", m)
table("Table 0: Alert rules on July to December 2026.", ["Horizon", "Model and rule", "Hours detected", "Precision", "Episodes caught"],
      [[f"{h} h", f"{n}, {k.lower()}", pc(E26(h, m, k).detected), pc(E26(h, m, k).precision), pc(E26(h, m, k).episodes_caught)] for h in (24, 72) for m, n in ((FZ, "Frozen"), (HF, "Hybrid")) for k in (FX, CL)], [.7, 2.3, .9, .9, .9])
para(f"The 80% target does not carry over reliably (@T<Alert rules>). At 24 h the frozen model's rule, calibrated on 2019 data, detects {pc(E26(24, FZ).detected)} of event hours, below target but far above the {pc(E26(24, FZ, FX).detected)} of the plain rule. "
     f"The hybrid's rule, calibrated on blocks of April to June 2026, detects {pc(E26(24, HF).detected)}, but with a precision of only {pc(E26(24, HF).precision)}: spring data led to a threshold of {E26(24, HF).threshold:.0f}, which is too low for autumn and winter. "
     "Thresholds should therefore be calibrated on the same season and checked regularly.")

h2("5.9 Risk of high pollution")
NM = {CUR: "Current hybrid", "Current AQI only": "Current AQI only", "Weighted point forecast": "Weighted point forecast", SEV: "Risk classifier", REG: "  + regional inputs", GFS: "  + weather forecasts", PAT: "Patch transformer", GRA: "Graph transformer"}
def planned(p, m):
    if m == "Weighted point forecast":
        q = sv[p, 24].loc[m]
        return [b4(q.brier), neg(f"{q['diff']:+.4f} ({q.diff_low95:+.4f} to {q.diff_high95:+.4f})")]
    if (m, FIX) not in fu[p, 24].index:
        return ["–", "–"]
    return [b4(fu[p, 24].loc[(m, FIX), "brier"]), "–" if m == CUR else sd(p, 24, m, FIX)]
table("Table 0: Planned test: Brier score for AQI above 300 at 24 h with the fixed map. Differences are against the current hybrid, with 95% intervals; negative values are better. The hybrid has one seed in 2019–2020; trained models otherwise have three.",
      ["Model", "2019–20", "Difference", "2026", "Difference"], [[n, *planned(2019, m), *planned(2026, m)] for m, n in NM.items()], [1.55, .7, 1.5, .7, 1.5])
x19, x26 = fu[2019, 24], fu[2026, 24]
para(f"@T<Planned test> gives the planned test. In 2019–2020 the risk classifier with regional inputs lowers the Brier score by {pc(-x19.loc[(REG, FIX), 'diff'] / x19.loc[(CUR, FIX), 'brier'])}, and its interval excludes zero. In 2026 the best version, without extra inputs, is {pc(-x26.loc[(SEV, FIX), 'diff'] / x26.loc[(CUR, FIX), 'brier'])} better, "
     f"but its interval reaches zero. The criterion was therefore not met. Weighting high-pollution hours in the point forecast did not help in either period. At 72 h no risk classifier beat the hybrid with the fixed map.")
para(f"The ranking of hours tells a different story. With the same number of alerts as the calibrated rule of Section 4.5, the version with weather forecasts detects {pc(x26.loc[(GFS, FIX), 'detected_at_budget'])} of events in 2026, against {pc(x26.loc[(CUR, FIX), 'detected_at_budget'])} for the hybrid. "
     "The weakness lay in turning a good ranking into probabilities: the calibration blocks of 2026 fall in April to June, when 4.1% of hours are above 300, against 7.8% in the test period, and in a different season.")
h2("5.A Where the probabilities come from")
table("Table 0: Exploratory test: Brier score at 24 h by source of the probability.", ["Model", *[f"{y}, {k}" for y in ("2019–20", "2026") for k in ("fixed", "rolling", "own")]],
      [[NM[m], *[b4(fu[p, 24].loc[(m, k), "brier"]) if (m, k) in fu[p, 24].index else "–" for p in (2019, 2026) for k in (FIX, ROL, OWN)]] for m in (CUR, SEV, REG, GFS, PAT, GRA)], [1.55, .8, .8, .8, .8, .8, .8])
figure("severe_difference.png", "Figure 0: Brier score at 24 h compared with the current hybrid, with 95% intervals. The fixed map is compared with the hybrid under the fixed map; the other two are compared with the hybrid under the rolling map.")
para(f"In 2026 the source of the probability changes the conclusion (@T<Exploratory>, @F<severe_difference.png>). With the fixed map, weather forecasts seem useless. With the rolling map the same model beats the hybrid under the same map ({sdt(2026, 24, GFS, ROL)}). Its own probabilities, never refitted, do slightly better still "
     f"({sdt(2026, 24, GFS, OWN)}), a gain of {pc(-own['diff'] / best.brier)}. Applying the fixed map to that model raised its Brier score by {-x26.loc[(GFS, OWN), 'roll']:.4f} (95% interval {-x26.loc[(GFS, OWN), 'roll_high95']:.4f} to {-x26.loc[(GFS, OWN), 'roll_low95']:.4f}).")
para(f"@F<severe_reliability.png> shows how well the probabilities are calibrated. Using a model's own output is not a rule for every model. The transformers' own probabilities were as good as the classifier's in 2019–2020 for the patch version, but failed in 2026: the Brier score rose to {b4(x26.loc[(PAT, OWN), 'brier'])} and {b4(x26.loc[(GRA, OWN), 'brier'])}. When the graph transformer "
     f"gave a chance of about {pc(rl.loc[(GRA, OWN, 6), 'forecast'])}, the AQI exceeded 300 only {pc(rl.loc[(GRA, OWN, 6), 'observed'])} of the time. The risk classifier with weather forecasts was also overconfident, but much less: {pc(rl.loc[(GFS, OWN, 6), 'observed'])} at a stated {pc(rl.loc[(GFS, OWN, 6), 'forecast'])}. "
     "Links between stations did not improve the transformer in either period.")
figure("severe_reliability.png", "Figure 0: Stated probability and observed share of AQI above 300 at 24 h, July to December 2026. Points on the dashed line are perfectly calibrated.")
y19, y26 = fu[2019, 72], fu[2026, 72]
para(f"In 2019–2020 the advantage of the risk classifier over the hybrid is no longer clear once the hybrid also gets the rolling map ({sdt(2019, 24, REG, ROL)}): part of the planned gain came from the hybrid's ageing map. At 72 h the best scores come from the patch transformer in 2019–2020 "
     f"({b4(y19.loc[(PAT, OWN), 'brier'])}) and from the risk classifier with weather forecasts in 2026 ({b4(y26.loc[(GFS, OWN), 'brier'])}), but neither is clearly better than the hybrid. Weekly refitting did not help at 72 h in 2026: the hybrid went from {b4(y26.loc[(CUR, FIX), 'brier'])} to {b4(y26.loc[(CUR, ROL), 'brier'])}.")
h2("5.B When and where high pollution occurs")
def gl(split):
    return [g for g in dict.fromkeys(gr.loc[split].index.get_level_values(0))]
order_ = [("Season", g) for g in ("Monsoon (Jun-Sep)", "Post-monsoon (Oct-Nov)", "Winter (Dec-Feb)")] + [("Region", g) for g in ("Indo-Gangetic Plain", "Elsewhere")] + [("Main pollutant", g) for g in ("PM2.5", "PM10")] + \
         [("Forecast mixing height", g) for w_ in ("Low", "Middle", "High") for g in gl("Forecast mixing height") if g.startswith(w_)]
show = {"Season": "", "Region": "", "Main pollutant": "Main pollutant ", "Forecast mixing height": "Mixing height: "}
sk = lambda s_, g, m: neg(f"{gr.loc[(s_, g, m), 'skill_vs_base_rate'] + 0:.2f}".replace("-0.00", "0.00"))
table("Table 0: High-pollution hours and skill at 24 h by group, July to December 2026. Skill is one minus the Brier score divided by that of always forecasting the group's own event rate; all models use the rolling map. December is the only winter month.",
      ["Group", "Share above 300", "Hybrid", "Classifier", "+ weather"], [[(show[a] + (b if a != "Forecast mixing height" else b[0].lower() + b[1:])).replace("(Jun-Sep)", "(Jun–Sep)").replace("(Oct-Nov)", "(Oct–Nov)").replace("(Dec-Feb)", "(Dec–Feb)"), pc(gr.loc[(a, b, CUR), "event_rate"], 1), sk(a, b, CUR), sk(a, b, SEV), sk(a, b, GFS)] for a, b in order_], [2.4, .9, .75, .85, .85])
lo_, hi_ = [g for g in gl("Forecast mixing height") if g.startswith("Low")][0], [g for g in gl("Forecast mixing height") if g.startswith("High")][0]
er = lambda a, b: pc(gr.loc[(a, b, CUR), "event_rate"], 1)
para(f"High-pollution hours are concentrated (@T<High-pollution hours>). They follow {er('Forecast mixing height', lo_)} of forecasts when the predicted mixing height is in its lowest third, and {er('Forecast mixing height', hi_)} when it is in the highest. They are ten times as common in the Indo-Gangetic Plain ({er('Region', 'Indo-Gangetic Plain')}) as elsewhere "
     f"({er('Region', 'Elsewhere')}), and far more common when PM2.5 rather than PM10 sets the AQI ({er('Main pollutant', 'PM2.5')} against {er('Main pollutant', 'PM10')}). This agrees with the known role of shallow winter mixing layers, although the comparison is an association and mixing height also follows the season. "
     "All models have most skill where high-pollution hours are common and little in the monsoon, when they are rare.")

h2("5.C A winter never scored before")
def wr(h, lim, m, k, name, ref=False):
    q = win[h].loc[(lim, m, k)]
    return [name, b4(q.brier), "–" if ref else iv3(q.vs_hybrid, q.vs_hybrid_low, q.vs_hybrid_high) if m in (OLDC, OLDP) else iv3(q["diff"], q.low95, q.high95), b4(q.reliability), b4(q.resolution)]
table("Table 0: Winter test, October 2025 to March 2026, 24 h, AQI above 300. The planned comparison is in the first two rows. Differences are against the hybrid with the weekly map. The uncertainty term is " + b4(wh.uncertainty) + ". The base-rate correction uses the true winter rate and is a diagnosis, not a forecast.",
      ["Model and probability", "Brier", "Difference (95% interval)", "REL", "RES"],
      [wr(24, 300, CUR, RO, "Hybrid, weekly map", True), wr(24, 300, GFS, WO, "Classifier 2025 + weather, own"), wr(24, 300, CUR, WF, "Hybrid, fixed map"), wr(24, 300, GFS, WF, "Classifier 2025 + weather, fixed map"), wr(24, 300, GFS, RO, "Classifier 2025 + weather, weekly map"),
       wr(24, 300, GFS, WR, "Classifier 2025 + weather, base rate corrected"), wr(24, 300, OLDP, RO, "LightGBM forecast 2015–18, weekly map"), wr(24, 300, OLDC, WO, "Classifier 2015–18, own"), wr(24, 300, OLDC, RO, "Classifier 2015–18, weekly map")], [1.75, .6, 1.5, .6, .6])
wfix, wrol, wcor = (W24.loc[(300, GFS, k)] for k in (WF, RO, WR))
para(f"The planned hypothesis is rejected (@T<Winter test>, @F<winter_weekly.png>): the selected procedure is clearly worse than the hybrid ({ivt(wo['diff'], wo.low95, wo.high95)}). The decomposition shows why. Its resolution, {b4(wo.resolution)}, equals the hybrid's, {b4(wh.resolution)}, so it separates risky from safe hours as well. Its reliability term is {b4(wo.reliability)} against {b4(wh.reliability)}. "
     f"It stated a mean risk of {pc(wo.mean_prob)} when {pc(wo.event_rate)} of hours were above 300. In its training months only 2.7% were.")
figure("winter_weekly.png", "Figure 0: Weekly mean of the stated risk and the observed share of hours above 300 in the winter test (first seed).")
para(f"The base-rate condition of Section 4.9 explains most of this. Correcting for the true winter rate lowers the Brier score from {b4(wo.brier)} to {b4(wcor.brier)}. The rest, compared with {b4(wrol.brier)} under the weekly map, may come from inputs whose relation to the outcome also changed. The weekly map needs no knowledge of the coming season and brings the classifier level with the hybrid "
     f"({ivt(wrol['diff'], wrol.low95, wrol.high95)}). The fixed map from August and September harms the hybrid most: {b4(W24.loc[(300, CUR, WF), 'brier'])}.")
osec, o26 = W24.loc[(300, OLDC, WO)], unc["2026"].loc[(OLDC, OWN)]
para(f"The classifier trained on 2015–2018 behaves differently. Seven years old, on partly different stations, it needs no recalibration for this outcome: its reliability term is {b4(wold.reliability)}. The planned secondary comparison, with the point forecast trained on the same years, favours it narrowly ({ivt(osec['diff'], osec.low95, osec.high95)}). Two comparisons that were not planned point the same way: "
     f"it beats the hybrid trained on recent data in this winter ({ivt(osec.vs_hybrid, osec.vs_hybrid_low, osec.vs_hybrid_high)}) and in July to December 2026 ({ivt(o26['diff'], o26['1 week low'], o26['1 week high'])}). Its training data contain four full annual cycles; the winter model's contain none. "
     "The same own-probability rule therefore worked in July to December 2026, when the training data included the previous winter, and failed here. This suggested that covering all seasons matters more than recency. Because the two training sets also differ in size and stations, we tested it separately (Section V-O).")
x4o, x4h, x4r = (W24.loc[(400, m, k)] for m, k in ((GFS, WO), (CUR, RO), (GFS, RO)))
v7o, v7h, v7c = win[72].loc[(300, GFS, WO)], win[72].loc[(300, CUR, RO)], win[72].loc[(300, OLDC, WO)]
para(f"Severe category. Above 400 ({pc(x4h.event_rate, 1)} of hours) the pattern repeats: the hybrid with the weekly map scores {b4(x4h.brier)}, a classifier trained for this limit {b4(x4o.brier)} with its own probability and {b4(x4r.brier)} with the weekly map, both clearly worse. It had seen only 712 training hours above 400. Point forecasts of the hybrid are {-wh.bias_above_300:.0f} points too low above 300 and {-wh.bias_above_400:.0f} above 400. "
     f"At 72 h the planned procedure fails more badly ({b4(v7o.brier)} against {b4(v7h.brier)}), and the 2015–2018 classifier scores {b4(v7c.brier)}. The hybrid's mean error is no better than persistence in this winter ({wh.MAE:.1f} against {wh.MAE_persistence:.1f} at 24 h), probably because it was trained without a full one.")
h2("5.D Are the warnings useful?")
WN = {CUR: "Hybrid, weekly map", GFS: "Classifier 2025, weekly map", OLDC: "Classifier 2015–18, own"}
RL = {"as many alerts as events": "1×", "twice as many alerts as events": "2×", "four times as many": "4×"}
def wrow(rule, m):
    q = warn["winter"].loc[(rule, m)]
    return [f"{RL[rule]} {WN[m]}", f"{pc(q.detected)} ({100 * q.det_low:.0f}–{100 * q.det_high:.0f})", f"{pc(q.precision)} ({100 * q.pre_low:.0f}–{100 * q.pre_high:.0f})", pc(q.episodes_caught), f"{q.false_alert_hours_per_station_week:.1f}", f"{q.median_run_hours:.0f} h", f"{q.median_lead_hours:.0f} h"]
table("Table 0: Warnings 24 h ahead for hours at or below 300 when issued, winter test, at equal alert budgets. 1×, 2× and 4× give the number of alert hours relative to event hours. Brackets hold 95% intervals from resampling weeks. False alarms are alert hours without an event, per station and week.",
      ["Budget and model", "Detected", "Precision", "Episodes caught", "False alarms", "Run", "Lead"], [wrow(k, m) for k in RL for m in WN], [1.6, .9, .9, .75, .65, .5, .6])
wa = lambda k, m, c: warn["winter"].loc[(k, m), c]
K1, K2, K4 = RL
VH = lambda c, m: neg(f"{val.loc[(c, m), 'value']:.2f}")
figure("warning_value.png", "Figure 0: Winter test. (a) Precision against the share of new hours above 300 detected; the dotted line is the event rate. (b) Relative value of acting on the forecast, by the cost of acting divided by the loss it avoids.")
para(f"At equal budgets the 2015–2018 classifier detects more at every level (@T<Warnings 24 h>, @F<warning_value.png>), {pc(wa(K1, OLDC, 'detected'))} against {pc(wa(K1, CUR, 'detected'))} for the hybrid when alerts are as many as events. The area under the precision–recall curve for new exceedances is {wold.ap_low:.2f} against {wh.ap_low:.2f}. Warnings remain costly: to detect {pc(wa(K4, OLDC, 'detected'))} of events, "
     f"four of five alert hours are false, about {wa(K4, OLDC, 'false_alert_hours_per_station_week'):.0f} per station and week.")
para(f"Whether this is acceptable depends on the action. For measures that cost a tenth of the loss they avoid, such as advice to wear a mask, the relative value is {VH(.1, OLDC)} for the 2015–2018 classifier and {VH(.1, CUR)} for the hybrid. At a ratio of 0.5, such as closing schools or stopping construction might reach, it is {VH(.5, OLDC)} and {VH(.5, CUR)}. "
     "We see no basis for costly restrictions triggered by these forecasts alone. The cost ratios are illustrations, not estimates.")
h2("5.E Robustness of the comparisons")
UR = [("2019", REG, FIX, "2019–20: classifier + region, fixed (planned)"), ("2026", SEV, FIX, "2026: classifier, fixed (planned)"), ("2026", GFS, FIX, "2026: classifier + weather, fixed (planned)"), ("2026", GFS, OWN, "2026: classifier + weather, own"), ("winter", GFS, OWN, "Winter: classifier + weather, own (planned)"), ("2026", OLDC, OWN, "2026: classifier 2015–18, own"), ("winter", OLDC, OWN, "Winter: classifier 2015–18, own")]
rob = lambda q, t: neg(f"{1000 * q[t + ' low']:+.1f} to {1000 * q[t + ' high']:+.1f}")
table("Table 0: Brier difference from the hybrid (×1000) under other resampling schemes. All columns are 95% intervals. The hybrid uses the fixed map where the model does, else the weekly map.",
      ["Period and model", "Diff.", "1 week", "4 weeks", "Stations", "Weeks and stations"],
      [[n, neg(f"{1000 * q['diff']:+.1f}"), rob(q, "1 week"), rob(q, "4 weeks"), rob(q, "stations"), rob(q, "weeks and stations")] for k, m, h_, n in UR for q in [unc[k].loc[(m, h_)]]], [1.7, .65, .85, .85, .85, .85])
hp = lambda k, m: f"{unc[k].loc[(m, FIX), 'p_holm']:.4f}".rstrip("0") if unc[k].loc[(m, FIX), "p_holm"] < .01 else f"{unc[k].loc[(m, FIX), 'p_holm']:.2f}"
para(f"The conclusions do not depend on the block length (@T<Brier difference>). After Holm's correction the two planned comparisons of 2019–2020 stay significant (p = {hp('2019', SEV)} without and {hp('2019', REG)} with regional inputs), and none of the three of 2026 is (p ≥ {hp('2026', SEV)}). The advantage of the 2015–2018 classifier in July to December 2026 just reaches zero when weeks and stations are resampled together, and is clearer in the winter. "
     "Resampling cannot create new seasons, so these intervals understate the uncertainty about other years.")
RN = ("LightGBM", "XGBoost", "CatBoost")
table("Table 0: Tuned risk classifiers and further networks: Brier score at 24 h, own probability.", ["Model", "2019–20", "2026"],
      [[f"{n}, tuned", *[b4(unc[k].loc[(f"Tuned {n}", OWN), "brier"]) for k in ("2019", "2026")]] for n in RN] + [[n, *[b4(fu[k, 24].loc[(n, OWN), "brier"]) if (n, OWN) in fu[k, 24].index else "–" for k in (2019, 2026)]] for n in ("DLinear", "TCN", PAT, GRA)]
      + [["Classifier of this paper, all inputs", b4(fu[2019, 24].loc[(REG, OWN), "brier"]), b4(fu[2026, 24].loc[(GFS, OWN), "brier"])], ["Hybrid, weekly map", b4(fu[2019, 24].loc[(CUR, ROL), "brier"]), b4(fu[2026, 24].loc[(CUR, ROL), "brier"])]], [2.2, .8, .8])
para("@T<Tuned risk> adds tuned models and further networks. With the same inputs, tuned LightGBM, XGBoost and CatBoost classifiers score within 0.0005 of each other and of our classifier in both periods. The gain therefore comes from forecasting the event directly and from the inputs, not from a particular library. Among the networks, the TCN comes closest in 2026 and, unlike the transformers, is not overconfident there, although it has one seed. None beats the boosted trees in that period.")

h2("5.F An independent holdout, 2020 to 2024")
NAME = {"A": "Latest half year", "B": "Latest full year", "C": "Older full year", "D": "All since 2018", FR: "Frozen, 2015–2018", "pointA": "Point forecast, latest half year"}
def hrow(m, k):
    q, w = ho.loc[(CA, 300, m, k)], ho.loc[(PA, 300, m, "weekly, published" if k == "weekly" and (PA, 300, m, "weekly, published") in ho.index else k)]
    return [NAME[m] + (", own" if k == "own" else ", weekly map"), b4(q.brier), f"{q.ece:.3f}", b4(q.resolution), b4(w.brier), f"{w.ece:.3f}"]
table("Table 0: Independent holdout: AQI above 300 at 24 h, July 2020 to December 2024. The planned comparisons use the first three columns. With the published AQI as outcome, the weekly map is refitted on published values.",
      ["Training data and probability", "Brier", "ECE", "RES", "Brier, published", "ECE, published"], [hrow(m, k) for m, k in (("A", "own"), ("B", "own"), ("C", "own"), ("D", "own"), (FR, "own"), ("A", "weekly"), ("C", "weekly"), ("D", "weekly"), (FR, "weekly"), ("pointA", "weekly"))], [1.75, .6, .5, .6, .7, .7])
qg = hg.loc[(CA, "quarter")]
gain = (qg["C own"] - qg["A own"]) * qg["hours"]
big = gain[["2020Q4", "2021Q4"]].sum() / gain.sum()
rest = gain.drop(["2020Q4", "2021Q4"]).sum() / qg["hours"].drop(["2020Q4", "2021Q4"]).sum()
h4a, h4c = ho.loc[(CA, 400, "A400", "own")], ho.loc[(CA, 400, "C400", "own")]
para(f"Both hypotheses are confirmed (@T<Independent holdout>, @F<holdout.png>). The older full year beats the latest half year ({ivt(hC['diff'], hC.low95, hC.high95)}; Holm p < 0.001), and the frozen classifier beats the recent point forecast with the weekly map ({ivt(hF['diff'], hF.low95, hF.high95)}; Holm p < 0.001). "
     f"At stations whose first data came after 2018, which the frozen model cannot have seen, the differences are {iv3(hC.diff_new, hC.new_low, hC.new_high)} and {iv3(hF.diff_new, hF.new_low, hF.new_high)}.")
figure("holdout.png", "Figure 0: Independent holdout. (a) Weekly mean of the stated risk and observed share of hours above 300. (b, c) Difference in Brier score by quarter for the two planned comparisons; negative values favour the first model.")
hB, hD = ho.loc[(CA, 300, "B", "own")], ho.loc[(CA, 300, "D", "own")]
para(f"Age itself costs little: a full year that ended a year earlier scores {b4(hC.brier)}, the latest full year {b4(hB.brier)}. All data since 2018 is best ({b4(hD.brier)}). The gain comes from the season that the half year lacks. It is largest in October to December, when that model has seen no winter, and autumn 2020 and 2021 alone supply {pc(big)} of it. "
     f"Without these two quarters the mean difference is {neg(format(rest, '+.4f'))}. The sign is the same in all five autumns and close to zero otherwise. The second comparison has the same source: the point forecast lacked a winter too. One trained on all data since 2018, with the weekly map, scores {b4(ho.loc[(CA, 300, 'pointD', 'weekly'), 'brier'])}, level with the frozen classifier. So the frozen model does not beat a well-trained current one; it matches it after up to six years. Above 400 the older full year is again better ({b4(h4c.brier)} against {b4(h4a.brier)}). "
     f"Point forecasts show the same: trained on the latest half year, 24 h MAE after the monsoon is {hg.loc[(CA, 'season', 'Post-monsoon'), 'MAE A']:.1f}, worse than persistence ({hg.loc[(CA, 'season', 'Post-monsoon'), 'MAE persistence']:.1f}); trained on all data it is {hg.loc[(CA, 'season', 'Post-monsoon'), 'MAE D']:.1f}.")
h2("5.G The published AQI as the outcome")
hCp = ho.loc[(PA, 300, "C", "own")]
para(f"A published AQI exists for {pF.hours / 1e6:.2f} million of the holdout forecasts. It exceeds 300 in {pc(pF.event_rate, 1)} of them; the computed AQI does so in {pc(hF.event_rate, 1)} of all. Models trained on the computed AQI therefore state risks that are too high for it. The first hypothesis still holds, narrowly ({ivt(hCp['diff'], hCp.low95, hCp.high95)}). The second reverses: with its own probability the frozen classifier is worse than the point forecast "
     f"({ivt(pF['diff'], pF.low95, pF.high95)}, with the map as planned). Once both are recalibrated weekly on published values, a step we added after seeing this, the frozen classifier is better again ({ivt(pFw['diff'], pFw.low95, pFw.high95)}). Its resolution was never lost.")
PT = lambda per, tr, m, k: pt3.loc[(per, tr, m, k)]
table("Table 0: Brier score at 24 h against the computed and the published AQI, on the same hours, in the two recent tests. Maps are refitted on the outcome in question. Three seeds.",
      ["Model and probability", "Winter, computed", "Winter, published", "2026, computed", "2026, published"],
      [[n, *[b4(PT(a, b, m, k).brier) for a in ("winter", "2026") for b in (CA, PA)]] for n, m, k in (("Hybrid, weekly map", CUR, "weekly"), ("Classifier 2025 + weather, own", GFS, "own"), ("Classifier 2025 + weather, weekly map", GFS, "weekly"), ("Classifier 2015–18, own", OLDC, "own"), ("Classifier 2015–18, weekly map", OLDC, "weekly"))], [1.7, .75, .75, .75, .75])
z1, z2, z3 = PT("winter", PA, OLDC, "weekly"), PT("2026", PA, OLDC, "own"), PT("winter", PA, GFS, "own")
para(f"The recent tests agree (@T<Brier score at 24 h against>). Against the published AQI, the 2015–2018 classifier with its own probability is worse than the hybrid in July to December 2026 ({ivt(z2['diff'], z2.low95, z2.high95)}), so our earlier finding that it needs no recalibration holds only for the outcome it was trained on. With the weekly map it is better in the winter ({ivt(z1['diff'], z1.low95, z1.high95)}) and level in 2026. "
     f"The planned winter comparison, a clear failure against the computed AQI, is undecided against the published one ({ivt(z3['diff'], z3.low95, z3.high95)}), because two errors of opposite sign partly cancel. That is luck, not skill.")
h2("5.H Tail losses and warning thresholds")
TL = (("Median (absolute error)", "Median"), ("Mean (squared error)", "Mean"), ("Absolute error, weight 4 above 300", "Median, weight 4 above 300"), ("Quantile 0.6", "Quantile 0.6"), ("Quantile 0.7", "Quantile 0.7"), ("Quantile 0.8", "Quantile 0.8"), ("Quantile 0.9", "Quantile 0.9"), ("Risk classifier, threshold 0.5", "Risk classifier at 0.5"))
tlb = lambda v, f: "–" if v != v else neg(f.format(v))
table("Table 0: Loss functions for LightGBM at 24 h, July to December 2026 (one seed). Bias is forecast minus observed. The last four columns treat a forecast above 300 as a warning.",
      ["Loss", "MAE", "Bias above 300", "Bias above 400", "Prec.", "Recall", "F1", "PR-AUC"],
      [[n, tlb(q.MAE, "{:.1f}"), tlb(q["bias above 300"], "{:.0f}"), tlb(q["bias above 400"], "{:.0f}"), pc(q.precision), pc(q.recall), f"{q.F1:.2f}", f"{q['PR-AUC']:.2f}"] for k, n in TL for q in [tl[2026].loc[k]]], [1.35, .45, .55, .55, .6, .5, .4, .55])
bz = lambda q: neg(format(q['bias above 300'], '.0f'))
tm, tw, t8, tc, t9 = (tl[2026].loc[k] for k in ("Median (absolute error)", "Absolute error, weight 4 above 300", "Quantile 0.8", "Risk classifier, threshold 0.5", "Risk classifier, threshold 0.14 (best F1 on calibration)"))
para(f"Tail-sensitive losses reduce the low bias above 300 (@T<Loss functions>), from {bz(tm)} to {bz(tw)} points with weights and {bz(t8)} with the 0.8 quantile. They pay for it elsewhere: the 0.8 quantile raises MAE from {tm.MAE:.1f} to {t8.MAE:.1f}. "
     f"None ranks hours clearly better than the plain median (PR-AUC {tm['PR-AUC']:.2f}), so they move along the same trade-off. The classifier ranks slightly better ({tc['PR-AUC']:.2f}) and lets the user choose the threshold. The results for 2019–2020 are similar (PR-AUC {tl[2019].loc['Median (absolute error)', 'PR-AUC']:.2f} and {tl[2019].loc['Risk classifier, threshold 0.5', 'PR-AUC']:.2f}). "
     f"A low bias on hours selected by their outcome is also expected of any honest median forecast[41]. A threshold is not portable either: the value with the best F1 on the spring calibration blocks, 0.14, lowers F1 in autumn to {t9.F1:.2f}, against {tc.F1:.2f} at 0.5.")
h2("5.I Replay as a live system")
RP = (("Complete and on time", "Complete and on time"), ("Readings 1 h late", "Readings 1 h late"), ("Readings 3 h late", "Readings 3 h late"), ("Readings 6 h late", "Readings 6 h late"), ("Readings 12 h late", "Readings 12 h late"), ("10% of station hours lost", "10% of hours lost"), ("30% of station hours lost", "30% of hours lost"), ("PM2.5 sensor down 20% of the time", "PM2.5 sensor down 20%"), ("Whole station down 20% of the time", "Station down 20%"))
table("Table 0: Replay of July to December 2026 at 24 h with the models of 2015–2018. Ref. is the Brier score on the same hours with complete data.",
      ["Data as received", "Forecasts issued", "MAE", "Brier", "Ref.", "Detected", "Prec."],
      [[n, pc(q["forecast issued"], 0), f"{q.MAE:.1f}", b4(q.Brier), b4(q["Brier, same hours, complete data"]), pc(q["detected at 0.5"]), pc(q["precision at 0.5"])] for k, n in RP for q in [rep.loc[k]]], [1.4, .7, .5, .6, .7, .65, .65])
r6, rp_ = rep.loc["Readings 6 h late"], rep.loc["PM2.5 sensor down 20% of the time"]
para(f"Delay matters more than random gaps (@T<Replay>). Readings 6 h late raise the Brier score by {ivt(r6['diff'], r6.low95, r6.high95)}; losing a tenth of all hours changes little. Among sensor faults, a failed PM2.5 sensor is the most harmful, because the AQI is then computed from the other pollutants and looks too low: detection falls from {pc(lk0['detected at 0.5'])} to {pc(rp_['detected at 0.5'])}. A live system should mark such hours as unknown. "
     f"The weekly map tolerates outcomes that arrive a day later than needed, but not a month: in the winter test the hybrid's Brier score rises from {b4(late.loc[0, 'Brier'])} to {b4(late.loc[7, 'Brier'])} with a further week of delay and to {b4(late.loc[28, 'Brier'])} with four.")
para(f"Computing cost is small. On one thread of a shared four-core machine, training on {cost['training rows']:,} rows took {cost['train classifier (s)']:.0f} s for the classifier and {cost['train point model (s)']:.0f} s for the point forecast. For {cost['stations']} stations, the inputs of one issue hour took {cost['features for one issue hour (s)']:.1f} s and both predictions {1000 * cost['both predictions for one issue hour (s)']:.0f} ms. The two models need {cost['model files (MB)']:.0f} MB of storage; the whole replay used {cost['peak memory of this run (GB)']:.1f} GB of memory.")

h1("6. Discussion and limitations")
para("What we would have claimed without the winter test is the most useful lesson. On July to December 2026, a classifier with weather forecasts and no recalibration looked best, with an interval that excluded zero under every resampling scheme. In the winter before, with training data that held only a few winter days, the same procedure was the wrong choice. "
     "A single test period, however long its list of hours, contains few independent seasons, and no bootstrap over its weeks can reveal that.")
para("Three rules follow for practice. Train on at least one full annual cycle, even if the data are old; the holdout confirms this. Recalibrate every week on the values the user acts on, because neither season nor definition can be taken for granted, and never carry over a map from another season. Report reliability and resolution separately, because they call for different repairs. "
     "The combination of the first two was not itself a planned hypothesis, although it scored best against the published AQI.")
para("The difference between the written rule and the published hourly AQI deserves attention beyond this study. A model can be right about concentrations and still state wrong risks for the index that people see. Studies that compute the AQI themselves should say how, and should check it against published values near the category limits.")
para("The audit shows that a small oversight can turn a moderate model into an apparently excellent one, and that a very simple reference, here a lookup table, can expose it. We suggest that AQI studies report "
     "persistence, test on later dates, and check whether any input is computed from the target. We do not compare our error values with those of other papers, because they use different cities, periods and tasks.")
para("Several limits remain. Neither dataset has traffic or emission variables, and Section 5.8 uses observed weather; forecasts enter only in Section 5.9, from one daily run on a coarse grid. The recent data hold two high-pollution seasons. All models were trained on the computed AQI; training on the published one might do better. The holdout has five autumns, and most of the gain in its first comparison comes from two of them. Its number of high hours per year was known before the plan was written, its models use one seed, and it covers only 24 h. We rely on a public copy of CPCB's archive rather than on the agency's own files. The stations also differ between periods, so error values in Sections 5.2 and 5.8 should not be compared directly. In the older file, neighbours are defined by state because it has no coordinates. It also contains AQI values "
     "up to 3,133, well above the usual 500 ceiling; we kept them as recorded. The adaptive method has long-run coverage behaviour but no exact guarantee for each hour, station or category. "
     "Our comparison leaves out the optional score model of conformal PID, so a fuller version might do better. The winter months had been training data in an earlier part of the project, and their monthly counts of high hours were known, so the winter test was unscored but not fully blind. The networks were trained with limited compute, and larger or tuned versions may do better. Finally, the study replays past data and is not a live warning service.")
h1("7. Conclusion")
para("Without target leakage, AQI forecasting for India is harder than an earlier version of this work suggested, but useful skill remains one to three days ahead in most periods. Average skill is not enough for warnings: point forecasts run low above an AQI of 300, and changing the loss function only moves that error. Stated risks can fail when the season or the definition of the index changes. "
     "On an independent holdout of four and a half years, classifiers trained on full years beat one trained on the latest half year, and a model frozen since 2018 still ranked hours well. Its probabilities matched the published AQI only after weekly recalibration. For intervals, a separate online margin per AQI category kept coverage close to its target. The next step is a live trial with one classifier trained on all available years, recalibrated weekly on published values, with its plan fixed in advance.")
h1("Data availability" if APR else "Data and code availability")
para("Data: Kaggle, Air Quality Data in India (2015–2020)[26], the OpenAQ public archive for 2025–2026[39], a public copy of the CPCB archive for the published AQI and the holdout, under the Open Database License[56], and the NOAA GFS archive[46]. Code, the analysis plan, results and an interactive website: https://github.com/yuktamore17/BDA-YUKTA-." + (" Tables S1 to S5 and Fig. S1 are in the supplementary material." if EXTRA else ""), AL.LEFT)
if APR:
    for head, text in (
            ("CRediT authorship contribution statement", "[First author]: [Conceptualization, Methodology, Software, Writing – original draft]. [Second author]: [roles]. [Third author]: [Supervision, Writing – review & editing]. [Authors to complete with the roles that apply.]"),
            ("Declaration of competing interest", "[Authors to confirm or change: The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.]"),
            ("Funding", "[Name the funder and grant number, or state: This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.]"),
            ("Acknowledgements", "[People or institutions to thank, or delete this section.]"),
            ("Declaration of generative AI and AI-assisted technologies in the manuscript preparation process", "During the preparation of this work, the author(s) used Claude (Anthropic) in order to [state every use, for example: write and run analysis code, draft and edit the text, prepare figures, and collect and format references]. [Authors to confirm after checking the work: The author(s) reviewed and edited the content as needed and take full responsibility for the content of the published article.]")):
        h1(head)
        para(text)
else:
    h1("Acknowledgment")
    para("[Authors to complete: funding, and any use of AI tools in the analysis, code and text, naming the tool and the sections, as IEEE requires.]")
h1("References")
REFS = {
    1: "N. Sarkar, R. Gupta, P. K. Keserwani, and M. C. Govil, “Air quality index prediction using an effective hybrid deep learning model,” *Environ. Pollut.*, vol. 315, 2022, Art. no. 120404.",
    2: "G. Chen, S. Chen, D. Li, and C. Chen, “A hybrid deep learning air pollution prediction approach based on neighborhood selection and spatio-temporal attention,” *Sci. Rep.*, vol. 15, 2025, Art. no. 3685.",
    3: "Y. Wang *et al.*, “Enhancing air quality forecasting: A novel spatio-temporal model integrating graph convolution and multi-head attention mechanism,” *Atmosphere*, vol. 15, no. 4, 2024, Art. no. 418.",
    4: "A. T. Nguyen, D. H. Pham, B. L. Oo, Y. Ahn, and B. T. H. Lim, “Predicting air quality index using attention hybrid deep learning and quantum-inspired particle swarm optimization,” *J. Big Data*, vol. 11, 2024, Art. no. 71.",
    6: "A. Ansari and A. R. Quaff, “Data-driven analysis and predictive modelling of hourly Air Quality Index (AQI) using deep learning techniques: A case study of Azamgarh, India,” *Theor. Appl. Climatol.*, vol. 156, 2025, Art. no. 74.",
    7: "I. E. Agbehadji and I. C. Obagbuwa, “Systematic review of machine learning and deep learning techniques for spatiotemporal air quality prediction,” *Atmosphere*, vol. 15, no. 11, 2024, Art. no. 1352.",
    9: "X. Wu, X. Gu, and K. W. See, “ADNNet: Attention-based deep neural network for air quality index prediction,” *Expert Syst. Appl.*, 2024, doi: 10.1016/j.eswa.2024.125128.",
    10: "Z. Zhang, S. Zhang, C. Chen, and J. Yuan, “A systematic survey of air quality prediction based on deep learning,” *Alexandria Eng. J.*, vol. 93, pp. 128–141, 2024.",
    12: "A. A. M. Ahmed *et al.*, “An advanced deep learning predictive model for air quality index forecasting with remote satellite-derived hydro-climatological variables,” *Sci. Total Environ.*, vol. 906, 2024, Art. no. 167234.",
    13: "A. Barthwal and A. K. Goel, “Advancing air quality prediction models in urban India: A deep learning approach integrating DCNN and LSTM architectures for AQI time-series classification,” *Model. Earth Syst. Environ.*, vol. 10, pp. 2935–2955, 2024.",
    14: "A. M. Soe, S. S. M. Than, and A. H. Maw, “Analysis of air quality index using Apache Spark framework,” in *Proc. 5th Int. Conf. Adv. Inf. Technol. (ICAIT)*, 2024, doi: 10.1109/ICAIT65209.2024.10754911.",
    20: "A. Kaginalkar, S. Kumar, P. Gargava, N. Kharkar, and D. Niyogi, “SmartAirQ: A big data governance framework for urban air quality management in smart cities,” *Front. Environ. Sci.*, vol. 10, 2022, Art. no. 785129.",
    22: "E. Hossain, M. A. U. Shariff, M. S. Hossain, and K. Andersson, “A novel deep learning approach to predict air quality index,” in *Proc. Int. Conf. Trends Comput. Cogn. Eng.*, 2021, pp. 367–381.",
    23: "Y. Xu, H. Liu, and Z. Duan, “A novel hybrid model for multi-step daily AQI forecasting driven by air pollution big data,” *Air Qual. Atmos. Health*, vol. 13, pp. 197–207, 2020.",
    26: "“Air quality data in India (2015–2020),” Kaggle. [Online]. Available: https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india",
    27: "Central Pollution Control Board, India. [Online]. Available: https://cpcb.nic.in/",
    29: "S. Kapoor and A. Narayanan, “Leakage and the reproducibility crisis in machine-learning-based science,” *Patterns*, vol. 4, 2023, Art. no. 100804.",
    30: "H.-T. Cheng *et al.*, “Wide & deep learning for recommender systems,” in *Proc. 1st Workshop Deep Learn. Recommender Syst.*, 2016, pp. 7–10.",
    31: "G. Ke *et al.*, “LightGBM: A highly efficient gradient boosting decision tree,” in *Proc. Adv. Neural Inf. Process. Syst.*, vol. 30, 2017.",
    32: "Y. Romano, E. Patterson, and E. Candès, “Conformalized quantile regression,” in *Proc. Adv. Neural Inf. Process. Syst.*, vol. 32, 2019.",
    33: "I. Gibbs and E. Candès, “Adaptive conformal inference under distribution shift,” in *Proc. Adv. Neural Inf. Process. Syst.*, vol. 34, 2021.",
    34: "A. N. Angelopoulos, E. Candès, and R. J. Tibshirani, “Conformal PID control for time series prediction,” in *Proc. Adv. Neural Inf. Process. Syst.*, vol. 36, 2023.",
    35: "X. Wang and R. J. Hyndman, “Online conformal inference for multi-step time series forecasting,” 2024, *arXiv:2410.13115*.",
    36: "A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster, “Conformal risk control,” in *Proc. Int. Conf. Learn. Represent.*, 2024.",
    37: "M. Panja, T. Chakraborty, A. Biswas, and S. Deb, “E-STGCN: Extreme spatiotemporal graph convolutional networks for air quality forecasting,” 2024, *arXiv:2411.12258*.",
    38: "N. Jahan, M. Navas T, T. Chakraborty, and M. Panja, “GraphSVR: A graph convolutional support vector regression framework for robust spatiotemporal air pollution forecasting,” 2026, *arXiv:2605.03795*.",
    39: "OpenAQ, “OpenAQ data archive.” [Online]. Available: https://registry.opendata.aws/openaq/. Accessed: Dec. 28, 2026.",
    40: "Central Pollution Control Board, “National air quality index,” New Delhi, India, Control Urban Pollut. Ser. CUPS/82/2014-15, 2014.",
    41: "S. Lerch, T. L. Thorarinsdottir, F. Ravazzolo, and T. Gneiting, “Forecaster's dilemma: Extreme events and forecast evaluation,” *Statist. Sci.*, vol. 32, no. 1, pp. 106–127, 2017, doi: 10.1214/16-STS588.",
    42: "G. W. Brier, “Verification of forecasts expressed in terms of probability,” *Mon. Weather Rev.*, vol. 78, no. 1, pp. 1–3, 1950.",
    43: "A. Niculescu-Mizil and R. Caruana, “Predicting good probabilities with supervised learning,” in *Proc. 22nd Int. Conf. Mach. Learn.*, 2005, pp. 625–632, doi: 10.1145/1102351.1102430.",
    44: "A. Vaswani *et al.*, “Attention is all you need,” in *Proc. Adv. Neural Inf. Process. Syst.*, vol. 30, 2017.",
    45: "Y. Nie, N. H. Nguyen, P. Sinthong, and J. Kalagnanam, “A time series is worth 64 words: Long-term forecasting with transformers,” in *Proc. Int. Conf. Learn. Represent.*, 2023.",
    47: "A. Zeng, M. Chen, L. Zhang, and Q. Xu, “Are transformers effective for time series forecasting?” in *Proc. AAAI Conf. Artif. Intell.*, vol. 37, no. 9, 2023, pp. 11121–11128, doi: 10.1609/aaai.v37i9.26317.",
    48: "S. Bai, J. Z. Kolter, and V. Koltun, “An empirical evaluation of generic convolutional and recurrent networks for sequence modeling,” 2018, *arXiv:1803.01271*.",
    49: "M. Saerens, P. Latinne, and C. Decaestecker, “Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure,” *Neural Comput.*, vol. 14, no. 1, pp. 21–41, 2002, doi: 10.1162/089976602753284446.",
    50: "A. H. Murphy, “A new vector partition of the probability score,” *J. Appl. Meteorol.*, vol. 12, no. 4, pp. 595–600, 1973.",
    51: "H. R. Künsch, “The jackknife and the bootstrap for general stationary observations,” *Ann. Statist.*, vol. 17, no. 3, pp. 1217–1241, 1989.",
    52: "S. Holm, “A simple sequentially rejective multiple test procedure,” *Scand. J. Statist.*, vol. 6, no. 2, pp. 65–70, 1979.",
    53: "D. S. Richardson, “Skill and relative economic value of the ECMWF ensemble prediction system,” *Q. J. R. Meteorol. Soc.*, vol. 126, no. 563, pp. 649–667, 2000.",
    54: "T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining*, 2016, pp. 785–794.",
    55: "L. Prokhorenkova *et al.*, “CatBoost: Unbiased boosting with categorical features,” in *Proc. Adv. Neural Inf. Process. Syst.*, vol. 31, 2018.",
    56: "Vonter, “india-cpcb-aqi: Hourly air quality data of the Central Pollution Control Board, India,” GitHub, Open Database License. [Online]. Available: https://github.com/Vonter/india-cpcb-aqi. Accessed: Dec. 28, 2026.",
    46: "National Oceanic and Atmospheric Administration, “NOAA Global Forecast System (GFS).” [Online]. Available: https://registry.opendata.aws/noaa-gfs-bdp-pds/. Accessed: Dec. 28, 2026.",
}
if APR and not SIMPLE:
    order = sorted({int(k) for c in cites for k in c.text.strip("[]").split(",")}, key=lambda k: unicodedata.normalize("NFKD", HARVARD[k][1]).encode("ascii", "ignore").lower())
    for c in cites:
        c.text = "(" + "; ".join(sorted(HARVARD[int(k)][0] for k in c.text.strip("[]").split(","))) + ")"
    for k in order:
        p = para(HARVARD[k][1], AL.LEFT, 8.5, after=4, indent=False)
        p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(.3), Inches(-.3)
else:
    order = []
    for c in cites:
        keys = [int(k) for k in c.text.strip("[]").split(",")]
        order += [k for k in keys if k not in order]
        c.text = ", ".join(f"[{n}]" for n in sorted(order.index(k) + 1 for k in keys))
    for i, k in enumerate(order, 1):
        p = d.add_paragraph()
        if TEMPLATE:
            p.style = d.styles["References"]
            unnumbered(p)
        p.alignment, f = AL.LEFT if "http" in REFS[k] else AL.JUSTIFY, p.paragraph_format
        f.left_indent, f.first_line_indent, f.space_after = Inches(.25), Inches(-.25), Pt(2)
        f.tab_stops.add_tab_stop(Inches(.25))
        for n, part in enumerate(re.split(r"\*", f"[{i}]\t{REFS[k]}")):
            t = p.add_run(part)
            t.italic, t.font.size = n % 2 == 1, Pt(8)
    for who in () if SIMPLE else ("FIRST", "SECOND", "THIRD"):
        p = para(f"[{who} AUTHOR] [Short biography: degrees with institutions and years, current position, research interests, and a photograph, as the journal requires.]", AL.JUSTIFY, 8, after=6, indent=False)
        if TEMPLATE:
            p.style = d.styles["AU_Bios"]
        else:
            p.paragraph_format.space_before = Pt(8 if who == "FIRST" else 0)
d.core_properties.author = d.core_properties.last_modified_by = ""
d.core_properties.title = "Leakage-Aware Probabilistic Air Quality Forecasting under Temporal Distribution Shift"
for z in d.settings.element.findall(qn("w:zoom")):
    z.set(qn("w:percent"), "100")
d.save(sys.argv[1])
if APR and not SIMPLE:
    lines = ("Hybrid forecasts cut 24 h error by 11% but run 32 points low above an AQI of 300",
             "One leaked input had raised R² to 0.95; on later dates the honest value is 0.56",
             "Risk models trained on full years beat one trained on the latest half year",
             "The published hourly AQI exceeds 300 less often than the written rule implies",
             "Weekly recalibration on published values restored reliable warning probabilities")
    assert all(len(x) <= 85 for x in lines), [len(x) for x in lines]
    assert "11%" in abst.text and "32 points" in abst.text and "0.95" in abst.text and "0.56" in abst.text
    hl = docx.Document()
    hl.styles["Normal"].font.name, hl.styles["Normal"].font.size = "Times New Roman", Pt(12)
    hl.add_paragraph().add_run("Highlights").bold = True
    for x in lines:
        hl.add_paragraph(x, style="List Bullet")
    hl.core_properties.author, hl.core_properties.title = "", "Highlights"
    for z in hl.settings.element.findall(qn("w:zoom")):
        z.set(qn("w:percent"), "100")
    hl.save(Path(sys.argv[1]).with_name(Path(sys.argv[1]).stem + "_highlights.docx"))
if EXTRA:
    extra.core_properties.author, extra.core_properties.title = "", "Supplementary Material"
    for z in extra.settings.element.findall(qn("w:zoom")):
        z.set(qn("w:percent"), "100")
    extra.save(Path(sys.argv[1]).with_name(Path(sys.argv[1]).stem + "_supplement.docx"))
print(len(order), "references")

"""Word helpers for build_article.py: one column, numbered citations, tables and figures numbered in order of appearance."""
import re
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL, WD_TAB_ALIGNMENT as TAB
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from references import REFS

WIDTH = 6.5


def el(tag, **k):
    x = OxmlElement(f"w:{tag}")
    for a, v in k.items():
        x.set(qn(f"w:{a}"), str(v))
    return x


class Article:
    def __init__(self, source):
        self.d, self.cites, self.n, self.eqs = docx.Document(), [], {"T": 0, "F": 0}, 0
        text = Path(source).read_text(encoding="utf-8")
        self.keys = {k: re.findall(rf'^ *a\.{f}\("(\w+)"', text, re.M) for k, f in (("T", "table"), ("F", "figure"))}
        self.used, self.h = set(), [0, 0]
        st = self.d.styles["Normal"]
        st.font.name, st.font.size = "Times New Roman", Pt(11)
        st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Times New Roman")
        st.paragraph_format.space_after, st.paragraph_format.line_spacing = Pt(0), 1.0
        for lvl in (1, 2):
            h = self.d.styles[f"Heading {lvl}"]
            h.font.name, h.font.size, h.font.bold, h.font.italic = "Times New Roman", Pt(12 if lvl == 1 else 11), lvl == 1, lvl == 2
            h.font.color.rgb = RGBColor(0, 0, 0)
            rf = h.element.get_or_add_rPr().get_or_add_rFonts()
            for k in [k for k in rf.attrib if "Theme" in k]:
                del rf.attrib[k]
            rf.set(qn("w:hAnsi"), "Times New Roman")
            rf.set(qn("w:ascii"), "Times New Roman")
            h.paragraph_format.space_before, h.paragraph_format.space_after, h.paragraph_format.keep_with_next = Pt(12 if lvl == 1 else 8), Pt(4), True
        s = self.d.sections[0]
        s.page_width, s.page_height = Inches(8.5), Inches(11)
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)
        foot = s.footer.paragraphs[0]
        foot.alignment = AL.CENTER
        foot._p.append(el("fldSimple", instr=" PAGE "))

    def ref(self, m):
        kind, key = m[1], m[2]
        self.used.add((kind, key))
        return f"{'Table' if kind == 'T' else 'Fig.'} {self.keys[kind].index(key) + 1}"

    def runs(self, p, text, size, bold=False):
        """@T<key>, @F<key>: table and figure numbers. [12,13]: citations by source key. *text*: italic. **text**: bold."""
        text = re.sub(r"@([TF])<(\w+)>", self.ref, text)
        for part in re.split(r"(\[\d[\d,]*\]|\*\*[^*]+\*\*|\*[^*]+\*)", text):
            if not part:
                continue
            strong, slanted = part.startswith("**"), part.startswith("*") and not part.startswith("**")
            r = p.add_run(part.strip("*") if strong or slanted else part)
            r.font.size, r.bold, r.italic = Pt(size), bold or strong, slanted
            if re.fullmatch(r"\[\d[\d,]*\]", part):
                self.cites.append(r)
                if len(p.runs) > 1 and not p.runs[-2].text.endswith(" "):
                    p.runs[-2].text += " "

    def para(self, text, align=AL.JUSTIFY, size=11, bold=False, after=5, keep=False, indent=True):
        p = self.d.add_paragraph()
        p.alignment, f = align, p.paragraph_format
        f.space_after, f.keep_with_next = Pt(after), keep
        if indent and align == AL.JUSTIFY:
            f.first_line_indent = Inches(.2)
        self.runs(p, text, size, bold)
        return p

    def items(self, rows):
        for i, t in enumerate(rows):
            p = self.para("•\t" + t, after=6 if i == len(rows) - 1 else 2, indent=False)
            f = p.paragraph_format
            f.left_indent, f.first_line_indent = Inches(.3), Inches(-.18)
            f.tab_stops.add_tab_stop(Inches(.3))

    def eq(self, text):
        self.eqs += 1
        p = self.d.add_paragraph()
        f = p.paragraph_format
        f.space_before, f.space_after = Pt(4), Pt(6)
        f.tab_stops.add_tab_stop(Inches(WIDTH / 2), TAB.CENTER)
        f.tab_stops.add_tab_stop(Inches(WIDTH), TAB.RIGHT)
        for t, it in (("\t" + text, True), (f"\t({self.eqs})", False)):
            r = p.add_run(t)
            r.italic, r.font.size = it, Pt(11)

    def h1(self, text, numbered=True):
        if numbered:
            self.h = [self.h[0] + 1, 0]
        self.d.add_heading(f"{self.h[0]}. {text}" if numbered else text, 1)

    def h2(self, text):
        self.h[1] += 1
        self.d.add_heading(f"{self.h[0]}.{self.h[1]}. {text}", 2)

    def table(self, key, title, head, rows, widths, note=""):
        self.n["T"] += 1
        assert self.keys["T"][self.n["T"] - 1] == key
        self.para(f"Table {self.n['T']}: {title}", AL.CENTER, 10, after=4, keep=True).paragraph_format.space_before = Pt(10)
        t = self.d.add_table(rows=1 + len(rows), cols=len(head))
        t.alignment, t.autofit = 1, False
        m = el("tblCellMar")
        for side in ("left", "right"):
            m.append(el(side, w=40, type="dxa"))
        t._tbl.tblPr.find(qn("w:tblLook")).addprevious(m)
        widths = [w * WIDTH / sum(widths) for w in widths]
        for j, w in enumerate(widths):
            t.columns[j].width = Inches(w)
        for i, row in enumerate([head, *rows]):
            assert len(row) == len(head), row
            tr = t.rows[i]._tr.get_or_add_trPr()
            tr.append(el("cantSplit"))
            if i == 0:
                tr.append(el("tblHeader"))
            for j, v in enumerate(row):
                c = t.cell(i, j)
                c.width, q = Inches(widths[j]), c.paragraphs[0]
                q.alignment = AL.LEFT if j == 0 else AL.CENTER
                q.paragraph_format.space_after, q.paragraph_format.keep_with_next = Pt(1), i < len(rows) or bool(note)
                self.runs(q, str(v), 9, i == 0)
                b = el("tcBorders")
                for side in ["top", "bottom"] if i == 0 else ["bottom"] if i == len(rows) else []:
                    b.append(el(side, val="single", sz=6, color="000000"))
                c._tc.get_or_add_tcPr().append(b)
        self.para(note, AL.LEFT, 9 if note else 4, after=8 if note else 2).paragraph_format.space_before = Pt(2)

    def figure(self, key, file, title, width=6.3):
        self.n["F"] += 1
        assert self.keys["F"][self.n["F"] - 1] == key
        p = self.d.add_paragraph()
        p.alignment, p.paragraph_format.keep_with_next, p.paragraph_format.space_before = AL.CENTER, True, Pt(8)
        p.add_run().add_picture(str(Path("results/figures") / file), width=Inches(width))
        p._p.xpath(".//wp:docPr")[0].set("descr", title.replace("*", ""))
        self.para(f"Figure {self.n['F']}: {title}", AL.CENTER if len(title) < 110 else AL.JUSTIFY, 10, after=9, indent=False)

    def references(self):
        self.h1("References", False)
        order = []
        for c in self.cites:
            keys = [int(k) for k in c.text.strip("[]").split(",")]
            order += [k for k in keys if k not in order]
            c.text = ", ".join(f"[{n}]" for n in sorted(order.index(k) + 1 for k in keys))
        for i, k in enumerate(order, 1):
            p = self.d.add_paragraph()
            p.alignment, f = AL.LEFT if "http" in REFS[k] else AL.JUSTIFY, p.paragraph_format
            f.left_indent, f.first_line_indent, f.space_after = Inches(.3), Inches(-.3), Pt(2)
            f.tab_stops.add_tab_stop(Inches(.3))
            self.runs(p, f"{i}.\t{REFS[k]}", 9.5)
            p.runs[0].text = p.runs[0].text.replace(f"{i}.\t", f"[{i}]\t", 1)
        return order

    def save(self, path, title):
        missing = {(k, x) for k in "TF" for x in self.keys[k]} - self.used
        assert not missing, f"never mentioned: {missing}"
        c = self.d.core_properties
        c.author, c.last_modified_by, c.title = "", "", title
        for z in self.d.settings.element.findall(qn("w:zoom")):
            z.set(qn("w:percent"), "100")
        self.d.save(path)

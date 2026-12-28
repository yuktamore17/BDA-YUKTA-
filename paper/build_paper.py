"""Build the manuscript in IEEE journal format. Every result is read from results/, never typed in.

    python paper/build_paper.py paper/Leakage_Free_AQI_Forecasting.docx
"""
import json
import re
import sys
from pathlib import Path

import docx
import pandas as pd
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL, WD_TAB_ALIGNMENT as TAB
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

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

ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII"]
COL = 3.5                                         # IEEE column width in inches
d = docx.Document()
st = d.styles["Normal"]
st.font.name, st.font.size = "Times New Roman", Pt(10)
st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after, st.paragraph_format.line_spacing = Pt(0), 1.0
for lvl in (1, 2):
    h = d.styles[f"Heading {lvl}"]
    h.font.name, h.font.size, h.font.bold, h.font.italic = "Times New Roman", Pt(10), False, lvl == 2
    h.font.small_caps, h.font.color.rgb = lvl == 1, RGBColor(0, 0, 0)
    rf = h.element.get_or_add_rPr().get_or_add_rFonts()
    for k in [k for k in rf.attrib if "Theme" in k]:
        del rf.attrib[k]
    rf.set(qn("w:hAnsi"), "Times New Roman"); rf.set(qn("w:ascii"), "Times New Roman")
    h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(9 if lvl == 1 else 6), Pt(4 if lvl == 1 else 3)
    h.paragraph_format.alignment, h.paragraph_format.keep_with_next = AL.CENTER if lvl == 1 else AL.LEFT, True


def page(section, columns):
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin, section.bottom_margin = Inches(.75), Inches(1)
    section.left_margin = section.right_margin = Inches(.625)
    c = section._sectPr.find(qn("w:cols"))
    if c is None:
        c = OxmlElement("w:cols")
        section._sectPr.append(c)
    c.set(qn("w:num"), str(columns)); c.set(qn("w:space"), "360")


def ieee(text):
    """Section 4.4 -> Section IV-D. Only numbers right after the word Section(s) are touched."""
    roman = lambda m: f"{ROMAN[int(m[1])]}-{chr(64 + int(m[2]))}"
    return re.sub(r"Sections? \d\.\d( and \d\.\d)?", lambda m: re.sub(r"(\d)\.(\d)", roman, m[0]), text)


def para(text, align=AL.JUSTIFY, size=10, bold=False, after=4, keep=False, indent=True):
    """[n] marks a citation; numbers are assigned at the end, in order of first use."""
    p = d.add_paragraph()
    p.alignment = align
    f = p.paragraph_format
    f.space_after, f.keep_with_next = Pt(after), keep
    if indent and align == AL.JUSTIFY:
        f.first_line_indent = Inches(.17)
    for part in re.split(r"(\[[\d,]+\])", ieee(text)):
        if part:
            t = p.add_run(part)
            t.font.size, t.bold = Pt(size), bold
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
    p.add_run("\t" + text).italic = True
    p.add_run(f"\t({next(_eq)})")


_tables, _figures = iter(range(1, 99)), iter(range(1, 99))


def table(caption, head, rows, widths):
    """Caption above in small capitals; anything after its first sentence becomes a note below."""
    title, _, note = re.sub(r"^Table \d+: ", "", caption).partition(". ")
    p = para(f"TABLE {ROMAN[next(_tables)]}", AL.CENTER, 8, after=0, keep=True)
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
            u = q.add_run(str(v))
            u.font.size, u.bold = Pt(7.5), i == 0
            b = OxmlElement("w:tcBorders")
            for side in (["top", "bottom"] if i == 0 else ["bottom"] if i == len(rows) else []):
                x = OxmlElement(f"w:{side}")
                for k, z in (("val", "single"), ("sz", "6"), ("color", "000000")):
                    x.set(qn(f"w:{k}"), z)
                b.append(x)
            c._tc.get_or_add_tcPr().append(b)
    para(note, AL.LEFT, 7.5 if note else 4, after=8 if note else 2).paragraph_format.space_before = Pt(2)
    if not note:
        d.paragraphs[-1].paragraph_format.line_spacing = Pt(6)


def figure(name, caption, width=COL):
    p = d.add_paragraph()
    p.alignment, p.paragraph_format.keep_with_next, p.paragraph_format.space_before = AL.CENTER, True, Pt(6)
    p.add_run().add_picture(str(R / "figures" / name), width=Inches(COL - .03))
    text = re.sub(r"^Figure \d+: ", "", caption)
    p._p.xpath(".//wp:docPr")[0].set("descr", text)
    para(f"Fig. {next(_figures)}.  {text}", AL.JUSTIFY, 8, after=8, indent=False)


_sub = {"n": 0}


def h1(t):
    m = re.match(r"(\d)\. (.*)", t)
    _sub["n"] = 0
    d.add_heading(f"{ROMAN[int(m[1])]}. {m[2]}" if m else t, 1)


def h2(t):
    _sub["n"] += 1
    words = re.sub(r"^\d\.\w ", "", t).split()
    small = {"a", "and", "for", "in", "of", "the", "to", "was", "with", "not", "by"}
    d.add_heading(f"{chr(64 + _sub['n'])}. " + " ".join(w if w in small and i else w[0].upper() + w[1:] for i, w in enumerate(words)), 2)

# ------------------------------------------------------------------ front matter
para("Can Air Quality Forecasts Be Trusted When It Matters Most? Severe-Pollution Risk for India under Changing Conditions", AL.CENTER, 24, after=10)
page(d.sections[0], 1)
para("[FIRST AUTHOR]¹, [SECOND AUTHOR]¹, and [THIRD AUTHOR]²", AL.CENTER, 11, after=4)
para("¹[Department, institution, city, country]", AL.CENTER, 8, after=0)
para("²[Department, institution, city, country]", AL.CENTER, 8, after=0)
para("Corresponding author: [name and e-mail address]", AL.CENTER, 8, after=12)
page(d.add_section(WD_SECTION.CONTINUOUS), 2)
worst_a, worst_s = gap.loc[(24, "category", "Adaptive, regime"), "max"], gap.loc[(24, "category", "Static, pooled"), "max"]
e24 = ec.loc[(24, "2019-20", "Hybrid", "Above 300")]
own, best = fu[2026, 24].loc[(GFS, OWN)], fu[2026, 24].loc[(CUR, ROL)]
abst = para(f"Air quality warnings matter most when pollution is severe, yet most studies report average accuracy, often inflated by the evaluation design. We re-examine a hybrid neural and boosting model for India whose "
          f"category input leaks the target: without it, R² falls from {leak(True, 'random'):.2f} to {leak(False, 'random'):.2f}, and to {leak(False, 'chronological'):.2f} on later dates. We then test leakage-free forecasts of the Air Quality "
          f"Index (AQI) up to 72 h ahead on two held-out periods, July 2019 to June 2020 and July to December 2026. At 24 h the hybrid lowers mean absolute error against persistence by {pc(pt.loc[(24, A), 'skill_vs_persistence'])}, "
          f"but its forecasts are {-e24.bias:.0f} points too low when the AQI exceeds 300. A classifier for the risk of exceeding 300 lowers the 24 h Brier score by {pc(-fu[2019, 24].loc[(REG, FIX), 'diff'] / fu[2019, 24].loc[(CUR, FIX), 'brier'])} in "
          f"2019–2020. In 2026 the gain missed the criterion we had fixed in advance. Exploratory analysis points to the reason: probabilities were recalibrated on months with fewer severe hours. Used directly, the classifier's own "
          f"probabilities with archived weather forecasts lower the Brier score by {pc(-own['diff'] / best.brier)} against the best version of the hybrid. Two transformers matched the classifier at best in 2019–2020 and were overconfident in 2026. "
          f"For 90% intervals, one online margin per AQI category cuts the worst category coverage error from {100 * worst_s:.1f} to {100 * worst_a:.1f} points. How probabilities are produced and maintained mattered as much as the choice of model.", size=9, bold=True, after=4)
lead = abst.runs[0]._r
x = abst.add_run("Abstract—")
x.bold, x.italic, x.font.size = True, True, Pt(9)
lead.addprevious(x._r)
kw = para("Air quality index, calibration, conformal prediction, data leakage, distribution shift, early warning, probabilistic forecasting", size=9, bold=True, after=6)
lead = kw.runs[0]._r
x = kw.add_run("Index Terms—")
x.bold, x.italic, x.font.size = True, True, Pt(9)
lead.addprevious(x._r)

h1("1. Introduction")
para("Air pollution is one of the most serious risks to urban health in India, driven by industry, traffic, biomass burning and winter weather "
     "that traps pollutants near the ground. Reliable AQI forecasts let authorities and residents act before exposure happens. Deep recurrent models[1], "
     "spatio-temporal attention[2], graph convolution[3] and optimised hybrids[4] have all been proposed for this purpose, and reported accuracy is often very high.")
para("High accuracy is only useful if it survives deployment. Two common design choices can break that link. The first is target leakage, where an input "
     "contains information that would not exist at prediction time; it has been documented across many fields that use machine learning[29]. The second is random "
     "splitting of time series, which places almost identical neighbouring hours in both training and test sets. An earlier version of this work had both problems: "
     "it used the AQI category as a model input and split rows at random. It also estimated the AQI from pollutants measured in the same hour, which is not a forecast.")
para("A third problem is less often discussed. Average accuracy says little about the hours that harm people. A model can lower its mean error while missing severe episodes, and a warning is only useful if its stated probability can be believed "
     "in a new season or a new year. This paper therefore asks: can air quality forecasts be trusted when it matters most? It corrects the earlier design and makes these contributions:")
for t in ("A leakage audit that rebuilds the original experiment and measures how much of its score came from each shortcut.",
          "A leakage-free benchmark for forecasts 1 to 72 h ahead, tested on a full year with a major distribution shift and unseen stations, and on July to December 2026, seven and a half years after the training data of the oldest model.",
          "A study of the risk of AQI above 300, with the plan and success criterion written down before the models were trained. It compares point forecasts, classifiers, archived weather forecasts and two transformers.",
          "Evidence that recalibration can do harm: refitting probabilities on an unrepresentative season cancelled the gain from weather forecasts, while weekly refitting or no refitting kept it.",
          "A test of online conformal intervals under a realistic feedback delay, showing that a separate margin per AQI category matters more than the update rule."):
    p = para(t, after=3)
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(.25), Inches(-.15)
    p.runs[0].text = "• " + p.runs[0].text

h1("2. Related work")
para("Deep learning for AQI. Hybrid recurrent networks such as LSTM-GRU have been applied to Delhi[1] and to cities in Bangladesh[22]. Convolutional and recurrent "
     "hybrids have been used for Indian cities[13] and with satellite-derived variables[12]. ADNNet adds attention to a feed-forward network[9], and other work combines attention, "
     "ARIMA, quantum-inspired optimisation and XGBoost[4]. For hourly data in Azamgarh, a feed-forward network was the most accurate of six deep models[6]. Surveys note inconsistent "
     "datasets and limited explainability as open problems[7,10].")
para("Big data systems. Spark has been used for AQI classification[14], and learning frameworks have been proposed for prediction across cities[16]. SmartAirQ describes governance and "
     "infrastructure for urban air quality data[20]. Multi-step forecasts have been built from decomposition and deep echo state networks on hourly pollution data[23].")
para("Tabular and hybrid models. Wide & Deep networks combine memorisation through a linear part with generalisation through a deep part[30]. LightGBM is an efficient gradient boosting "
     "method for tabular data[31]. We keep both as base models.")
para("Uncertainty. Conformalised quantile regression turns quantile forecasts into intervals with finite-sample coverage when data are exchangeable[32]. Adaptive conformal inference drops "
     "that assumption by updating the error level online[33], and conformal PID control tracks the score quantile directly[34]. Online conformal methods have also been studied for multi-step "
     "forecasts, where outcomes arrive late[35]. Conformal intervals have already been added to spatio-temporal models of pollutants at Delhi stations[37] and to graph-based support vector regression[38], so conformal prediction for Indian air quality is not new in itself. Our interval method builds on this work. Its specific addition is to combine quantile tracking, a separate margin per AQI category and a strict "
     "feedback delay, evaluated on pollution data under real distribution shift. Related risk-control methods motivate the alert rule[36].")

para("Severe events. Comparing models only on hours that turned out extreme rewards those that always forecast high, a trap known as the forecaster's dilemma[41]. Probability forecasts for a threshold, scored on all hours with a proper score such as "
     "the Brier score[42], avoid it. Classifier outputs are often recalibrated on held-out data, for example with isotonic regression[43], which assumes that those data resemble the period of use. Transformers[44] applied to patches of a time series are a strong recent "
     "approach to forecasting[45]; we use them as baselines.")

h1("3. Data")
para("We use hourly station data from the Central Pollution Control Board, published on Kaggle[26,27]. The file has 2,589,083 rows from 110 stations between 1 January 2015 and "
     "1 July 2020, with 12 pollutants, the AQI and its category. AQI is present in 2,018,893 rows from 109 stations. Xylene is missing in 80% of rows, NH₃ in 48% and PM10 in 43%.")
para("The original study removed every row with a missing value. This keeps 203,693 rows (8%) from only 20 stations, so its results did not describe the national network. We keep every row "
     "with an AQI value. LightGBM handles missing inputs directly, and the neural network receives a missingness flag for each incomplete feature.")
table("Table 1: Chronological split. Counts are for the 24 h horizon.", ["Part", "Period", "Rows", "Use"],
      [["Training", "Jan 2015 – Dec 2018", f"{info[24]['train']:,}", "Fit base models"],
       ["Gate blocks", "Jan – Jun 2019, alternate 14-day blocks", f"{info[24]['gate']:,}", "Early stopping, combination"],
       ["Calibration blocks", "Jan – Jun 2019, the other blocks", f"{info[24]['calib']:,}", "Interval margins, tuning"],
       ["Test", "Jul 2019 – Jun 2020", f"{info[24]['test']:,}", "Final evaluation"]], [1.3, 2.5, .9, 1.6])
para("A row belongs to a part only if both its origin and its target time fall inside it, so no outcome crosses a boundary. The test year covers all seasons and includes the national lockdown "
     "that began on 25 March 2020. Thirty-two test stations have no training data.")

para("For 2025–2026 we also use archived weather forecasts from the Global Forecast System (GFS) of the US National Oceanic and Atmospheric Administration[46]: the 00 UTC run of each of 678 days, leads 6 to 102 h, on a grid of 1°. We extract "
     "temperature, relative humidity, wind and mixing height at each station. A run counts as available six hours after it starts.")

h1("4. Method")
h2("4.1 Leakage audit")
para("We rebuild the original model: pollutants of the current hour as input, the published 16–12 unit Wide & Deep network, the published LightGBM settings and a blending weight chosen on validation data. "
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
para("We also compare with two published online rules. Adaptive conformal inference[33] moves the error level and reads the margin from the calibration scores. Conformal PID control[34] tracks the margin and adds an integral of past errors; "
     "we leave out its optional model of the scores. Both are run with one margin and with one margin per category. All methods share the same quantile models, calibration blocks and feedback delay, and each tunes its settings by replaying the calibration blocks. "
     "The category is always that of the AQI when the forecast is issued, because the later category is unknown at that time.")
h2("4.5 Alerts with a set detection rate")
para("Among hours when the AQI is at most 300, an event is an AQI above 300 at t + h. An alert fires when the hybrid forecast exceeds a threshold. The threshold is the largest value that would have missed "
     "at most 20% of calibration events, with a finite-sample correction. This target was fixed before the test data were examined for this task. We also test an adaptive version that uses the tracking rule of Section 4.4.")
para("Hours within one pollution episode are not separate warnings, so we also count episodes: runs of hours above 300 at a station, joined when gaps are 6 h or less. An episode is caught if an alert issued before it began pointed to an hour inside it.")
h2("4.6 Evaluation")
para("We report MAE, RMSE and R², averaged over three random seeds for trained models (one for the GRU). Differences in MAE carry 95% confidence intervals from a bootstrap that resamples whole weeks, since hours and stations within "
     "a week are dependent. Intervals are judged by coverage, width and the Winkler score, where lower is better; differences between interval methods use the same weekly bootstrap.")
h2("4.7 Implementation")
ds = json.loads((R / "dask_scaling.json").read_text())
para(f"Feature construction runs in parallel by station with Dask and processes all 2.59 million rows in {ds['4']:.1f} s with four workers, against {ds['1']:.1f} s with one, a speed-up of "
     f"{ds['1'] / ds['4']:.1f}. At this data size, the transfer of data between processes limits the gain. All experiments ran on a four-core CPU. The original paper also described Spark and multi-GPU training; "
     "the Spark session in that code never processed data, so we make no claims about either.")

h2("4.8 Risk of severe pollution")
para("The severe-risk model is a LightGBM classifier for the event y(t+h) > 300, with the same inputs as the point forecast. Two versions add inputs in turn: regional inputs (the share of other stations in the region above 200 and 300, their 90th percentile, and the national share), "
     "and GFS forecasts averaged over the 24 h that end at t + h (wind, temperature, humidity, mean and lowest mixing height, and wind speed times mixing height). A region is the state in the older file and a radius of 300 km in the recent one. As a simpler alternative, "
     "a point forecast is trained with a larger weight on outcomes above 300, chosen among 2, 4 and 8 on calibration data.")
para("Two deep baselines read 168 h of history for all stations at once, cut into daily patches. The patch transformer treats each station separately with two attention layers. The graph transformer adds two layers of attention between stations of the same region. Both "
     "predict the change in AQI and the severe-risk probability at 24 and 72 h, on the same splits. They were trained on a CPU for at most 20 epochs with early stopping and one configuration, so they are fair but not exhaustively tuned.")
para("Scores become probabilities in three ways. The fixed map is an isotonic regression fitted on the calibration blocks. The rolling map is refitted every week on the outcomes of the last eight weeks that have already arrived. Finally, a classifier can use its own probability with no map. "
     "The hybrid's AQI forecast always needs a map.")
para("The models, the fixed map, the Brier score at 24 h and the criterion for success, an improvement whose 95% interval excludes zero in both test periods, were written down before training. The rolling map and the own probabilities were added after the first results and are "
     "exploratory. The test periods had been used earlier in this project for other models, so this was not a blind test.")

h1("5. Results")
h2("5.1 How much of the original score was leakage")
sp = {"random": "Random rows", "chronological": "Later dates", "station": "New stations"}
table("Table 2: Original experiment with and without the AQI category as input.",
      ["Test design", "Category input", "Wide & Deep R²", "LightGBM R²", "Hybrid R²", "Hybrid MAE"],
      [[sp[s], "Yes" if b else "No", *[f"{leak(b, s, m):.3f}" for m in (W, L, "Hybrid")], f"{leak(b, s, 'Hybrid', 'MAE'):.1f}"]
       for s in sp for b in (True, False)]
      + [["Random rows", "Category only", "–", "–", f"{look.R2:.3f} (lookup)", f"{look.MAE:.1f}"]], [1.2, 1.1, 1.1, 1.0, 1.2, .9])
para(f"The rebuilt hybrid reaches R² = {leak(True, 'random'):.3f}, close to the 0.941 reported originally. The lookup table alone reaches {look.R2:.3f}, higher than the Wide & Deep network at "
     f"{leak(True, 'random', W):.3f}. Removing the category input lowers the hybrid to {leak(False, 'random'):.3f} and raises its MAE from {leak(True, 'random', 'Hybrid', 'MAE'):.1f} to "
     f"{leak(False, 'random', 'Hybrid', 'MAE'):.1f}. On later dates R² is {leak(False, 'chronological'):.3f}, although MAE is lower at {leak(False, 'chronological', 'Hybrid', 'MAE'):.1f} "
     "because the final period was cleaner and less variable. The same leak explains the near-perfect ROC curve reported before: for AQI above 200, the category input alone separates the classes exactly.")
figure("leakage_audit.png", "Figure 1: R² of the original hybrid as each shortcut is removed.", 5.6)
h2("5.2 Forecast accuracy")
order = [P_, "Climatology", "GRU (24 h window)", L, W, "Global weight", G, A]
nm = {A: "Hybrid (equal average)", "Global weight": "Hybrid (global weight)", G: "Hybrid (regime gate)"}
table("Table 3: Test MAE (R²) by horizon, July 2019 to June 2020.", ["Model", *[f"{h} h" for h in H]],
      [[nm.get(m, m), *[f"{pt.loc[(h, m), 'MAE']:.2f} ({pt.loc[(h, m), 'R2']:.3f})" for h in H]] for m in order], [2.0, 1.1, 1.1, 1.1, 1.1])
c = lambda h, a, b: sg.loc[(h, a, b)]
s24 = c(24, A, P_)
para(f"The equal average reduces MAE against persistence by {pc(pt.loc[(1, A), 'skill_vs_persistence'])}, {pc(pt.loc[(6, A), 'skill_vs_persistence'])}, "
     f"{pc(pt.loc[(24, A), 'skill_vs_persistence'])} and {pc(pt.loc[(72, A), 'skill_vs_persistence'])} at 1, 6, 24 and 72 h. At 24 h the difference is {-s24.MAE_A_minus_B:.2f} AQI points (95% interval "
     f"{-s24.ci_high:.2f} to {-s24.ci_low:.2f}). An R² of {pt.loc[(1, A), 'R2']:.2f} at 1 h is less impressive than it looks, because persistence already reaches {pt.loc[(1, P_), 'R2']:.2f}: the reported "
     "AQI is built from running averages and changes slowly. Skill should therefore be read against persistence, not from R² alone.")
para(f"Three checks support this result. The hybrid beats persistence at {ss.loc[(24, '2019-20', 'Hybrid'), 'better']:.0f} of {ss.loc[(24, '2019-20', 'Hybrid'), 'stations']:.0f} stations at 24 h. Capping the AQI at its official ceiling of 500, which {pc(cp.loc[24, 'share_above_500'], 1)} of "
     f"test hours exceed, changes the 24 h gain only from {pc(cp.loc[24, 'skill'], 1)} to {pc(cp.loc[24, 'skill_capped'], 1)}. And the GRU is not weaker merely because it saw fewer rows: LightGBM trained on a random sample of the same size, 300,000 rows, still reaches "
     f"{sm[1].MAE:.2f}, {sm[6].MAE:.2f}, {sm[24].MAE:.2f} and {sm[72].MAE:.2f}, below the GRU at every horizon. At 24 h this is slightly better than LightGBM on all rows, so more old data does not always help.")
figure("skill_by_horizon.png", "Figure 2: Reduction in MAE relative to persistence.", 5.6)
para("Averages hide the hours that matter most for health. The table below splits the error by the AQI that followed.")
CT = ("Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe")
bias = lambda x: neg(f"{x.bias:+.1f}")
table("Table 0: Error of the hybrid by observed AQI category, July 2019 to June 2020. Ref. is the MAE of persistence. Bias is forecast minus observed.",
      ["Observed category", "Share of hours", "24 h MAE", "24 h ref.", "24 h bias", "72 h MAE", "72 h ref.", "72 h bias"],
      [[k, pc(ec.loc[(24, "2019-20", "Hybrid", k), "share"], 1), *[x for h in (24, 72) for q in [ec.loc[(h, "2019-20", "Hybrid", k)]] for x in (f"{q.MAE:.1f}", f"{q.Persistence:.1f}", bias(q))]] for k in CT],
      [1.3, .8, .7, .95, .7, .7, .95, .7])
w = lambda h, c="Above 300", per="2019-20", m="Hybrid": ec.loc[(h, per, m, c)]
para(f"The hybrid forecasts too low when the air is bad. For hours above 300 its 24 h bias is {bias(w(24))} points, and at 72 h {bias(w(72))}. It still has a lower error than persistence there ({w(24).MAE:.1f} against {w(24).Persistence:.1f} at 24 h). "
     "Models that minimise absolute error forecast a median, which pulls extreme values toward the centre. Point forecasts should therefore not be used alone to warn of severe pollution; the intervals and the alert rule exist for that purpose.")
para("The AQI is itself built from averages over 8 and 24 h, so a forecast 6 h ahead shares most of its averaging window with data already known. As a check, we trained LightGBM to forecast hourly PM2.5, which has no such overlap.")
table("Table 0: Test MAE for hourly PM2.5, July 2019 to June 2020. Values in µg/m³.", ["Model", *[f"{h} h" for h in H]],
      [[n, *[f"{pm[h].loc[k, 'MAE']:.2f}" for h in H]] for k, n in (("Persistence", "Persistence"), ("Same hour, last known day", "Same hour, last known day"), ("LightGBM", "LightGBM"))], [2.4, .9, .9, .9, .9])
pg = [-pm[h].iloc[0]["diff"] / pm[h].loc[pm[h].iloc[0].best_reference, "MAE"] for h in H]
para(f"Against the better of the two references, error falls by {pc(pg[0])}, {pc(pg[1])}, {pc(pg[2])} and {pc(pg[3])}.")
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
para("The hybrid beats persistence at the 32 unseen stations at every horizon. Their MAE is lower than at seen stations because their air was cleaner, so the reduction against persistence is the fairer measure. "
     f"From the lockdown onward, the gain at 72 h falls from {pc(sk(72, 'Before lockdown'))} to {pc(sk(72, 'Lockdown onward'))}. The model still helps, but its advantage shrinks when conditions change. "
     "This subset also differs in season, so the change cannot be attributed to the lockdown alone.")
h2("5.5 Prediction intervals")
ms = ["Raw quantiles", "Static, pooled", "Adaptive, pooled", "Static, regime", "Adaptive, regime"]
table("Table 5: 90% intervals. Worst gap is the largest coverage error in any AQI category, in percentage points.",
      ["Method", "24 h coverage", "24 h Winkler", "24 h worst gap", "72 h coverage", "72 h Winkler", "72 h worst gap"],
      [[m, *[x for h in (24, 72) for x in (pc(iv.loc[(h, m), "coverage"], 1), f"{iv.loc[(h, m), 'winkler']:.1f}", f"{100 * gap.loc[(h, 'category', m), 'max']:.1f}")]] for m in ms],
      [1.5, .8, .8, .8, .8, .8, .8])
para(f"A single static margin looks acceptable overall at 72 h ({pc(iv.loc[(72, 'Static, pooled'), 'coverage'], 1)}) but hides errors of up to {100 * gap.loc[(72, 'category', 'Static, pooled'), 'max']:.0f} points "
     f"within a category. Of these variants, the adaptive per-category method has the lowest Winkler score at all four horizons and the smallest worst-category gap: {100 * gap.loc[(24, 'category', 'Adaptive, regime'), 'max']:.1f} points at 24 h and "
     f"{100 * gap.loc[(72, 'category', 'Adaptive, regime'), 'max']:.1f} at 72 h. Most of the gain comes from the per-category margins; online updating adds a further improvement. "
     f"At 72 h, coverage of {pc(iv.loc[(72, 'Adaptive, regime'), 'coverage'], 1)} is still slightly below target. Pooled adaptation alone keeps the average right but not the categories.")
worst = lambda h, m: f"{100 * pb[h].loc[m, 'gap']:.1f}"
wd = lambda h, m: "–" if m == OURS else neg(f"{pb[h].loc[m, 'winkler_diff']:+.1f} ({pb[h].loc[m, 'winkler_diff_low']:+.1f} to {pb[h].loc[m, 'winkler_diff_high']:+.1f})")
table("Table 0: Comparison with published online rules. Winkler difference is against the proposed rule, with a 95% interval; positive values favour the proposed rule.",
      ["Method", "24 h worst gap", "24 h Winkler difference", "72 h worst gap", "72 h Winkler difference"],
      [[n, *[x for h in (24, 72) for x in (worst(h, m), wd(h, m))]] for m, n in ((f"{ACI}, one margin", "ACI, one margin"), (f"{PID}, one margin", "PID, one margin"),
        (f"{ACI}, per category", "ACI, per category"), (f"{PID}, per category", "PID, per category"), (OURS, "Proposed, per category"))], [1.7, .8, 1.7, .8, 1.7])
para(f"With a single margin, both published rules leave category errors of {min(100 * pb[h].loc[f'{m}, one margin', 'gap'] for h in (24, 72) for m in (ACI, PID)):.0f} to {max(100 * pb[h].loc[f'{m}, one margin', 'gap'] for h in (24, 72) for m in (ACI, PID)):.0f} points. With one margin per category they come close to the proposed rule, and no Winkler difference "
     "between the per-category versions is clear at 24 or 72 h. The proposed rule has the smallest worst gap in both columns, but the bootstrap intervals of those differences include zero. We therefore claim no advantage for the update rule itself: the gain comes from giving each "
     "AQI category its own margin. The proposed rule is simply the plainest of the three.")
figure("interval_coverage.png", "Figure 3: Coverage of 90% intervals at 24 h, by AQI category and by month.")
figure("episode_example.png", "Figure 4: 24 h forecasts during the autumn 2019 pollution episode at one Delhi station.")
h2("5.6 Early warning")
table("Table 6: Alerts for transitions into Very Poor air (AQI above 300).", ["Horizon", "Rule", "Detected", "Precision", "Hours with alert"],
      [[f"{h} h", r.replace(" %", "%"), pc(al.loc[(h, r), "detected"], 1), pc(al.loc[(h, r), "precision"], 1), pc(al.loc[(h, r), "alert_share"], 1)]
       for h in (6, 24, 72) for r in ("Forecast above 300", "Static 80 % rule", "Adaptive 80 % rule")], [.9, 1.9, 1.0, 1.0, 1.3])
m24 = pd.read_csv(R / "alerts_monthly.csv").query("horizon == 24 and rule == 'Static 80 % rule'")
para("Comparing the forecast with 300 misses most events, because a forecast of the median is cautious about extremes. The calibrated rule meets its 80% target at every horizon over the year. The price is more false alarms: "
     f"at 24 h, precision falls from {pc(al.loc[(24, 'Forecast above 300'), 'precision'])} to {pc(al.loc[(24, 'Static 80 % rule'), 'precision'])}. The target holds on average, not every month: among months with at least 100 event hours, "
     f"24 h detection ranged from {pc(m24.detected.min())} to {pc(m24.detected.max())}. The adaptive version was steadier across months but issued more alerts, at 72 h in {pc(al.loc[(72, 'Adaptive 80 % rule'), 'alert_share'])} of hours, "
     "so we recommend the static rule.")
E = lambda h, rule, per="2019-20", m="Hybrid": ae.loc[(h, per, m, rule)]
FX, CL = "Forecast above 300", "Calibrated"
table("Table 0: Alerts counted by pollution episode, July 2019 to June 2020. A false run is a run of alerts with no hour above 300 among its target hours.",
      ["Horizon", "Rule", "Episodes caught", "Median warning", "False runs"],
      [[f"{h} h", k, pc(E(h, k).episodes_caught), f"{E(h, k).median_warning_h:.0f} h", pc(E(h, k).false_runs)] for h in (6, 24, 72) for k in (FX, CL)], [.8, 1.7, 1.1, 1.1, .9])
para(f"Counting {E(24, CL).episodes:,.0f} episodes instead of hours gives a similar picture. At 24 h the calibrated rule catches {pc(E(24, CL).episodes_caught)} of episodes before they begin, against {pc(E(24, FX).episodes_caught)} for the plain rule, "
     f"and the median first warning comes {E(24, CL).median_warning_h:.0f} h ahead instead of {E(24, FX).median_warning_h:.0f} h. However, {pc(E(24, CL).false_runs)} of its alert runs are false.")
h2("5.7 Ablation and explanation")
table("Table 7: LightGBM ablation at 24 h (one seed).", ["Variant", "MAE", "R²"], [[k, f"{r.MAE:.2f}", f"{r.R2:.3f}"] for k, r in ab.iterrows()], [3.0, 1.0, 1.0])
f = ab.loc["Full model", "MAE"]
para(f"Pollutant inputs and AQI history each lower MAE by about one point. Training on complete rows only, as in the original study, raises it by {ab.loc['Train on complete rows only', 'MAE'] - f:.2f}. Three choices we expected to help did not: "
     f"removing neighbour context, removing the calendar, and predicting the level instead of the change each gave slightly lower error ({ab.loc['No neighbour context', 'MAE']:.2f}, {ab.loc['No calendar', 'MAE']:.2f} and "
     f"{ab.loc['Predict level, not change', 'MAE']:.2f} against {f:.2f}). We did not change the model afterwards, because that would select it on the test set.")
figure("shap_importance.png", "Figure 5: Most influential LightGBM inputs by horizon (share of mean absolute SHAP value).")

h2("5.8 Does the 2015–2018 model still work in 2026?")
para("The Kaggle data end in 2020. For the present situation we downloaded readings from 219 Central Pollution Control Board stations between 19 February 2025 and 24 December 2026 from the public OpenAQ archive[39]. "
     f"The archive holds concentrations but no AQI, so we computed it with the official formula: 24 h means, 8 h means for CO and O₃, at least three pollutants including PM2.5 or PM10, and a cap of 500[40]. On {fc['hours'] / 1e6:.1f} million hours of the older "
     f"file, where a published AQI exists, our values correlate at {fc['correlation']:.2f} with it, with a median difference of {fc['median_abs_diff']:.1f} and a mean difference of {fc['mean_abs_diff']:.1f} points. "
     f"The gap has a clear cause: the published values match a rule that uses 8 h maxima for CO and O₃ and applies the NO₂ table to NOx. With both changes the mean difference on capped values falls from {fv['official']:.1f} to {fv['both']:.1f} points. "
     "We keep the official definition, computed the same way in both periods. After removing "
     "impossible values and sensors stuck for a day or more, 215 stations have at least half a year of valid AQI.")
para("Units needed care. Until December 2026 the archive labelled the gases as ppb, and then switched to µg/m³. At the stations with both labels the typical NO₂ and SO₂ values did not change, so we treat the older label as wrong. "
     "CO changed by a factor of about 1,000 and was converted.")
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
para(f"The frozen model beats persistence at every horizon, by {rng([rsk(h, FZ) for h in H])}, although its training data ended seven and a half years before the test began. Retraining on recent data gives a small gain at 1 and 6 h "
     f"({-rs.loc[(1, RT, FZ), 'diff']:.2f} and {-rs.loc[(6, RT, FZ), 'diff']:.2f} points) and no clear gain at 24 or 72 h. Weather lowers error by {-rs.loc[(24, WX, RT), 'diff']:.2f} points at 24 h and {-rs.loc[(72, WX, RT), 'diff']:.2f} at 72 h, slightly raises it at 1 h, and makes no clear difference at 6 h. "
     f"The upwind term adds {-rs.loc[(6, UP, WX), 'diff']:.2f} points or less at 1 and 6 h and nothing clear beyond. The hybrid with all inputs is the most accurate at 1, 6 and 24 h; at 72 h it is not clearly better than the frozen model. "
     "Persistence is again a demanding reference: at 1 h it already reaches R² = " + f"{rp.loc[(1, 'Persistence'), 'R2']:.3f}.")
figure("then_and_now.png", "Figure 6: Reduction in MAE relative to persistence on July to December 2026.", 5.6)
table("Table 10: 90% intervals on July to December 2026. Worst gap is the largest coverage error in any AQI category, in percentage points.",
      ["Model and margin", "24 h coverage", "24 h Winkler", "24 h worst gap", "72 h coverage", "72 h Winkler", "72 h worst gap"],
      [[f"{m}, {g}", *[x for h in (24, 72) for x in (pc(ri.loc[(h, m, g), "coverage"], 1), f"{ri.loc[(h, m, g), 'winkler']:.1f}", f"{100 * ri.loc[(h, m, g), 'worst_category_gap']:.1f}")]]
       for m in ("Frozen", "Retrained") for g in ("static", "adaptive")], [1.5, .8, .8, .8, .8, .8, .8])
cov = lambda h, m, c: pc(rc.loc[(h, m), c], 1)
para(f"The adaptive rule lowers the Winkler score in every case and brings overall coverage closer to 90%. For the retrained model at 72 h it cuts the worst category gap from {100 * ri.loc[(72, 'Retrained', 'static'), 'worst_category_gap']:.1f} to "
     f"{100 * ri.loc[(72, 'Retrained', 'adaptive'), 'worst_category_gap']:.1f} points. It is not a full remedy: for the frozen model at 72 h the worst gap grows from {100 * ri.loc[(72, 'Frozen', 'static'), 'worst_category_gap']:.1f} to {100 * ri.loc[(72, 'Frozen', 'adaptive'), 'worst_category_gap']:.1f} points, "
     f"and at 24 h gaps of {100 * ri.loc[(24, 'Retrained', 'adaptive'), 'worst_category_gap']:.1f} and {100 * ri.loc[(24, 'Frozen', 'adaptive'), 'worst_category_gap']:.1f} points remain, larger than the {100 * worst_a:.1f} points found in Section 5.5. "
     f"The growth at 72 h comes from the Severe category, where the adaptive intervals cover {cov(72, 'Frozen, adaptive', 'Severe')} of outcomes: they are too wide, not too narrow. These hours are rare, so their margin receives few updates, and the estimate is uncertain "
     f"(95% interval of the worst gap: {100 * rc.loc[(72, 'Frozen, adaptive'), 'low']:.1f} to {100 * rc.loc[(72, 'Frozen, adaptive'), 'high']:.1f} points, against {100 * rc.loc[(72, 'Frozen, static'), 'low']:.1f} to {100 * rc.loc[(72, 'Frozen, static'), 'high']:.1f} for the static margin).")
z = lambda h, m: ec.loc[(h, "2026", m, "Above 300")]
para(f"Severe pollution remains the weak point. When the AQI exceeded 300 in 2026, the 24 h error was {z(24, FZ).Persistence:.1f} for persistence, {z(24, FZ).MAE:.1f} for the frozen model and {z(24, HF).MAE:.1f} for the hybrid, so the hybrid's lower average error does not extend to the worst hours. "
     f"The biases were {bias(z(24, FZ))} and {bias(z(24, HF))} points. The frozen model has a lower 24 h error than persistence at {ss.loc[(24, '2026', FZ), 'better']:.0f} of {ss.loc[(24, '2026', FZ), 'stations']:.0f} stations, and the hybrid at {ss.loc[(24, '2026', HF), 'better']:.0f}.")
E26 = lambda h, m, rule=CL: E(h, rule, "2026", m)
table("Table 0: Alert rules on July to December 2026.", ["Horizon", "Model and rule", "Hours detected", "Precision", "Episodes caught"],
      [[f"{h} h", f"{n}, {k.lower()}", pc(E26(h, m, k).detected), pc(E26(h, m, k).precision), pc(E26(h, m, k).episodes_caught)] for h in (24, 72) for m, n in ((FZ, "Frozen"), (HF, "Hybrid")) for k in (FX, CL)], [.7, 2.3, .9, .9, .9])
para(f"The 80% target does not carry over reliably. At 24 h the frozen model's rule, calibrated on 2019 data, detects {pc(E26(24, FZ).detected)} of event hours, below target but far above the {pc(E26(24, FZ, FX).detected)} of the plain rule. "
     f"The hybrid's rule, calibrated on blocks of April to June 2026, detects {pc(E26(24, HF).detected)}, but with a precision of only {pc(E26(24, HF).precision)}: spring data led to a threshold of {E26(24, HF).threshold:.0f}, which is too low for autumn and winter. "
     "Thresholds should therefore be calibrated on the same season and checked regularly.")

h2("5.9 Risk of severe pollution")
NM = {CUR: "Current hybrid", "Current AQI only": "Current AQI only", "Weighted point forecast": "Weighted point forecast", SEV: "Severe-risk model", REG: "  + regional inputs", GFS: "  + weather forecasts", PAT: "Patch transformer", GRA: "Graph transformer"}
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
para(f"In 2019–2020 the severe-risk model with regional inputs lowers the Brier score by {pc(-x19.loc[(REG, FIX), 'diff'] / x19.loc[(CUR, FIX), 'brier'])}, and its interval excludes zero. In 2026 the best version, without extra inputs, is {pc(-x26.loc[(SEV, FIX), 'diff'] / x26.loc[(CUR, FIX), 'brier'])} better, "
     f"but its interval reaches zero. The criterion was therefore not met. Weighting severe hours in the point forecast did not help in either period. At 72 h no severe-risk model beat the hybrid with the fixed map.")
para(f"The ranking of hours tells a different story. With the same number of alerts as the calibrated rule of Section 4.5, the version with weather forecasts detects {pc(x26.loc[(GFS, FIX), 'detected_at_budget'])} of events in 2026, against {pc(x26.loc[(CUR, FIX), 'detected_at_budget'])} for the hybrid. "
     "The weakness lay in turning a good ranking into probabilities: the calibration blocks of 2026 fall in April to June, when 4.1% of hours are severe, against 7.8% in the test period, and in a different season.")
h2("5.A Where the probabilities come from")
table("Table 0: Exploratory test: Brier score at 24 h by source of the probability.", ["Model", *[f"{y}, {k}" for y in ("2019–20", "2026") for k in ("fixed", "rolling", "own")]],
      [[NM[m], *[b4(fu[p, 24].loc[(m, k), "brier"]) if (m, k) in fu[p, 24].index else "–" for p in (2019, 2026) for k in (FIX, ROL, OWN)]] for m in (CUR, SEV, REG, GFS, PAT, GRA)], [1.55, .8, .8, .8, .8, .8, .8])
figure("severe_difference.png", "Figure 0: Brier score at 24 h compared with the current hybrid, with 95% intervals. The fixed map is compared with the hybrid under the fixed map; the other two are compared with the hybrid under the rolling map.")
para(f"In 2026 the source of the probability changes the conclusion. With the fixed map, weather forecasts seem useless. With the rolling map the same model beats the hybrid under the same map ({sdt(2026, 24, GFS, ROL)}). Its own probabilities, never refitted, do slightly better still "
     f"({sdt(2026, 24, GFS, OWN)}), a gain of {pc(-own['diff'] / best.brier)}. Applying the fixed map to that model raised its Brier score by {-x26.loc[(GFS, OWN), 'roll']:.4f} (95% interval {-x26.loc[(GFS, OWN), 'roll_high95']:.4f} to {-x26.loc[(GFS, OWN), 'roll_low95']:.4f}).")
para(f"This is not a rule for every model. The transformers' own probabilities were as good as the classifier's in 2019–2020 for the patch version, but failed in 2026: the Brier score rose to {b4(x26.loc[(PAT, OWN), 'brier'])} and {b4(x26.loc[(GRA, OWN), 'brier'])}. When the graph transformer "
     f"gave a chance of about {pc(rl.loc[(GRA, OWN, 6), 'forecast'])}, the AQI exceeded 300 only {pc(rl.loc[(GRA, OWN, 6), 'observed'])} of the time. The severe-risk model with weather forecasts was also overconfident, but much less: {pc(rl.loc[(GFS, OWN, 6), 'observed'])} at a stated {pc(rl.loc[(GFS, OWN, 6), 'forecast'])}. "
     "Links between stations did not improve the transformer in either period.")
figure("severe_reliability.png", "Figure 0: Stated probability and observed share of AQI above 300 at 24 h, July to December 2026. Points on the dashed line are perfectly calibrated.")
y19, y26 = fu[2019, 72], fu[2026, 72]
para(f"In 2019–2020 the advantage of the severe-risk model over the hybrid is no longer clear once the hybrid also gets the rolling map ({sdt(2019, 24, REG, ROL)}): part of the planned gain came from the hybrid's ageing map. At 72 h the best scores come from the patch transformer in 2019–2020 "
     f"({b4(y19.loc[(PAT, OWN), 'brier'])}) and from the severe-risk model with weather forecasts in 2026 ({b4(y26.loc[(GFS, OWN), 'brier'])}), but neither is clearly better than the hybrid. Weekly refitting did not help at 72 h in 2026: the hybrid went from {b4(y26.loc[(CUR, FIX), 'brier'])} to {b4(y26.loc[(CUR, ROL), 'brier'])}.")
h2("5.B When and where severe hours occur")
def gl(split):
    return [g for g in dict.fromkeys(gr.loc[split].index.get_level_values(0))]
order_ = [("Season", g) for g in ("Monsoon (Jun-Sep)", "Post-monsoon (Oct-Nov)", "Winter (Dec-Feb)")] + [("Region", g) for g in ("Indo-Gangetic Plain", "Elsewhere")] + [("Main pollutant", g) for g in ("PM2.5", "PM10")] + \
         [("Forecast mixing height", g) for w_ in ("Low", "Middle", "High") for g in gl("Forecast mixing height") if g.startswith(w_)]
show = {"Season": "", "Region": "", "Main pollutant": "Main pollutant ", "Forecast mixing height": "Mixing height: "}
sk = lambda s_, g, m: neg(f"{gr.loc[(s_, g, m), 'skill_vs_base_rate'] + 0:.2f}".replace("-0.00", "0.00"))
table("Table 0: Severe hours and skill at 24 h by group, July to December 2026. Skill is one minus the Brier score divided by that of always forecasting the group's own event rate; all models use the rolling map. December is the only winter month.",
      ["Group", "Share above 300", "Hybrid", "Severe-risk", "+ weather"], [[(show[a] + (b if a != "Forecast mixing height" else b[0].lower() + b[1:])).replace("(Jun-Sep)", "(Jun–Sep)").replace("(Oct-Nov)", "(Oct–Nov)").replace("(Dec-Feb)", "(Dec–Feb)"), pc(gr.loc[(a, b, CUR), "event_rate"], 1), sk(a, b, CUR), sk(a, b, SEV), sk(a, b, GFS)] for a, b in order_], [2.4, .9, .75, .85, .85])
lo_, hi_ = [g for g in gl("Forecast mixing height") if g.startswith("Low")][0], [g for g in gl("Forecast mixing height") if g.startswith("High")][0]
er = lambda a, b: pc(gr.loc[(a, b, CUR), "event_rate"], 1)
para(f"Severe hours are concentrated. They follow {er('Forecast mixing height', lo_)} of forecasts when the predicted mixing height is in its lowest third, and {er('Forecast mixing height', hi_)} when it is in the highest. They are ten times as common in the Indo-Gangetic Plain ({er('Region', 'Indo-Gangetic Plain')}) as elsewhere "
     f"({er('Region', 'Elsewhere')}), and far more common when PM2.5 rather than PM10 sets the AQI ({er('Main pollutant', 'PM2.5')} against {er('Main pollutant', 'PM10')}). This agrees with the known role of shallow winter mixing layers, although the comparison is an association and mixing height also follows the season. "
     "All models have most skill where severe hours are common and little in the monsoon, when they are rare.")

h1("6. Discussion and limitations")
para("Can the forecasts be trusted when it matters most? Partly. Point forecasts cannot: they run low in severe hours. A severe-risk probability can be useful one day ahead, but whether it can be believed depended on how the probability was made. A map fitted a few months earlier, in the wrong season, "
     "was enough to hide a real gain. The model with the best average score was not always the best calibrated, and the deep networks that looked competitive on one period were overconfident on the next. We suggest that severe-pollution studies report proper scores on all hours, test on more than one period, and "
     "check the calibration of the raw output before refitting it.")
para("The audit shows that a small oversight can turn a moderate model into an apparently excellent one, and that a very simple reference, here a lookup table, can expose it. We suggest that AQI studies report "
     "persistence, test on later dates, and check whether any input is computed from the target. We do not compare our error values with those of other papers, because they use different cities, periods and tasks.")
para("Several limits remain. Neither dataset has traffic or emission variables, and Section 5.8 uses observed weather; forecasts enter only in Section 5.9, from one daily run on a coarse grid. The recent test covers July to December only, with one severe season, and rests on an AQI we computed; readings between 2020 and 2025 are too sparse in the archive to show how skill changed in between. The stations also differ between periods, so error values in Sections 5.2 and 5.8 should not be compared directly. In the older file, neighbours are defined by state because it has no coordinates. It also contains AQI values "
     "up to 3,133, well above the usual 500 ceiling; we kept them as recorded. The adaptive method has long-run coverage behaviour but no exact guarantee for each hour, station or category. "
     "Our comparison leaves out the optional score model of conformal PID, so a fuller version might do better. The rolling map and own-probability results were prompted by the planned test, so they need confirmation on new data. The transformers were trained with limited compute, and larger or tuned versions may do better. Finally, the study replays past data and is not a live warning service.")
h1("7. Conclusion")
para(f"Without target leakage, AQI forecasting for India is harder than the earlier version of this work suggested, but useful skill remains: the hybrid beats persistence at every horizon and at unseen stations, and a model trained on 2015–2018 still does so in 2026. Average skill is not enough for warnings. "
     f"Point forecasts run low above an AQI of 300. A classifier for that risk improved the 24 h Brier score in 2019–2020 and ranked risky hours better in 2026, but did not meet our planned criterion there, most likely because its probabilities had been refitted on an unrepresentative season. Used directly with archived weather "
     f"forecasts, it was {pc(-own['diff'] / best.brier)} better than the best version of the hybrid. For intervals, a separate online margin per AQI category kept coverage close to its target. A live trial over a full year, with the analysis plan fixed in advance, is the most important next step.")
h1("Data and code availability")
para("Data: Kaggle, Air Quality Data in India (2015–2020)[26], and the OpenAQ public archive for 2025–2026[39] and the NOAA GFS archive[46]. Code, the analysis plan, results and an interactive website: https://github.com/yuktamore17/BDA-YUKTA-.", AL.LEFT)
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
    12: "A. A. M. Ahmed *et al.*, “An advanced deep learning predictive model for air quality index forecasting with remote satellite-derived hydro-climatological variables,” *Sci. Total Environ.*, 2024.",
    13: "A. Barthwal and A. K. Goel, “Advancing air quality prediction models in urban India: A deep learning approach integrating DCNN and LSTM architectures for AQI time-series classification,” *Model. Earth Syst. Environ.*, vol. 10, pp. 2935–2955, 2024.",
    14: "A. M. Soe, S. S. M. Than, and A. H. Maw, “Analysis of air quality index using Apache Spark framework,” in *Proc. 5th Int. Conf. Adv. Inf. Technol. (ICAIT)*, 2024, doi: 10.1109/ICAIT65209.2024.10754911.",
    16: "V. Makula and A. Khare, “A machine learning framework with big data analytics for predicting air pollution across cities,” in *Multifaceted Approaches for Data Acquisition, Processing & Communication*, 2024, pp. 50–58, doi: 10.1201/9781003470939-8.",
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
    41: "S. Lerch, T. L. Thorarinsdottir, F. Ravazzolo, and T. Gneiting, “Forecaster's dilemma: Extreme events and forecast evaluation,” *Statist. Sci.*, vol. 32, no. 1, pp. 106–127, 2017.",
    42: "G. W. Brier, “Verification of forecasts expressed in terms of probability,” *Mon. Weather Rev.*, vol. 78, no. 1, pp. 1–3, 1950.",
    43: "A. Niculescu-Mizil and R. Caruana, “Predicting good probabilities with supervised learning,” in *Proc. 22nd Int. Conf. Mach. Learn.*, 2005, pp. 625–632.",
    44: "A. Vaswani *et al.*, “Attention is all you need,” in *Proc. Adv. Neural Inf. Process. Syst.*, vol. 30, 2017.",
    45: "Y. Nie, N. H. Nguyen, P. Sinthong, and J. Kalagnanam, “A time series is worth 64 words: Long-term forecasting with transformers,” in *Proc. Int. Conf. Learn. Represent.*, 2023.",
    46: "National Oceanic and Atmospheric Administration, “NOAA Global Forecast System (GFS).” [Online]. Available: https://registry.opendata.aws/noaa-gfs-bdp-pds/. Accessed: Dec. 28, 2026.",
}
order = []
for c in cites:
    keys = [int(k) for k in c.text.strip("[]").split(",")]
    order += [k for k in keys if k not in order]
    c.text = ", ".join(f"[{n}]" for n in sorted(order.index(k) + 1 for k in keys))
for i, k in enumerate(order, 1):
    p = d.add_paragraph()
    p.alignment, f = AL.LEFT if "http" in REFS[k] else AL.JUSTIFY, p.paragraph_format
    f.left_indent, f.first_line_indent, f.space_after = Inches(.25), Inches(-.25), Pt(2)
    f.tab_stops.add_tab_stop(Inches(.25))
    for n, part in enumerate(re.split(r"\*", f"[{i}]\t{REFS[k]}")):
        t = p.add_run(part)
        t.italic, t.font.size = n % 2 == 1, Pt(8)
for who in ("FIRST", "SECOND", "THIRD"):
    p = para(f"[{who} AUTHOR] [Short biography: degrees with institutions and years, current position, research interests, and a photograph, as the journal requires.]", AL.JUSTIFY, 8, after=6, indent=False)
    p.paragraph_format.space_before = Pt(8 if who == "FIRST" else 0)
d.core_properties.author = d.core_properties.last_modified_by = ""
d.core_properties.title = "Can Air Quality Forecasts Be Trusted When It Matters Most?"
for z in d.settings.element.findall(qn("w:zoom")):
    z.set(qn("w:percent"), "100")
d.save(sys.argv[1])
print(len(order), "references")

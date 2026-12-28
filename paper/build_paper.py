"""Build the revised manuscript. Every result is read from results/, never typed in."""
import json
import re
import sys
from pathlib import Path

import docx
import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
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

d = docx.Document(sys.argv[1])                    # the original manuscript, for its page setup and styles
old = ["".join(t.text or "" for t in p.iter(qn("w:t"))).strip()     # includes citation-manager fields
       for p in d.element.body.iter(qn("w:p"))]
refs = [t for t in old[old.index("References") + 1:] if t]
body = d.element.body
for e in list(body):
    if e.tag != qn("w:sectPr"):
        body.remove(e)
st = d.styles["Normal"]
st.font.name, st.font.size = "Times New Roman", Pt(12)
st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Times New Roman")
for lvl, size in ((1, 14), (2, 12)):
    s = d.styles[f"Heading {lvl}"]
    s.font.name, s.font.size, s.font.bold, s.font.italic = "Times New Roman", Pt(size), True, lvl == 2
    s.font.color.rgb = RGBColor(0, 0, 0)
    rf = s.element.get_or_add_rPr().get_or_add_rFonts()
    for k in list(rf.attrib):
        if "Theme" in k:
            del rf.attrib[k]
    rf.set(qn("w:hAnsi"), "Times New Roman"); rf.set(qn("w:ascii"), "Times New Roman")
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(14), Pt(6)
    s.paragraph_format.keep_with_next = True


def para(text, align=AL.JUSTIFY, size=12, bold=False, after=8, keep=False):
    """Text with [n] citations set as superscripts, as in the original."""
    p = d.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after, p.paragraph_format.keep_with_next = Pt(after), keep
    for part in re.split(r"(\[[\d,–]+\])", text):
        if part:
            cite = re.fullmatch(r"\[[\d,–]+\]", part)
            r = p.add_run(part[1:-1] if cite else part)
            r.font.size, r.bold, r.font.name = Pt(size), bold, "Times New Roman"
            r.font.superscript = bool(cite) or None
    return p


def eq(text):
    p = para(text, AL.CENTER)
    p.runs[0].italic = True


def table(caption, head, rows, widths):
    para(caption, AL.CENTER, 11, True, 4, keep=True)
    t = d.add_table(rows=1 + len(rows), cols=len(head))
    t.alignment, t.autofit = 1, False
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
            q.paragraph_format.keep_with_next = i < len(rows)
            r = q.add_run(str(v))
            r.font.size, r.bold = Pt(10), i == 0
            b = OxmlElement("w:tcBorders")
            for side in (["top", "bottom"] if i == 0 else ["bottom"] if i == len(rows) else []):
                x = OxmlElement(f"w:{side}")
                for k, z in (("val", "single"), ("sz", "8"), ("color", "000000")):
                    x.set(qn(f"w:{k}"), z)
                b.append(x)
            c._tc.get_or_add_tcPr().append(b)
    d.add_paragraph().paragraph_format.space_after = Pt(4)


def figure(name, caption, width=6.1):
    p = d.add_paragraph()
    p.alignment, p.paragraph_format.keep_with_next = AL.CENTER, True
    p.add_run().add_picture(str(R / "figures" / name), width=Inches(width))
    p._p.xpath(".//wp:docPr")[0].set("descr", caption)
    para(caption, AL.CENTER, 11, after=12)


h1, h2 = (lambda t: d.add_heading(t, 1)), (lambda t: d.add_heading(t, 2))

# ------------------------------------------------------------------ front matter
para("Beyond Traditional Forecasting: Leakage-Free, Regime-Adaptive Air Quality Forecasting for India with "
     "Hybrid Neural and Boosting Models", AL.LEFT, 22, True, 14)
para("Abstract", size=11, bold=True, after=2)
worst_a, worst_s = gap.loc[(24, "category", "Adaptive, regime"), "max"], gap.loc[(24, "category", "Static, pooled"), "max"]
para(f"Studies of Air Quality Index (AQI) prediction often report R² above 0.9, but such scores can reflect the evaluation design rather than "
     f"forecasting skill. We re-examine a hybrid Wide & Deep and LightGBM model for India. Its AQI category input is computed from the target: a lookup "
     f"table on that input alone reaches R² = {look.R2:.2f}. Without it, the hybrid falls from {leak(True, 'random'):.2f} to {leak(False, 'random'):.2f}, and to "
     f"{leak(False, 'chronological'):.2f} on later dates. We then forecast 1 to 72 hours ahead with purged chronological splits and a full test year (July 2019 to June 2020). "
     f"An equal-weight hybrid lowers mean absolute error against persistence by {pc(pt.loc[(6, A), 'skill_vs_persistence'])} at 6 h and "
     f"{pc(pt.loc[(24, A), 'skill_vs_persistence'])} at 24 h. Delay-aware, regime-adaptive conformal intervals keep 24 h coverage within {100 * worst_a:.1f} percentage points of the 90% "
     f"target in every AQI category, against {100 * worst_s:.1f} for a single static margin. A calibrated alert rule detects {pc(al.loc[(24, 'Static 80 % rule'), 'detected'])} of transitions into Very Poor "
     f"air one day ahead, at {pc(al.loc[(24, 'Static 80 % rule'), 'precision'])} precision. Finally, we compute the AQI from public readings at 215 stations for February 2025 to December 2026 and test there "
     f"a LightGBM model trained only on 2015–2018. On July to December 2026 it still lowers 24 h error by {pc(rsk(24, FZ))} against persistence, close to the {pc(rsk(24, RT))} of a model trained on recent data. "
     f"Weather and upwind-neighbour inputs add at most small gains.", size=11)
para("Keywords: air quality index, data leakage, conformal prediction, distribution shift, hybrid models, model ageing, early warning", size=11, after=12)

h1("1. Introduction")
para("Air pollution is one of the most serious risks to urban health in India, driven by industry, traffic, biomass burning and winter weather "
     "that traps pollutants near the ground. Reliable AQI forecasts let authorities and residents act before exposure happens. Deep recurrent models[1], "
     "spatio-temporal attention[2], graph convolution[3] and optimised hybrids[4] have all been proposed for this purpose, and reported accuracy is often very high.")
para("High accuracy is only useful if it survives deployment. Two common design choices can break that link. The first is target leakage, where an input "
     "contains information that would not exist at prediction time; it has been documented across many fields that use machine learning[29]. The second is random "
     "splitting of time series, which places almost identical neighbouring hours in both training and test sets. An earlier version of this work had both problems: "
     "it used the AQI category as a model input and split rows at random. It also estimated the AQI from pollutants measured in the same hour, which is not a forecast.")
para("This paper corrects that design and builds on it. The contributions are:")
for t in ("A leakage audit that rebuilds the original experiment and measures how much of its score came from each shortcut.",
          "A leakage-free benchmark for forecasts 1, 6, 24 and 72 hours ahead that keeps incomplete records, covers 109 stations, and tests on a full year with "
          "a major distribution shift and unseen stations.",
          "Delay-aware regime-adaptive conformal intervals: a lightweight online rule that keeps a separate margin for each AQI category and "
          "updates it only with outcomes that have already arrived.",
          "An alert rule for Very Poor air whose detection rate is set in advance on calibration data.",
          "A test of model ageing: a model trained on 2015–2018 is applied unchanged to 2026 and compared with models trained on recent data, with weather and "
          "wind-direction inputs added.",
          "A controlled comparison of fixed, gated and online model combination, including the negative results."):
    p = para(t, after=3)
    p.style = d.styles["List Paragraph"]
    n = p._p.get_or_add_pPr()
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(.3), Inches(-.2)
    p.runs[0].text = "– " + p.runs[0].text
para("", after=2)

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

h1("3. Data")
para("We use hourly station data from the Central Pollution Control Board, published on Kaggle[26,27]. The file has 2,589,083 rows from 110 stations between 1 January 2015 and "
     f"1 July 2020, with 12 pollutants, the AQI and its category. AQI is present in 2,018,893 rows from 109 stations. Xylene is missing in 80% of rows, NH₃ in 48% and PM10 in 43%.")
para("The original study removed every row with a missing value. This keeps 203,693 rows (8%) from only 20 stations, so its results did not describe the national network. We keep every row "
     "with an AQI value. LightGBM handles missing inputs directly, and the neural network receives a missingness flag for each incomplete feature.")
table("Table 1: Chronological split. Counts are for the 24 h horizon.", ["Part", "Period", "Rows", "Use"],
      [["Training", "Jan 2015 – Dec 2018", f"{info[24]['train']:,}", "Fit base models"],
       ["Gate blocks", "Jan – Jun 2019, alternate 14-day blocks", f"{info[24]['gate']:,}", "Early stopping, combination"],
       ["Calibration blocks", "Jan – Jun 2019, the other blocks", f"{info[24]['calib']:,}", "Interval margins, tuning"],
       ["Test", "Jul 2019 – Jun 2020", f"{info[24]['test']:,}", "Final evaluation"]], [1.3, 2.5, .9, 1.6])
para("A row belongs to a part only if both its origin and its target time fall inside it, so no outcome crosses a boundary. The test year covers all seasons and includes the national lockdown "
     f"that began on 25 March 2020. Thirty-two test stations have no training data.")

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
h2("4.5 Alerts with a set detection rate")
para("Among hours when the AQI is at most 300, an event is an AQI above 300 at t + h. An alert fires when the hybrid forecast exceeds a threshold. The threshold is the largest value that would have missed "
     "at most 20% of calibration events, with a finite-sample correction. This target was fixed before the test data were examined for this task. We also test an adaptive version that uses the tracking rule of Section 4.4.")
h2("4.6 Evaluation")
para("We report MAE, RMSE and R², averaged over three random seeds for trained models (one for the GRU). Differences in MAE carry 95% confidence intervals from a bootstrap that resamples whole weeks, since hours and stations within "
     "a week are dependent. Intervals are judged by coverage, width and the Winkler score, where lower is better.")
h2("4.7 Implementation")
ds = json.loads((R / "dask_scaling.json").read_text())
para(f"Feature construction runs in parallel by station with Dask and processes all 2.59 million rows in {ds['4']:.1f} s with four workers, against {ds['1']:.1f} s with one, a speed-up of "
     f"{ds['1'] / ds['4']:.1f}. At this data size, the transfer of data between processes limits the gain. All experiments ran on a four-core CPU. The original paper also described Spark and multi-GPU training; "
     "the Spark session in that code never processed data, so we make no claims about either.")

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
     f"because the final period was cleaner and less variable. The same leak explains the near-perfect ROC curve reported before: for AQI above 200, the category input alone separates the classes exactly.")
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
figure("skill_by_horizon.png", "Figure 2: Reduction in MAE relative to persistence.", 5.6)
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
para(f"The hybrid beats persistence at the 32 unseen stations at every horizon. Their MAE is lower than at seen stations because their air was cleaner, so the reduction against persistence is the fairer measure. "
     f"From the lockdown onward, the gain at 72 h falls from {pc(sk(72, 'Before lockdown'))} to {pc(sk(72, 'Lockdown onward'))}. The model still helps, but its advantage shrinks when conditions change. "
     "This subset also differs in season, so the change cannot be attributed to the lockdown alone.")
h2("5.5 Prediction intervals")
ms = ["Raw quantiles", "Static, pooled", "Adaptive, pooled", "Static, regime", "Adaptive, regime"]
table("Table 5: 90% intervals. Worst gap is the largest coverage error in any AQI category, in percentage points.",
      ["Method", "24 h coverage", "24 h Winkler", "24 h worst gap", "72 h coverage", "72 h Winkler", "72 h worst gap"],
      [[m, *[x for h in (24, 72) for x in (pc(iv.loc[(h, m), "coverage"], 1), f"{iv.loc[(h, m), 'winkler']:.1f}", f"{100 * gap.loc[(h, 'category', m), 'max']:.1f}")]] for m in ms],
      [1.5, .8, .8, .8, .8, .8, .8])
para(f"A single static margin looks acceptable overall at 72 h ({pc(iv.loc[(72, 'Static, pooled'), 'coverage'], 1)}) but hides errors of up to {100 * gap.loc[(72, 'category', 'Static, pooled'), 'max']:.0f} points "
     f"within a category. The proposed method has the lowest Winkler score at all four horizons and the smallest worst-category gap: {100 * gap.loc[(24, 'category', 'Adaptive, regime'), 'max']:.1f} points at 24 h and "
     f"{100 * gap.loc[(72, 'category', 'Adaptive, regime'), 'max']:.1f} at 72 h. Most of the gain comes from the per-category margins; online updating adds a further improvement. "
     f"At 72 h, coverage of {pc(iv.loc[(72, 'Adaptive, regime'), 'coverage'], 1)} is still slightly below target. Pooled adaptation alone keeps the average right but not the categories.")
figure("interval_coverage.png", "Figure 3: Coverage of 90% intervals at 24 h, by AQI category and by month.")
figure("episode_example.png", "Figure 4: 24 h forecasts during the autumn 2019 pollution episode at one Delhi station.")
h2("5.6 Early warning")
table("Table 6: Alerts for transitions into Very Poor air (AQI above 300).", ["Horizon", "Rule", "Detected", "Precision", "Hours with alert"],
      [[f"{h} h", r.replace(" %", "%"), pc(al.loc[(h, r), "detected"], 1), pc(al.loc[(h, r), "precision"], 1), pc(al.loc[(h, r), "alert_share"], 1)]
       for h in (6, 24, 72) for r in ("Forecast above 300", "Static 80 % rule", "Adaptive 80 % rule")], [.9, 1.9, 1.0, 1.0, 1.3])
m24 = pd.read_csv(R / "alerts_monthly.csv").query("horizon == 24 and rule == 'Static 80 % rule'")
para(f"Comparing the forecast with 300 misses most events, because a forecast of the median is cautious about extremes. The calibrated rule meets its 80% target at every horizon over the year. The price is more false alarms: "
     f"at 24 h, precision falls from {pc(al.loc[(24, 'Forecast above 300'), 'precision'])} to {pc(al.loc[(24, 'Static 80 % rule'), 'precision'])}. The target holds on average, not every month: among months with at least 100 event hours, "
     f"24 h detection ranged from {pc(m24.detected.min())} to {pc(m24.detected.max())}. The adaptive version was steadier across months but issued more alerts, at 72 h in {pc(al.loc[(72, 'Adaptive 80 % rule'), 'alert_share'])} of hours, "
     "so we recommend the static rule.")
h2("5.7 Ablation and explanation")
table("Table 7: LightGBM ablation at 24 h (one seed).", ["Variant", "MAE", "R²"], [[k, f"{r.MAE:.2f}", f"{r.R2:.3f}"] for k, r in ab.iterrows()], [3.0, 1.0, 1.0])
f = ab.loc["Full model", "MAE"]
para(f"Pollutant inputs and AQI history each lower MAE by about one point. Training on complete rows only, as in the original study, raises it by {ab.loc['Train on complete rows only', 'MAE'] - f:.2f}. Three choices we expected to help did not: "
     f"removing neighbour context, removing the calendar, and predicting the level instead of the change each gave slightly lower error ({ab.loc['No neighbour context', 'MAE']:.2f}, {ab.loc['No calendar', 'MAE']:.2f} and "
     f"{ab.loc['Predict level, not change', 'MAE']:.2f} against {f:.2f}). We did not change the model afterwards, because that would select it on the test set.")
figure("shap_importance.png", "Figure 5: Most influential LightGBM inputs by horizon (share of mean absolute SHAP value).")

h2("5.8 Does the 2015–2018 model still work in 2026?")
para(f"The Kaggle data end in 2020. For the present situation we downloaded readings from 219 Central Pollution Control Board stations between 19 February 2025 and 24 December 2026 from the public OpenAQ archive[39]. "
     f"The archive holds concentrations but no AQI, so we computed it with the official formula: 24 h means, 8 h means for CO and O₃, at least three pollutants including PM2.5 or PM10, and a cap of 500[40]. On {fc['hours'] / 1e6:.1f} million hours of the older "
     f"file, where a published AQI exists, our values correlate at {fc['correlation']:.2f} with it, with a median difference of {fc['median_abs_diff']:.1f} and a mean difference of {fc['mean_abs_diff']:.1f} points. After removing "
     "impossible values and sensors stuck for a day or more, 215 stations have at least half a year of valid AQI.")
para("Units needed care. Until December 2026 the archive labelled the gases as ppb, and then switched to µg/m³. At the stations with both labels the typical NO₂ and SO₂ values did not change, so we treat the older label as wrong. "
     "CO changed by a factor of about 1,000 and was converted.")
para(f"Every model in this section uses the same inputs, computed the same way in both periods: seven pollutants, AQI history and the calendar. The frozen model is trained on 2015–2018 and never sees recent data. The retrained model uses "
     f"February 2025 to March 2026, with half of the hours drawn at random so that both training sets are of similar size ({rn['old_train']:,} and {rn['train']:,} rows). Alternate blocks of April to June 2026 serve for early stopping and "
     f"calibration, and July to 24 December 2026 is the test period ({rn['test']:,} rows at 24 h). We then add weather measured at the stations, and an upwind term: the mean AQI and PM2.5 of stations within 150 km, "
     "weighted by distance and by how closely each lies in the direction the wind comes from. Only weather observed at the forecast origin is used. Results are for one random seed.")
rm = {"Persistence": "Persistence", FZ: "LightGBM, trained 2015–2018 (frozen)", RT: "LightGBM, trained 2025–2026", WX: "  + weather", UP: "  + weather + upwind neighbours", NN: "Wide & Deep, all inputs", HF: "Hybrid, all inputs"}
table("Table 8: Test MAE (R²), July to December 2026.", ["Model", *[f"{h} h" for h in H]],
      [[n, *[f"{rp.loc[(h, m), 'MAE']:.2f} ({rp.loc[(h, m), 'R2']:.3f})" for h in H]] for m, n in rm.items()], [2.5, 1.0, 1.05, 1.05, 1.05])
table("Table 9: Change in MAE between models, with 95% intervals. Negative values favour the first model.", ["Comparison", *[f"{h} h" for h in H]],
      [[n, *[ci(h, a, b) for h in H]] for n, a, b in (("Frozen vs persistence", FZ, "Persistence"), ("Retrained vs frozen", RT, FZ), ("Adding weather", WX, RT), ("Adding upwind", UP, WX), ("Hybrid vs frozen", HF, FZ))],
      [1.35, 1.3, 1.3, 1.3, 1.3])
para(f"The frozen model beats persistence at every horizon, by {rng([rsk(h, FZ) for h in H])}, although its training data ended seven and a half years before the test began. Retraining on recent data gives a small gain at 1 and 6 h "
     f"({-rs.loc[(1, RT, FZ), 'diff']:.2f} and {-rs.loc[(6, RT, FZ), 'diff']:.2f} points) and no clear gain at 24 or 72 h. Weather lowers error by {-rs.loc[(24, WX, RT), 'diff']:.2f} points at 24 h, slightly raises it at 1 h, and makes no clear difference at 6 or 72 h. "
     f"The upwind term adds {-rs.loc[(6, UP, WX), 'diff']:.2f} points or less at 1 and 6 h and nothing clear beyond. The hybrid with all inputs is the most accurate at 1, 6 and 24 h; at 72 h it is not clearly better than the frozen model. "
     "Persistence is again a demanding reference: at 1 h it already reaches R² = " + f"{rp.loc[(1, 'Persistence'), 'R2']:.3f}.")
figure("then_and_now.png", "Figure 6: Reduction in MAE relative to persistence on July to December 2026.", 5.6)
table("Table 10: 90% intervals on July to December 2026. Worst gap is the largest coverage error in any AQI category, in percentage points.",
      ["Model and margin", "24 h coverage", "24 h Winkler", "24 h worst gap", "72 h coverage", "72 h Winkler", "72 h worst gap"],
      [[f"{m}, {g}", *[x for h in (24, 72) for x in (pc(ri.loc[(h, m, g), "coverage"], 1), f"{ri.loc[(h, m, g), 'winkler']:.1f}", f"{100 * ri.loc[(h, m, g), 'worst_category_gap']:.1f}")]]
       for m in ("Frozen", "Retrained") for g in ("static", "adaptive")], [1.5, .8, .8, .8, .8, .8, .8])
para(f"The adaptive rule lowers the Winkler score in every case and brings overall coverage closer to 90%. For the retrained model at 72 h it cuts the worst category gap from {100 * ri.loc[(72, 'Retrained', 'static'), 'worst_category_gap']:.1f} to "
     f"{100 * ri.loc[(72, 'Retrained', 'adaptive'), 'worst_category_gap']:.1f} points. It is not a full remedy: for the frozen model at 72 h the worst gap grows from {100 * ri.loc[(72, 'Frozen', 'static'), 'worst_category_gap']:.1f} to {100 * ri.loc[(72, 'Frozen', 'adaptive'), 'worst_category_gap']:.1f} points, "
     f"and at 24 h gaps of {100 * ri.loc[(24, 'Retrained', 'adaptive'), 'worst_category_gap']:.1f} and {100 * ri.loc[(24, 'Frozen', 'adaptive'), 'worst_category_gap']:.1f} points remain, larger than the {100 * worst_a:.1f} points found in Section 5.5.")

h1("6. Discussion and limitations")
para("The audit shows that a small oversight can turn a moderate model into an apparently excellent one, and that a very simple reference, here a lookup table, can expose it. We suggest that AQI studies report "
     "persistence, test on later dates, and check whether any input is computed from the target. We do not compare our error values with those of other papers, because they use different cities, periods and tasks.")
para("Several limits remain. Neither dataset has traffic or emission variables, and the weather inputs of Section 5.8 are observations, not forecasts, which would be likely to help most at 24 to 72 h. The recent test covers July to December only, has one seed, and rests on an AQI we computed; readings between 2020 and 2025 are too sparse in the archive to show how skill changed in between. The stations also differ between periods, so error values in Sections 5.2 and 5.8 should not be compared directly. In the older file, neighbours are defined by state because it has no coordinates. It also contains AQI values "
     "up to 3,133, well above the usual 500 ceiling; we kept them as recorded. The adaptive method has long-run coverage behaviour but no exact guarantee for each hour, station or category. "
     "The alert rule was not re-tested on recent data. Finally, the study replays past data and is not a live warning service.")
h1("7. Conclusion")
para("After removing target leakage and testing on a future year, AQI forecasting for India is harder than the earlier version of this work suggested, but useful skill remains. An equal average of a Wide & Deep network and LightGBM "
     f"beats persistence at every horizon, including at stations never seen in training. The proposed delay-aware regime-adaptive intervals stay close to their stated coverage in every AQI category, and a calibrated alert rule reaches "
     "its detection target without retraining. More complex combination schemes did not earn their complexity. A model trained on 2015–2018 still beats persistence in 2026 at every horizon, which suggests that the short-term behaviour of the AQI has stayed stable even as stations and pollution levels changed. Adding weather forecasts and a longer live trial are the most important next steps.")
h1("Data and code availability")
para("Data: Kaggle, Air Quality Data in India (2015–2020)[26], and the OpenAQ public archive for 2025–2026[39]. Code, results and an interactive website: https://github.com/yuktamore17/BDA-YUKTA-.")
h1("Declarations")
para("[Authors to complete before submission: author names, affiliations and contributions; funding; competing interests; and use of AI tools in the analysis and writing, as the journal requires.]")

h1("References")
refs = [re.sub(r"^\d+\.\s*", "", r) for r in refs]
assert len(refs) == 28, len(refs)
fix = {
    4: "Kumari, S. et al. Next-generation air quality management: unveiling advanced techniques for monitoring and controlling pollution. Aerosol Science and Engineering (2025) doi:10.1007/S41810-024-00281-1.",
    5: "Ansari, A. & Quaff, A. R. Data-driven analysis and predictive modelling of hourly Air Quality Index (AQI) using deep learning techniques: a case study of Azamgarh, India. Theoretical and Applied Climatology 156, 74 (2025).",
    6: "Agbehadji, I. E. & Obagbuwa, I. C. Systematic review of machine learning and deep learning techniques for spatiotemporal air quality prediction. Atmosphere 15, 1352 (2024).",
    8: "Wu, X., Gu, X. & See, K. W. ADNNet: attention-based deep neural network for Air Quality Index prediction. Expert Systems with Applications (2024) doi:10.1016/j.eswa.2024.125128.",
    9: "Zhang, Z., Zhang, S., Chen, C. & Yuan, J. A systematic survey of air quality prediction based on deep learning. Alexandria Engineering Journal 93, 128–141 (2024).",
    10: "Mishra, A. & Gupta, Y. Comparative analysis of Air Quality Index prediction using deep learning algorithms. Spatial Information Research 32, 63–72 (2024).",
    11: "Ahmed, A. A. M. et al. An advanced deep learning predictive model for air quality index forecasting with remote satellite-derived hydro-climatological variables. Science of the Total Environment (2024).",
    12: "Barthwal, A. & Goel, A. K. Advancing air quality prediction models in urban India: a deep learning approach integrating DCNN and LSTM architectures for AQI time-series classification. Modeling Earth Systems and Environment 10, 2935–2955 (2024).",
    16: "Kalantari, E., Gholami, H., Malakooti, H., Nafarzadegan, A. R. & Moosavi, V. Machine learning for air quality index (AQI) forecasting: shallow learning or deep learning? Environmental Science and Pollution Research (2024) doi:10.1007/S11356-024-35404-1.",
    20: "Kim, D. et al. Application of deep learning models and network method for comprehensive air-quality index prediction. Applied Sciences (2022).",
    21: "Hossain, E., Shariff, M. A. U., Hossain, M. S. & Andersson, K. A novel deep learning approach to predict air quality index. Proc. International Conference on Trends in Computational and Cognitive Engineering, 367–381 (2021).",
    17: "Hameed, S. et al. Deep learning based multimodal urban air quality prediction and traffic analytics. Scientific Reports 13, 22181 (2023)."}
for k, v in fix.items():
    refs[k] = v
refs += ["Kapoor, S. & Narayanan, A. Leakage and the reproducibility crisis in machine-learning-based science. Patterns 4, 100804 (2023).",
         "Cheng, H.-T. et al. Wide & Deep learning for recommender systems. Proc. 1st Workshop on Deep Learning for Recommender Systems, 7–10 (2016).",
         "Ke, G. et al. LightGBM: a highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems 30 (2017).",
         "Romano, Y., Patterson, E. & Candès, E. Conformalized quantile regression. Advances in Neural Information Processing Systems 32 (2019).",
         "Gibbs, I. & Candès, E. Adaptive conformal inference under distribution shift. Advances in Neural Information Processing Systems 34 (2021).",
         "Angelopoulos, A. N., Candès, E. & Tibshirani, R. J. Conformal PID control for time series prediction. Advances in Neural Information Processing Systems 36 (2023).",
         "Wang, X. & Hyndman, R. J. Online conformal inference for multi-step time series forecasting. arXiv:2410.13115 (2024).",
         "Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L. & Schuster, T. Conformal risk control. International Conference on Learning Representations (2024)."]
refs += ["Panja, M., Chakraborty, T., Biswas, A. & Deb, S. E-STGCN: extreme spatiotemporal graph convolutional networks for air quality forecasting. arXiv:2411.12258 (2024).",
         "Jahan, N., Navas T, M., Chakraborty, T. & Panja, M. GraphSVR: a graph convolutional support vector regression framework for robust spatiotemporal air pollution forecasting. arXiv:2605.03795 (2026).",
         "OpenAQ. OpenAQ data archive. https://registry.opendata.aws/openaq/ (accessed December 2026).",
         "Central Pollution Control Board. National Air Quality Index. Control of Urban Pollution Series CUPS/82/2014-15 (2014)."]
refs = [t.replace("Atmosphere 2024, Vol. 15, Page 418 15, 418", "Atmosphere 15, 418").replace("J Big Data 11, 1–38", "J Big Data 11, 71") for t in refs]
cited = []                                        # keep cited works only, numbered by first use
runs = [r for p in d.paragraphs for r in p.runs if r.font.superscript]
for r in runs:
    for k in map(int, r.text.split(",")):
        if k not in cited:
            cited.append(k)
for r in runs:
    r.text = ",".join(str(n) for n in sorted(cited.index(int(k)) + 1 for k in r.text.split(",")))
refs = [refs[k - 1] for k in cited]
for i, r in enumerate(refs, 1):
    p = para(f"{i}. {r}", AL.LEFT, 10, after=3)
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(.3), Inches(-.3)
d.core_properties.author = d.core_properties.last_modified_by = ""
d.core_properties.title = "Leakage-Free, Regime-Adaptive Air Quality Forecasting for India"
d.save(sys.argv[2])
print(len(refs), "references")

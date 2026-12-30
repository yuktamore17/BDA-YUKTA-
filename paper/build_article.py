"""Build the article as a plain one-column Word file. Results are read from results/; only descriptions of the data and the plan are typed in.

    python paper/build_article.py paper/Leakage_Aware_AQI_Article.docx

Details, ablations and secondary analyses are in the supplement (build_paper.py ... supplement).
"""
import json
import sys
from pathlib import Path

import pandas as pd

from article_kit import AL, Article

R = Path("results")
csv = lambda n: pd.read_csv(R / f"{n}.csv")
js = lambda n: json.loads((R / f"{n}.json").read_text())
ALL, SIX, OWN, WK = "All", "6m", "own", "weekly"
T = {k: csv(f"pub_{k}").set_index(["model", "map"]) for k in ("main", "windows", "final")}
D = {k: csv(f"pub_{k}_differences").set_index(["A", "A map", "B", "B map"]).sort_index() for k in ("main", "windows", "final")}
HZ, HD = csv("pub_horizons").set_index(["horizon", "model", "map"]), csv("pub_horizons_differences").set_index(["horizon", "A", "A map", "B", "B map"]).sort_index()
RB, RG, MP, WN = csv("pub_main_robustness").set_index(["by", "group", "map"]).sort_index(), csv("pub_regions").set_index(["region", "map"]), csv("pub_maps").set_index(["model", "weeks", "every"]), csv("pub_warnings").set_index(["model", "goal", "two in a row"])
CT = {k: csv(f"pub_{k}_computed_truth").set_index(["model", "map"]) for k in ("main", "final")}
FP, IC, IK = csv("final_by_part"), csv("interval_checks").set_index(["period", "horizon", "method"]), csv("interval_checks_category").set_index(["period", "horizon", "method", "category"]).sort_index()
IP, LK, PT = csv("interval_published_h24").set_index("method"), csv("leakage_audit").set_index(["model", "bucket_input", "split"]), csv("summary_point").set_index(["horizon", "model"])
DF, AR, CH, BA, RA, RP = js("definition_all"), js("archive_checks"), js("aqi_checks"), csv("cleaning_before_after"), csv("radius_sensitivity").set_index("radius_km"), csv("replay").set_index("scenario")
WI, LC = csv("winter_h24").set_index(["limit", "model", "map"]), csv("leakage_checks")
COST = pd.DataFrame([json.loads(x) for f in sorted(R.glob("train_log_*.jsonl")) for x in f.read_text().splitlines()])

AT, AD, AW = csv("anchor_tests"), csv("anchor_dev_h24_differences"), csv("anchor_windows")
AN = {k: csv(f"anchor_{k}").set_index(["model", "map"]) for k in ("winter_h24", "winter_h72", "final", "dev_h24")}
AQ = {h: csv(f"anchor_dev_quarters_h{h}") for h in (6, 24, 72)}
neg = lambda s: s.replace("-", "−")
b = lambda v: f"{v:.4f}"
pc = lambda v, n=0: f"{100 * v:.{n}f}%"
ci = lambda r, n=4: neg(f"{r['diff']:+.{n}f} ({r['low95']:+.{n}f} to {r['high95']:+.{n}f})")
span = lambda r, k, n=3: f"{r[k]:.{n}f} ({r[k + '_low']:.{n}f}–{r[k + '_high']:.{n}f})"
m, w, f = T["main"], T["windows"], T["final"]
dm, dw, df = D["main"], D["windows"], D["final"]
H = [df.loc[(ALL, WK, SIX, WK)], df.loc[(ALL, WK, "Logistic", WK)], df.loc[(ALL, WK, ALL, OWN)]]
won = [h["diff"] < 0 and h["high95"] < 0 and h["p_holm"] < .05 for h in H]
millions = lambda n: f"{n / 1e6:.2f} million"
fs = FP.drop_duplicates("group").set_index("group")
TITLE = "Leakage-Aware Probabilistic Air Quality Forecasting under Seasonal and Target-Definition Shifts: A Multi-Year Study of Indian Monitoring Stations"

a = Article(__file__)
a.para(TITLE, AL.CENTER, 16, bold=True, after=10)
a.para("[First Author]ᵃ, [Second Author]ᵃ, and [Third Author]ᵇ", AL.CENTER, 11, after=4)
a.para("ᵃ [Department, institution, city, country]", AL.CENTER, 10, after=0)
a.para("ᵇ [Department, institution, city, country]", AL.CENTER, 10, after=0)
a.para("Corresponding author: [name and e-mail address]", AL.CENTER, 10, after=12)

a.para("Abstract", AL.LEFT, 11, bold=True, after=2)
a.para(f"Warnings of dangerous air need probabilities that can be trusted in the next season and for the index that people actually see. Many forecasting studies of the Indian Air Quality Index (AQI) report high accuracy that depends on information not available when a forecast is made. "
       f"We rebuild the task under strict rules on what is known when, and study the risk that the hourly AQI published by the Central Pollution Control Board exceeds 300 one day ahead. Models were developed on {millions(m.hours.iloc[0])} forecasts from 2020 to 2024. The final procedure was then fixed in a public plan and tested on "
       f"{millions(f.hours.iloc[0])} forecasts from 2025 and 2026 that no model had been trained or scored on. "
       f"Removing one leaked input lowers R² from {LK.loc[('Hybrid', True, 'random'), 'R2']:.2f} to {LK.loc[('Hybrid', False, 'chronological'), 'R2']:.2f}. With equal sample size and stations, six months of training data give a Brier score of {b(w.loc[(SIX, OWN), 'brier'])} and twelve months {b(w.loc[('12m', OWN), 'brier'])}; twelve months that end a year earlier do as well as the latest twelve. "
       f"The AQI computed by the written rule exceeds 300 in {pc(DF['above 300, computed over published'] - 1)} more hours than the published AQI, and a model trained on it overstates the published risk. In the final test, training on all years beat training on the latest six months by {pc(-H[0]['relative'])} and logistic regression by {pc(-H[1]['relative'])}. "
       f"Weekly recalibration, which our earlier work recommended, did not improve such a model; it only repairs models trained on too few seasons or on the wrong target. For models that lack a season we add a season-anchored correction that needs no retraining, only last year's counts of high hours. In planned tests it lowered the Brier score of such a model by {pc(-AT.relative[0])} at 24 h and {pc(-AT.relative[1])} at 72 h in a winter it had not seen, and changed nothing measurable where risk was not understated. False alarms remain frequent, so the forecasts suit low-cost advice rather than automatic restrictions.", indent=False, after=6)
a.para("Keywords", AL.LEFT, 11, bold=True, after=2)
a.para("Air quality index, data leakage, distribution shift, early warning, probability calibration, probabilistic forecasting", indent=False, after=6)

a.h1("Introduction")
a.para("Air pollution is one of the most serious risks to urban health in India. A reliable forecast of the Air Quality Index (AQI) lets people and authorities act before exposure happens. Recurrent networks[1], spatio-temporal attention[2], graph convolution[3] and optimised hybrids[4] have been proposed for this task, and reported accuracy is often very high.")
a.para("Three things can break the link between such scores and practice. The first is leakage: an input carries information that does not exist when the forecast is made. It has been documented in many fields that use machine learning[29]. An earlier version of this work had this problem, because it used the AQI category as an input and split hours at random. "
       "The second is a change of season between training and use. High pollution in India is concentrated in a few months, so a model trained on the most recent data may never have seen the conditions it is asked about. The third is the definition of the target. The hourly AQI that the Central Pollution Control Board (CPCB) publishes is not the value that its written rule gives[40], so a study that computes the AQI itself forecasts a different quantity from the one people see.")
a.para("We ask three questions:")
a.items([
    "**RQ1. Leakage.** How much skill is left when no step, from sensor cleaning to calibration, uses information from the future?",
    "**RQ2. Shift.** Which matters more for the risk of high pollution: recent training data or training data that cover all seasons? And what changes when the target is the published AQI instead of the computed one?",
    "**RQ3. Use.** Are the resulting probabilities and intervals reliable enough for warnings, and at what cost in false alarms?"])
a.para("The contribution is methodological and empirical. We do not propose a new network; simple combinations did as well as complex ones. The contributions are:")
a.items([
    "a leakage-aware protocol with automated checks of cleaning, features, outcomes, splits and calibration, each shown to catch a planted leak;",
    "a controlled experiment that separates the seasonal coverage of training data from their age, amount, stations and share of high hours;",
    "a measurement of the difference between the published and the computed AQI over nine years, and of its effect on forecast probabilities;",
    "a season-anchored correction for models that have not seen the coming season, which extends a known base-rate correction[49], with its limits tested;",
    "a final test of a frozen procedure, with hypotheses published before training, on station-hours that no model had used."])
a.para("*Terms.* The *published AQI* is CPCB's hourly value. The *computed AQI* follows the written rule from concentrations. *High pollution* is an AQI above 300, which joins the categories Very Poor (301–400) and Severe (above 400). Unless stated, the outcome is the published AQI.")

a.h1("Related work")
a.para("**AQI forecasting.** Hybrid recurrent and convolutional networks have been applied to Delhi[1], other Indian cities[13], Bangladesh[22], and with satellite variables[12]. Other work uses attention[9] or quantum-inspired optimisation[4]. For hourly data in Azamgarh a feed-forward network was the most accurate of six deep models[6]. Reviews name inconsistent datasets and limited explainability as open problems[7,10]. Most of these studies report average error; few ask whether a stated risk is right.")
a.para("**Probabilities and intervals.** The Brier score[42] is a proper score for the probability of an event and avoids the trap of judging forecasts only on hours that turned out extreme[41]. Isotonic regression maps scores to probabilities[43] but assumes that the calibration data resemble the period of use. When only the base rate changes, a probability can be corrected directly[49]. Conformalised quantile regression gives intervals with coverage under exchangeability[32]; "
       "online versions follow the observed error instead[33,34], also with delayed outcomes[35]. Conformal intervals have been used for pollutants in India[37,38].")
a.para("**Leakage and shift.** Kapoor and Narayanan[29] classify leakage across sciences. We apply that view to the whole chain of an operational forecast, including the cleaning of sensors and the delay with which outcomes arrive, and combine it with a test across seasons, years, stations and definitions of the target.")

a.h1("Data and target")
a.h2("Sources and their roles")
a.para("@T<data> lists the data. The CPCB archive comes from a public copy[56]; OpenAQ[39] and Kaggle[26] supply the data of earlier experiments, and the Global Forecast System supplies weather forecasts[46] for some of them. Each source and period has a stated role. Everything on periods that had been scored before is exploratory, and only the planned tests are confirmatory.")
a.table("data", "Data and role of each period. Forecast counts are for 24 h.", ["Data", "Period", "Stations", "Forecasts", "Role"],
        [["Kaggle, 12 pollutants", "2015 – Jun 2020", "110", "2.0 million", "Leakage audit, intervals (S)"],
         ["CPCB archive", "Jul 2020 – Dec 2024", "558", millions(m.hours.iloc[0]), "Development, exploratory"],
         ["OpenAQ and weather forecasts", "Feb 2025 – Dec 2026", "215", "0.68 million", "Earlier planned tests (S)"],
         ["CPCB archive, unused station-hours", "Jan 2025 – Nov 2026", f"{585}", millions(f.hours.iloc[0]), "**Final test, confirmatory**"]],
        [2.1, 1.4, .7, 1.0, 1.7], "S: details in the supplement. The CPCB archive also supplies training data from January 2018 on. Forecasts are issued every three hours.")
a.para(f"Forecasts from the CPCB archive are issued every third hour. This leaves the share of high hours unchanged ({pc(AR['three-hour sampling']['share of hours above 300, every hour'], 2)} against {pc(AR['three-hour sampling']['share, every third hour'], 2)} in a sample of {AR['clock']['stations']} stations), but it misses short episodes: {AR['three-hour sampling']['of these shorter than 3 h']} of {AR['three-hour sampling']['runs above 300, every hour']} runs above 300 last less than three hours. Episode counts therefore refer to longer events.")
a.h2("Published and computed AQI")
de = CH["definitions"]
a.para(f"We computed the AQI by the written rule[40]: 24 h means (8 h for CO and O₃), then the sub-index of each pollutant, then the largest. On {DF['capped at 500']['hours'] / 1e6:.1f} million matched station-hours at {DF['stations']} stations, 2018–2026, the two values are close on average (mean absolute difference {DF['capped at 500']['MAE']:.1f}) and fall in the same category in {pc(DF['category']['agree'])} of hours (Cohen's κ {DF['category']['kappa']:.2f}). Near the limit that matters they differ (@T<definition>): "
       f"the computed AQI is above 300 in {pc(DF['above 300, computed over published'] - 1)} more hours, and in every year from {min(DF['computed over published, by year'].values()):.2f} to {max(DF['computed over published, by year'].values()):.2f} times as many.")
C = pd.read_csv(R / "aqi_agreement_matrix_all.csv", index_col=0)
cats = list(C.index)
a.table("definition", "Published against computed AQI on the same station-hours, 2018–2026 (% of each published category).", ["Published", *cats, "Hours"],
        [[c, *[f"{100 * C.loc[c, k] / C.loc[c].sum():.1f}" for k in cats], f"{C.loc[c].sum():,}"] for c in cats], [1.1, .7, 1, .9, .7, .9, .8, 1], "Columns give the category of the computed AQI.")
a.para(f"The reason is the order of averaging. If each hourly reading is turned into a sub-index first and the sub-indices are averaged, the published value is reproduced with a mean absolute difference of {de['index']['capped at 500']['MAE']:.1f}, against {de['concentration']['capped at 500']['MAE']:.1f} for the written rule, on {de['index']['capped at 500']['hours'] / 1e6:.1f} million hours of 2025–2026. We infer this from the numbers; we have not found an official statement of the hourly procedure. "
       "The published value is the one that people and officials act on, so it is our main outcome. The computed AQI is secondary. It was the main outcome of our earlier planned tests, which stay as they were in the supplement.")
a.h2("Clock, units and corrections")
al = AR["alignment"]
shift = {int(k): v for k, v in AR["clock"]["MAE by shift of the published value (hours)"].items()}
a.para(f"Three checks support the use of the archive. *Clock:* the published AQI fits the AQI rebuilt from readings best without any shift (mean absolute difference {shift[0]:.1f}; {shift[-1]:.1f} and {shift[1]:.1f} with one hour either way), so readings and index share one clock. *Units:* gas concentrations agree between OpenAQ and the archive once a wrong label is ignored (supplement). "
       f"*Alignment:* an earlier check reported that a share of 0.001 of outcomes in the 2020–2024 data differed from the AQI 24 h later. The exact count is {al['differ']:,} of {al['with the later hour in the table']:,}, of which {al['differ, test quarters']:,} are in the test quarters. All {al['equal to the fully cleaned AQI 24 h later']:,} equal the AQI of the same station exactly 24 h later once the same cleaning is applied to both; there are no duplicate hours. The difference came from the check, which compared outcomes with inputs that are cleaned more cautiously (Section 4.1).")
a.para("Two gaps cannot be closed with archived data. The archive holds neither the time at which a reading was first published nor its first value, so later corrections by CPCB may be included. Our claims are therefore limited to forecasts from archived readings; the effect of late and missing readings is simulated in Section 5.6. Values up to 3,133 occur only in the Kaggle file. The published AQI in the archive never exceeds 500.")

a.h1("Methods")
a.h2("Information rule and automated checks")
a.para("Let F(t) be everything published by hour t. A forecast issued at t for t + h may use only F(t), and so may every step behind it. The risk forecast is")
a.eq("p(t) = P( y(t+h) > 300 | F(t) )")
a.para("Training rows count only if their outcome is known before the test period starts. The least obvious case is cleaning. A sensor that repeats one value for 24 h is treated as stuck, but this is known only at the 24th repeat. Inputs therefore keep the first 23 repeats, while outcomes drop the whole run. Our earlier 2025–2026 experiments had dropped the whole run from inputs too. All of them were run again with the causal rule for this version (Section 5.1).")
a.para("Eleven automated checks cover cleaning, features, outcomes, splits and calibration. For example, readings after a random hour are replaced by noise and no earlier input may change. Each check is repeated with a planted leak that it must catch. @F<framework> shows the chain.")
a.figure("framework", "framework.png", "The forecasting chain. Inputs above the check must be known at the forecast time t. Outcomes return after h hours and may update margins and maps only then. The point forecast, regional and weather inputs belong to the earlier tests in the supplement.", 3.5)
a.h2("Risk models and baselines")
a.para("The main model is a LightGBM classifier[31]. Its 49 inputs are the seven pollutants, the computed and published AQI, their lags up to 168 h, rolling means, deviations and trends, and the calendar of the target hour. At the start of each quarter it is trained on outcomes known by then. *All years* draws up to 500,000 rows from everything since January 2018; *latest six months* draws up to 250,000, because less is available. The two therefore differ in size as well as in seasons; the windows experiment in Section 4.5 removes that difference. Every fifth calendar week is held out for early stopping, the same weeks for every model.")
a.para("Four simple forecasts use the same rows: the frequency of high hours by station and season (climatology); the current published AQI turned into a probability by isotonic regression (persistence); logistic regression on the AQI history and calendar; and an additive logistic model with splines on the same inputs. All classifiers share one fixed setting (learning rate 0.05, 63 leaves, at most 800 trees, early stopping after 50) that was chosen in earlier work and not tuned here. The two main models use three seeds. "
       f"One fit takes {COST[COST.model.str.startswith('All|')].seconds.median():.0f} s on two processor cores. Tuned XGBoost and CatBoost, transformers, a temporal convolutional network and DLinear are compared in the supplement on earlier periods; DLinear there was changed after its test scores were seen, so that comparison is exploratory.")
a.h2("Recalibration and season anchoring")
a.para("A model's *own* probability is its raw output. The *weekly map* is an isotonic regression refitted every seven days on the forecasts of the last eight weeks whose outcomes have arrived; until eight weeks have passed, the held-out training weeks fill the gap. The same map is applied to the baselines. The supplement also holds the earlier fixed map.")
a.para("The weekly map needs outcomes of the season it corrects, so it is late when a season begins. The *season-anchored correction* uses last year instead. If only the event rate changes between training and use, Bayes' rule shifts the log-odds of a forecast by the difference of the two rates' log-odds[49]. We apply a part of that shift, only upwards, and only for a season that training did not cover:")
a.eq("logit p′ = logit p + s · (1 − c) · max( 0, logit r₁ − logit r₀ )")
a.para("Here r₀ is the share of high hours in the region during the training window, and r₁ the share in the same region within 15 days of the same date one year earlier. The coverage c is the share of those dates of the year that lie in the training window; a model trained on a whole year has c = 1 and is left alone. The correction needs counts of past high hours, not old sensor data. The full shift (s = 1) would count the season twice, because recent readings already carry part of it. The strength s was therefore set on 2020–2024: 0.2 at 6 h, 0.3 at 24 h and 0.6 at 72 h. "
       "We compare it with an established method that estimates the new rate from recent forecasts by expectation-maximisation[49].")
a.h2("Prediction intervals")
a.para("Intervals start from the 5% and 95% quantiles l and u of a quantile model[32]. The score s = max(l − y, y − u) says how far an outcome falls outside them. Each AQI category r at the time of issue has a margin q(r), and the interval is [l − q(r), u + q(r)]. After each hour whose outcomes have arrived the margin moves by")
a.eq("q(r) ← q(r) + η · ( m(r) − α ),   α = 0.10")
a.para("where m(r) is the share of forecasts in category r that missed. This is quantile tracking[34] with one margin per category and delayed feedback. Three properties need care. *Bounds:* if y, l and u are bounded, so is s, with largest value S. A margin above S never misses and can only fall; a margin below −(u − l)/2 gives an empty interval, always misses, and can only rise. With feedback h hours late the margin can overshoot by at most η(h + 1). Hence q(r) stays bounded and the average miss rate over the hours with feedback tends to α. "
       "*No feedback:* a category that does not occur keeps its last margin, and nothing is claimed for it meanwhile. *Clipping:* the lower limit is cut at zero, which cannot change a hit or miss because y ≥ 0. The result is a long-run average over hours in a category. It is not a finite-sample guarantee, and not a statement about single hours or stations.")
a.h2("Experiments")
a.para("**Development, 2020–2024 (exploratory).** Eighteen quarters. The central experiment compares training windows of 3, 6, 9, 12 and 24 months and a window of 12 months that ends a year earlier. All six have the same number of rows from the same stations, the same inputs and the same settings. In a second version, rows are weighted so that every window also has the same share of high hours. Other experiments change one thing at a time: the outcome used in training, the horizon (6 h, 72 h), the map, and the region, which is left out of training entirely.")
a.para(f"**Final test, 2025–2026 (confirmatory).** The plan was pushed to the public repository on 29 December 2026, before any model on the published AQI was trained. It fixes the procedure (all years, weekly map, 24 h, three seeds) and three hypotheses on the Brier score: (H1) it beats the same classifier trained on the latest six months; (H2) it beats logistic regression; (H3) the weekly map improves on the model's own probability. The test uses only station-hours that no model of this project had been trained or scored on: all stations until 18 February 2025, and afterwards the "
       f"{int(fs.stations.min())} stations outside the 215 used before. The 215 were identified by name and by their readings, because 24 of them have different names in the two sources. This is not a fully independent sample. The months had been used at other stations, and stations near each other are correlated.")
a.para("**Tests of the season-anchored correction (confirmatory).** The method, its settings and three comparisons with the uncorrected model were pushed to the repository on 30 December 2026, before the correction was applied to any forecast from 2025 or 2026: a classifier trained on February to July 2025 and used from October 2025 to March 2026, at 24 h and at 72 h (computed AQI; supplement), and the six-month model in the final test at 24 h. The uncorrected scores were known by then, and so was the fact that the winter model states too little risk.")
a.h2("Scores and statistics")
a.para("Probabilities are judged by the Brier score, the mean of (p − E)², where E is 1 for a high hour. It splits into reliability, resolution and uncertainty[50]. Skill is one minus the score divided by that of the constant event rate. We add the area under the precision–recall curve (PR-AUC) and the expected calibration error (ECE, 20 bins). All comparisons are paired on the same station-hours. "
       "Forecasts of one week share weather, and stations of one city share air, so millions of rows are far fewer independent observations. Every interval resamples whole weeks and whole cities together, 1,000 times. In each set of three planned tests the p-values are adjusted by Holm's method[52]. Results of the development period are described with intervals and not as tests. A warning is an alert for an hour that is not yet above 300 when the forecast is issued.")

a.h1("Results")
a.h2("Skill without leakage (RQ1)")
lk = lambda inp, s, c="R2": LK.loc[("Hybrid", inp, s), c]
a.para(f"With the AQI category as input and random rows, the rebuilt original model reaches R² {lk(True, 'random'):.2f}. A lookup table that knows only the category and no sensor reading reaches {LK.loc[('Bucket lookup table (no sensors)', True, 'random'), 'R2']:.2f}, which shows where that score came from. Without the category R² is {lk(False, 'random'):.2f} on random rows and {lk(False, 'chronological'):.2f} on later dates. "
       f"On a full test year (July 2019 to June 2020), a leakage-free average of two models lowers the 24 h mean absolute error by {pc(PT.loc[(24, 'Equal average'), 'skill_vs_persistence'])} against persistence, and learned combinations add nothing to the plain average (supplement).")
ba, CC = BA.set_index("quantity"), js("cleaning_comparisons")
W1 = "Winter 2025–2026: hybrid, map fixed in autumn"
a.para(f"@T<cleaning> shows the effect of causal cleaning in all 2025–2026 experiments. It changed {int(ba.loc['Input AQI values changed', 'after']):,} of {ba.loc['Input rows', 'after'] / 1e6:.2f} million input AQI values and no outcome. Of {CC['scores']} Brier scores at 24 h and 72 h, {CC['scores within 0.002']} move by less than 0.002. The largest change, from {b(ba.loc[W1, 'before'])} to {b(ba.loc[W1, 'after'])}, is in a map that was fitted once on August and September, when high hours are almost absent. Such a map rests on a handful of events, so any retraining can shift it. The conclusions of the planned tests stand: in winter the model trained on February to July 2025 still loses, and a fixed map is still worse than a weekly one. Of {CC['comparisons']} comparisons with the hybrid, {len(CC['changed'])} intervals close to zero changed sides. All eleven leakage checks now pass, and each catches its planted leak.")
sc = BA[BA["kind"].isin(["score", "error"])]
a.table("cleaning", "Earlier 2025–2026 results with look-ahead cleaning (before) and causal cleaning (after), 24 h.", ["Result", "Measure", "Before", "After"],
        [[x.quantity, "Brier score" if x.kind == "score" else "MAE", (b if x.kind == "score" else lambda v: f"{v:.2f}")(x.before), (b if x.kind == "score" else lambda v: f"{v:.2f}")(x.after)] for x in sc.itertuples()], [4, 1.1, .9, .9], "Networks were trained again as well, so changes also reflect training noise.")

a.h2("Final test of the frozen procedure")
yes = lambda i: "confirmed" if won[i] else "not confirmed"
a.para(f"@T<final> gives the final test. H1 is {yes(0)}: training on all years lowers the Brier score by {pc(-H[0]['relative'])} against the latest six months. H2 is {yes(1)}: the gain over logistic regression is {pc(-H[1]['relative'])}. H3 is {yes(2)}: the weekly map does not improve the procedure ({ci(H[2])}). The differences are small in absolute terms because high hours are rare at the unused stations, many of which are in smaller cities. A model trained once, on data to December 2024, and never retrained does as well as the one retrained every quarter ({ci(df.loc[("Frozen Dec 2024", OWN, ALL, WK)])}).")
F_ = [(ALL, WK, "All years, weekly map (procedure)"), (ALL, OWN, "All years, own probability"), (SIX, WK, "Latest six months, weekly map"), (SIX, OWN, "Latest six months, own probability"), ("All, computed", OWN, "All years, trained on computed AQI, own"), ("Frozen Dec 2024", OWN, "All years to Dec 2024, never retrained, own"),
      ("Logistic", WK, "Logistic regression, weekly map"), ("Additive", WK, "Additive model, weekly map"), ("Persistence", WK, "Persistence, weekly map"), ("Climatology", WK, "Climatology, weekly map")]
score_rows = lambda t, L: [[lab, span(t.loc[(x, y)], "brier", 4), f"{t.loc[(x, y), 'skill']:.2f}", span(t.loc[(x, y)], "ap", 2), span(t.loc[(x, y)], "ece")] for x, y, lab in L]
a.table("final", f"Final test: published AQI above 300 at 24 h, January 2025 to November 2026, {f.hours.iloc[0]:,} forecasts, event rate {pc(f.event_rate.iloc[0], 1)}.", ["Forecast", "Brier score", "Skill", "PR-AUC", "ECE"], score_rows(f, F_), [2.7, 1.8, .5, 1.3, 1.6],
        "Brackets hold 95% intervals from resampling weeks and cities. **Planned comparisons** (difference in Brier score; Holm-adjusted p): " + "; ".join(f"H{i + 1} {ci(h)}, p {'≤ 0.003' if h['p_holm'] <= .003 else '= ' + format(h['p_holm'], '.3f')}" for i, h in enumerate(H)) + ".")
parts = [FP[(FP["group"] == g) & (FP["A"] == ALL) & (FP["A map"] == WK) & (FP["B"] == SIX) & (FP["B map"] == WK)].iloc[0] for g in fs.index]
a.para("Both parts of the test point the same way for H1, but only the second is clear alone: " + "; ".join(f"{ci(r)} for {g[0].lower() + g[1:]}" for g, r in zip(fs.index, parts)) + f". @F<final> shows how the two training windows differ. The model trained on the latest six months finds fewer high hours at the same precision over most of the range. The one trained on computed values states {f.loc[("All, computed", OWN), "mean_prob"] / f.event_rate.iloc[0]:.1f} times the observed risk on average.")
a.figure("final", "article_final.png", "Final test. (a) Weekly share of station-hours above 300 and mean stated risk. (b) Stated probability against observed share. (c) Precision against the share of high hours found, weekly map.")

a.h2("Seasonal coverage against recency (RQ2)")
q = lambda n, k=OWN, r="": w.loc[(n + r, k), "brier"]
dd = lambda x, y, k=OWN, r="": dw.loc[(x + r, k, y + r, k)]
same = -dd("12m", SIX, r=", same rate")["diff"] / -dd("12m", SIX)["diff"]
a.para(f"@F<coverage>a compares training windows of equal size. Own-probability scores fall from {b(q('3m'))} with three months to {b(q(SIX))} with six, {b(q('9m'))} with nine, {b(q('12m'))} with twelve and {b(q('24m'))} with twenty-four. Twelve months that end a year earlier score {b(q('12m, a year older'))}, no different from the latest twelve ({ci(dd('12m', '12m, a year older'))}). A year of age costs nothing measurable; a missing season costs a lot. "
       f"When every window is also given the same share of high hours, the gap between six and twelve months shrinks to {pc(same)} of its size but stays clear ({ci(dd('12m', SIX, r=', same rate'))}). So about half of the penalty for a short window is a wrong base rate, and the rest is conditions that the model has not seen. The weekly map removes part of the penalty as well ({ci(dd('12m', SIX, WK))}).")
a.figure("coverage", "article_coverage.png", "Development period, published AQI above 300 at 24 h. (a) Training windows of equal size from the same stations. (b) All years against the latest six months by quarter and (c) with one year left out, own probability. Bars are 95% intervals from resampling weeks and cities.")
rb = lambda by, g, k=OWN: RB.loc[(by, g, k)]
yrs = [str(y) for y in range(2020, 2025)]
two = sum(rb("quarter", x)["share of gain"] for x in ("2020Q4", "2021Q4"))
q4 = sum(rb("quarter", f"{y}Q4")["share of gain"] for y in yrs)
a.para(f"In our earlier analysis two autumn quarters supplied 82% of a similar gain. With the published AQI and all years of training they still supply {pc(two)} for the own probability, and the five October–December quarters together {pc(q4)} (@F<coverage>b). These are the quarters in which a six-month window holds the monsoon and almost no high hours, so the concentration is what a lack of seasonal coverage predicts. It is not carried by one year. "
       f"@T<years> shows a gain in every year, and the interval excludes zero whichever year is left out (@F<coverage>c). With the four seasons weighted equally the difference is {ci(rb('seasons weighted equally', 'all'))}.")
a.table("years", "All years against the latest six months by year, development period. Brier score at 24 h.", ["Year", "Event rate", "All years, own", "Six months, own", "Difference, own", "Difference, weekly map"],
        [[y + (" (Jul–Dec)" if y == "2020" else ""), pc(rb("year", y)["event_rate"], 1), b(rb("year", y)["All"]), b(rb("year", y)["6m"]), ci(rb("year", y)), ci(rb("year", y, WK))] for y in yrs], [1.1, .7, .8, .9, 1.9, 1.9], "Brackets hold 95% intervals from resampling weeks and cities.")

a.para("@F<calendar> shows the same result week by week. The six-month model states too little risk in every October to December, by up to 37 percentage points in autumn 2020. The errors of the all-years model are small and follow no season.")
a.figure("calendar", "article_calendar.png", "Calendar of the development period, 24 h, own probability, by week of the forecast. (a) Observed share of station-hours above 300. (b, c) Mean stated risk minus observed share. Orange: too little risk is stated.")

a.h2("Published against computed target (RQ2)")
ct = CT["main"]
a.para(f"@T<target> scores the same forecasts against both definitions. Each model is best on the definition it was trained on. Used for the published AQI, the model trained on computed values states a mean risk of {pc(m.loc[('All, computed', OWN), 'mean_prob'], 1)} when {pc(m.event_rate.iloc[0], 1)} of hours are high, and its Brier score is {pc(m.loc[('All, computed', OWN), 'brier'] / m.loc[(ALL, OWN), 'brier'] - 1)} worse than that of the model trained on published values. It ranks hours almost as well (PR-AUC {m.loc[('All, computed', OWN), 'ap']:.2f} against {m.loc[(ALL, OWN), 'ap']:.2f}), "
       f"so a weekly map on published outcomes repairs most of the damage, to {b(m.loc[('All, computed', WK), 'brier'])}. Training on the right target remains better ({ci(dm.loc[(ALL, WK, 'All, computed', WK)])}).")
a.table("target", "Brier score by the AQI used in training and the AQI used as outcome, development period, 24 h.", ["Trained on", "Probability", "Outcome: published AQI", "Outcome: computed AQI"],
        [[{ALL: "Published AQI", "All, computed": "Computed AQI"}[x], {OWN: "own", WK: "weekly map on published values"}[k] if k == OWN else "weekly map", b(m.loc[(x, k), "brier"]), b(ct.loc[(x, k), "brier"])] for x in (ALL, "All, computed") for k in (OWN, WK)], [1.4, 1.4, 1.6, 1.6], "The weekly map is always fitted on published values, so it fits only the third column.")
mp = MP["brier"]
a.para(f"This changes the role of recalibration. For a model with full seasonal coverage and the right target, the weekly map makes the score slightly worse ({ci(dm.loc[(ALL, WK, ALL, OWN)])}), because eight weeks of outcomes add noise to probabilities that were already right. For the six-month model it helps ({ci(dm.loc[(SIX, WK, SIX, OWN)])}). The choice of map matters less than having the right training data: for the all-years model, windows of 2, 4, 8 and 12 weeks give {b(mp[ALL, 2, 7])}, {b(mp[ALL, 4, 7])}, {b(mp[ALL, 8, 7])} and {b(mp[ALL, 12, 7])}, "
       f"and refitting every day, week or four weeks {b(mp[ALL, 8, 1])}, {b(mp[ALL, 8, 7])} and {b(mp[ALL, 8, 28])}. Two weeks are too few, and a map that is four weeks old is harmful.")

a.h2("Baselines, horizons and new regions")
hz = lambda h, x, k=WK: HZ.loc[(h, x, k)]
a.para(f"@T<general> widens the comparison. At 24 h, simple methods are strong: logistic regression reaches a skill of {m.loc[('Logistic', WK), 'skill']:.2f} and persistence {m.loc[('Persistence', WK), 'skill']:.2f}, against {m.loc[(ALL, WK), 'skill']:.2f} for the classifier. The gain over logistic regression is {pc(-dm.loc[(ALL, WK, 'Logistic', WK), 'relative'])}, so papers that compare only complex models with each other may miss how much a simple one achieves. The advantage of all years over six months holds at 6 h and 72 h as well "
       f"({ci(HD.loc[(6, ALL, WK, SIX, WK)])} and {ci(HD.loc[(72, ALL, WK, SIX, WK)])}). At 72 h, however, the classifier no longer beats logistic regression ({ci(HD.loc[(72, ALL, WK, "Logistic", WK)])}): three days ahead, a linear model of the AQI history does as well. Three seeds change the Brier score of the all-years model by a standard deviation of {m.loc[(ALL, OWN), 'seed_sd']:.5f} and of the six-month model by {m.loc[(SIX, OWN), 'seed_sd']:.4f}, both well below the difference between them.")
G = [(ALL, OWN, "All years, own"), (ALL, WK, "All years, weekly map"), (SIX, OWN, "Six months, own"), (SIX, WK, "Six months, weekly map"), ("Additive", WK, "Additive, weekly map"), ("Logistic", WK, "Logistic, weekly map"), ("Persistence", WK, "Persistence, weekly map"), ("Climatology", WK, "Climatology, weekly map")]
a.table("general", "Brier score (skill) by horizon, development period.", ["Forecast", "6 h", "24 h", "72 h"], [[lab, *[f"{b(r['brier'])} ({r['skill']:.2f})" for r in (hz(6, x, k), m.loc[(x, k)], hz(72, x, k))]] for x, k, lab in G], [2.4, 1.3, 1.3, 1.3])
rg = RG.xs(OWN, level="map").drop("All")
far = rg[rg["low95"] > 0]
a.para(f"Leaving a whole region out of training in 2024 raises the Brier score from {b(RG.loc[('All', OWN), 'included'])} to {b(RG.loc[('All', OWN), 'left out'])} ({ci(RG.loc[('All', OWN)])}). " + (f"The interval excludes zero in {', '.join(far.index[:-1]) + ' and ' + far.index[-1] if len(far) > 1 else far.index[0]}. " if len(far) else "In no single region does the interval exclude zero. ") +
       f"The loss is largest in {rg['diff'].idxmax()} ({ci(rg.loc[rg['diff'].idxmax()])}). Models can thus be moved to regions without data at a modest cost, but the regions themselves are few. In the 2026 tests that use neighbouring stations, the radius that defines a neighbourhood hardly matters: radii from 100 to 500 km give Brier scores from {b(RA.brier.min())} to {b(RA.brier.max())}.")

a.h2("Intervals and warnings (RQ3)")
ig = lambda n: IP.loc[n, "gap"]
one, per = IC.loc[("2019-2020", 24, "Static, pooled")], IC.loc[("2019-2020", 24, "Adaptive, regime")]
lowest = neg("%.0f" % per["lowest margin"])
sev = lambda n: IK.loc[("2019-2020", 24, n, "Severe")]
a.para(f"**Intervals.** On the test year 2019–2020, one static margin covers {pc(one.coverage, 1)} of outcomes overall but only {pc(sev('Static, pooled').coverage)} in the Severe category. One tracked margin per category covers {pc(per.coverage, 1)} overall and between {pc(IK.loc[('2019-2020', 24, 'Adaptive, regime')].coverage.min())} and {pc(IK.loc[('2019-2020', 24, 'Adaptive, regime')].coverage.max())} in every category. The price is width: {sev('Adaptive, regime').width:.0f} AQI points on average in Severe against {IK.loc[('2019-2020', 24, 'Adaptive, regime', 'Good')].width:.0f} in Good. "
       f"Published rules with one margin per category do equally well, so the separate margin matters and not the rule. Margins stayed between {lowest} and {per['highest margin']:.0f}; {pc(per['negative margins'])} of forecasts had a negative one, and no interval crossed. Severe went without feedback for up to {sev('Adaptive, regime')['longest gap without feedback (days)']:.0f} days. By station, {pc(per['stations within 5 points'])} of {int(per.stations)} stations are within five points of 90% at 24 h, "
       f"but only {pc(IC.loc[('2026', 72, 'Retrained, adaptive'), 'stations within 5 points'])} at 72 h in 2026. A user at one station should not read the interval as a local guarantee.")
GO = {k.split(" ")[0]: k for k in WN.index.get_level_values(1).unique()}
wr = lambda x, g, t=False: WN.loc[(x, GO[g], t)]
a.para(f"**Warnings.** @T<warnings> and @F<warnings> use thresholds chosen on the four previous quarters. If a missed high hour counts as much as nine false alarms, as for cheap advice, the model warns of {pc(wr(ALL, 'advisory').detected)} of new high hours and {pc(wr(ALL, 'advisory')['episodes detected'])} of episodes, but {pc(1 - wr(ALL, 'advisory').precision)} of warned hours are false, or {wr(ALL, 'advisory')['false alarm hours per station-week']:.1f} hours per station and week. If both errors count the same, as for a costly restriction, "
       f"only {pc(wr(ALL, 'intervention').detected)} of new high hours pass the threshold, with {pc(wr(ALL, 'intervention').precision)} precision. Asking for two forecasts in a row lowers false alarms per week by {pc(1 - wr(ALL, 'balanced', True)['false alarm hours per station-week'] / wr(ALL, 'balanced')['false alarm hours per station-week'])} at the balanced setting, but it also lowers detection and leaves precision unchanged ({pc(wr(ALL, 'balanced', True).precision)} against {pc(wr(ALL, 'balanced').precision)}). It is no better than a higher threshold.")
a.table("warnings", "Warnings of new hours above 300, 24 h ahead, July 2021 to December 2024. Thresholds come from the four quarters before.", ["Goal and model", "Median threshold", "Hours detected", "Precision", "Episodes detected", "False alarm hours per station-week"],
        [[f"{ {'advisory': 'Low-cost advice', 'balanced': 'Balanced', 'intervention': 'Costly restriction'}[g]}: {lab}", f"{wr(x, g)['median threshold']:.2f}", pc(wr(x, g).detected), pc(wr(x, g).precision), pc(wr(x, g)["episodes detected"]), f"{wr(x, g)['false alarm hours per station-week']:.2f}"] for g in ("advisory", "balanced", "intervention") for x, lab in ((ALL, "all years"), (SIX, "latest six months"), ("Logistic", "logistic"))], [2.6, .9, .9, .8, .9, 1.4],
        "Low-cost advice: a miss counts nine false alarms. Balanced: highest F1. Costly restriction: a miss counts one false alarm. An episode is a run of high hours at a station with gaps of at most 12 h.")
a.figure("warnings", "article_warnings.png", "Warnings of new high hours. (a) Precision against detection by hour. (b) Episodes warned of against false alarms. Hollow marks ask for two forecasts in a row.", 5.6)
late = lambda s: RP.loc[s, "Brier"]
a.para(f"**Live conditions.** We replayed July to December 2026 with late and missing readings and the computed AQI. Readings that arrive 3 h late raise the Brier score from {b(late('Complete and on time'))} to {b(late('Readings 3 h late'))}, and 12 h late to {b(late('Readings 12 h late'))}; losing 30% of station-hours raises it to {b(late('30% of station hours lost'))}. Prompt data matter more than complete data. Issuing one hour's forecasts for 215 stations takes about a second. This is a simulation, not a live trial.")

a.h2("Repairing a model that has not seen the season (RQ2)")
aw = lambda k, n: float((AW[AW.months == n][k] * AW[AW.months == n].hours).sum() / AW[AW.months == n].hours.sum())
ah = lambda h, k: float((AQ[h][k] * AQ[h].hours).sum() / AQ[h].hours.sum())
af = AN["final"]
a.para(f"**Development.** The season-anchored correction lowers the Brier score of the six-month model from {b(AN['dev_h24'].loc[(SIX, OWN), 'brier'])} to {b(AN['dev_h24'].loc[(SIX, 'anchored'), 'brier'])} ({ci(AD.iloc[0])}). It helps where a season is missing and leaves models trained on 12 or 24 months as they are (@F<anchor>a): {b(aw('own', 3))} becomes {b(aw('anchored', 3))} with three months of training and {b(aw('own', 9))} becomes {b(aw('anchored', 9))} with nine. "
       f"The textbook shift, applied in full and in both directions, gives {b(ah(24, 'textbook (s=1, both ways)'))} and expectation-maximisation {b(ah(24, 'label shift (EM)'))}, both worse than no correction. The best strength grows with the horizon (@F<anchor>b), as it should if recent readings carry less of the season further ahead.")
a.para(f"**Planned tests.** In the winter of 2025–2026 the correction lowers the Brier score from {b(AN['winter_h24'].loc[('Classifier', OWN), 'brier'])} to {b(AN['winter_h24'].loc[('Classifier', 'anchored'), 'brier'])} at 24 h ({ci(AT.iloc[0])}) and from {b(AN['winter_h72'].loc[('Classifier', OWN), 'brier'])} to {b(AN['winter_h72'].loc[('Classifier', 'anchored'), 'brier'])} at 72 h ({ci(AT.iloc[1])}); both are confirmed (adjusted p {AT.p_holm[0]:.3f}). The model still states too little risk (@F<anchor>c). "
       f"In the final test the correction is not confirmed ({ci(AT.iloc[2], 5)}; @F<anchor>d). There the six-month model already stated a mean risk of {pc(af.loc[(SIX, OWN), 'mean_prob'], 2)} when {pc(af.loc[(SIX, OWN), 'event_rate'], 2)} of hours were high, so there was nothing to repair.")
wk2, wk7 = csv("anchor_winter_h24_differences"), csv("anchor_winter_h72_differences")
a.para(f"In the winter test the corrected probability is not clearly different from the weekly map, which had seen the outcomes of that winter ({ci(wk2.iloc[1])} at 24 h, {ci(wk7.iloc[1])} at 72 h). Correcting first and then applying the map is better than the map alone ({ci(wk2.iloc[2])} and {ci(wk7.iloc[2])}); these comparisons were secondary. A model trained on whole years is still better than the corrected one ({ci(wk2.iloc[3])} at 24 h). The correction is a stopgap for new stations, networks or sensors with a short history, not a substitute for a full year of data.")
a.figure("anchor", "article_anchor.png", "Season-anchored correction. (a) Training windows of equal size, development period, 24 h. (b) Change in Brier score by strength, six-month model, development period. (c) Winter 2025–2026: weekly share of station-hours above 300 and mean stated risk. (d) Planned tests with 95% intervals; filled marks are confirmed.")

a.h1("Discussion")
a.para("**What decides whether a risk can be trusted.** Three planned or controlled comparisons point the same way. Training data must contain the season in which the model is used; their age matters little over the years we studied. The target must be the index that people see. When both hold, the classifier's own probabilities are close to right. When either fails, ranking survives and probabilities do not. "
       "Recalibration is a repair for these two failures and not a goal in itself. We had recommended it after our earlier tests, where models were trained on the computed AQI. The final test does not support it for a model without these faults, and we withdraw it as a general rule. Where only a season is missing, last year's counts of high hours give a correction from the first day of the season, before the weekly map has outcomes to learn from. The weekly map remains a sensible safeguard when the target may change.")
a.para(f"This also explains an earlier failure. A variant of the classifier trained on February to July 2025 looked best on later data, and then lost a planned test on the winter of 2025–2026 (supplement; Brier score {b(WI.loc[(300, '+ weather forecasts', 'own probability'), 'brier'])} against {b(WI.loc[(300, 'Current hybrid forecast', 'rolling map'), 'brier'])}). That winter had been training data in another experiment, so it is best described as previously unscored and not as blind. A single test period, however many hours it lists, holds few independent seasons.")
a.para("**Practice.** We suggest four steps for similar studies: check every step against an information rule, and check the checks with planted leaks; train on whole years; train and score on the published index, or state how the index was computed; and compare with logistic regression and persistence, which at 72 h we could not beat clearly with a more complex model. For warnings, the forecasts suit low-cost advice, such as suggesting masks or moving outdoor activity. They are not ready to trigger restrictions automatically: at a threshold that suits costly action they miss most new high hours.")
a.para("**Limits.** The final test is separate in station-hours but not in time from data used earlier, and it was carried out with archived data. A prospective trial, with forecasts stored before outcomes exist, has not been done and is the necessary next step. The archive may contain later corrections, and we could not obtain earlier snapshots. The windows experiment varies coverage and length together below twelve months, since a window of six months cannot hold a full year; the conclusion is about annual cycles in India, not about recency in general. "
       "The five autumns of the development period and two of the final test are a small number of seasons. The season-anchored correction was confirmed in one winter, on the computed AQI and for one model at two horizons; its strength was chosen on years that include the unusual autumn of 2020, and it assumes that last year resembles this one. The order of averaging behind the published AQI is inferred. Forecasts every three hours miss short episodes. The main models use no weather forecasts, emissions or traffic, which may limit skill at 72 h. Neighbourhoods are defined by state in the oldest data, which have no coordinates, and by distance elsewhere. Settings of the main classifier were fixed and not tuned, so other models might close or widen the gaps.")

a.h1("Conclusion")
a.para(f"Honest forecasts of high pollution in India are possible one day ahead, and at three days no better than with logistic regression. Only part of the accuracy often reported survives a strict rule on what is known when. In a planned test on {millions(f.hours.iloc[0])} unused station-hours, a plain classifier trained on whole years and on the published AQI beat the same model trained on recent months and beat logistic regression. Controlled experiments show that seasonal coverage matters and a year of age does not, and that the common practice of computing the AQI changes the risk being forecast. "
       "With whole years and the published target in place, recalibration was not needed. Without them, a correction anchored in last year's season recovered part of the loss in a winter the model had not seen. The next step is a live trial with stored forecasts and a plan fixed in advance.")

a.h1("Data and code availability", False)
a.para("CPCB archive: public copy under the Open Database License[56]. Other data: Kaggle[26], OpenAQ[39] and NOAA GFS[46]. Code, dated analysis plans (PROTOCOL.md), all result tables, exact package versions, checksums of the input files and the settings of every experiment are at https://github.com/yuktamore17/BDA-YUKTA-. The supplement holds the full methods, earlier planned tests, ablations and secondary analyses.")
for head, text in (("CRediT authorship contribution statement", "[First author]: [roles]. [Second author]: [roles]. [Third author]: [roles]. [Authors to complete.]"),
                   ("Declaration of competing interest", "[Authors to confirm or change: The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.]"),
                   ("Funding", "[Name the funder and grant number, or state that no specific grant was received.]"),
                   ("Declaration of generative AI and AI-assisted technologies", "During the preparation of this work, the author(s) used Claude (Anthropic) in order to [state every use, for example: write and run analysis code, draft and edit the text, prepare figures, and collect and format references]. [Authors to confirm after checking the work: The author(s) reviewed and edited the content as needed and take full responsibility for the content of the published article.]")):
    a.h1(head, False)
    a.para(text)
n = a.references()
a.save(sys.argv[1], TITLE)
print(len(n), "references;", a.n)

"""Run the study in stages.

    python run.py --list            show the stages
    python run.py core              run one stage
    python run.py core --dry-run    print its commands only
    python run.py all --from 05     start at the first command that uses script 05
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
H, SEEDS, NETS = (1, 6, 24, 72), (0, 1, 2), ("patch", "graph", "linear", "tcn")

CORE = ["01_build_features.py --benchmark", "02_leakage_audit.py",
        *[f"03_forecast.py --horizon {h}" for h in H],
        "04_ablation.py --part ablation", "04_ablation.py --part gru",
        *[f"05_intervals.py --horizon {h}" for h in H], "06_report.py",
        *[f"07_online.py --horizon {h}" for h in H], "08_alerts.py", "09_build_site.py"]
RECENT = ["10_fetch_recent.py", "11_recent_features.py", "18_fetch_gfs.py",
          *[f"12_recent_forecast.py --horizon {h}" for h in H],
          *[c for h in H for c in (*[f"14_recent_seeds.py --horizon {h} --seed {s}" for s in SEEDS],
                                   f"15_extra_baselines.py --part pm25 --horizon {h}",
                                   f"15_extra_baselines.py --part sample --horizon {h}",
                                   f"16_compare_intervals.py --horizon {h}")],
          "14_recent_seeds.py --summary", "17_diagnostics.py"]
RISK = [*[c for p in (2019, 2026) for c in (*[f"19_severe.py --period {p} --horizon {h}" for h in (24, 72)],
                                            *[f"20_deep_baselines.py --period {p} --seed {s} --net {n}" for s in SEEDS for n in NETS],
                                            *[f"21_severe_followup.py --period {p} --horizon {h}" for h in (24, 72)])],
        *[f"23_winter_test.py --horizon {h}" for h in (24, 72)], "23_winter_test.py --horizon 24 --old-on-2026",
        *[f"25_tuned_baselines.py --period {p}" for p in (2019, 2026)],
        *[f"26_warning_value.py --period {p}" for p in (2019, 2026, "winter")],
        "27_split_manifest.py", "28_framework_figures.py", "29_explain_risk.py"]
HOLDOUT = ["30_fetch_cpcb.py", "24_aqi_checks.py", "31_holdout.py", "31_holdout.py --score",
           *[f"23_winter_test.py --horizon {h} --more-seeds" for h in (24, 72)],
           *[f"32_tail_losses.py --period {p}" for p in (2019, 2026)],
           "33_replay.py", "34_published_truth.py", "35_leakage_checks.py", "36_holdout_figures.py",
           "22_severe_figures.py", "37_site_warnings.py"]
PUBLISHED = ["38_published_table.py",
             *[f"39_published_models.py --job {j}" for j in ("main", "windows", "horizons", "regions", "final")],
             *[f"40_published_score.py --part {p}" for p in ("main", "maps", "windows", "horizons", "regions", "warnings", "final")],
             "41_interval_checks.py", *[f"42_data_checks.py --part {p}" for p in ("archive", "definition", "radius")],
             "43_reproducibility.py", "44_article_figures.py",
             *[f"46_season_anchor.py --part dev --horizon {h}" for h in (6, 24, 72)], "46_season_anchor.py --part windows",
             *[f"46_season_anchor.py --part winter --horizon {h}" for h in (24, 72)], "46_season_anchor.py --part final", "46_season_anchor.py --part summary", "47_anchor_figures.py", "13_build_live_site.py"]
STAGES = {
    "core": ("Features, leakage audit, forecasts, ranges and alerts on 2015-2020 data", CORE),
    "recent": ("Download 2025-2026 readings and weather; does the old model still work?", RECENT),
    "risk": ("Risk of AQI above 300, neural baselines and the winter test (hours on a CPU)", RISK),
    "holdout": ("Download the CPCB archive (1.2 GB); 2020-2024 holdout, leakage checks, website data", HOLDOUT),
    "published": ("Models trained on the published AQI and the final test", PUBLISHED),
    "paper": ("Build the article and the supplement from results/", [
        "paper/build_article.py paper/Leakage_Aware_AQI_Article.docx", "paper/build_paper.py paper/Supplement.docx supplement"]),
}


def commands(stage):
    """Arguments after `python`, in running order."""
    names = STAGES if stage == "all" else [stage]
    return [c if c.startswith("paper/") else "scripts/" + c for n in names for c in STAGES[n][1]]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("stage", nargs="?", choices=[*STAGES, "all"])
    a.add_argument("--list", action="store_true", help="show the stages")
    a.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    a.add_argument("--from", dest="start", metavar="NN", help="skip everything before the first command of script NN")
    a = a.parse_args()
    if a.list or not a.stage:
        for n, (text, c) in STAGES.items():
            print(f"{n:10} {len(c):3} steps  {text}")
        return
    todo = commands(a.stage)
    if a.start:
        i = next((i for i, c in enumerate(todo) if Path(c.split()[0]).name.startswith(a.start.zfill(2) + "_")), None)
        if i is None:
            sys.exit(f"No script {a.start} in stage {a.stage}.")
        todo = todo[i:]
    if a.dry_run:
        print("\n".join("python " + c for c in todo))
        return
    if a.stage in ("core", "all") and not (ROOT / "data/station_hour.csv").exists():
        sys.exit("data/station_hour.csv is missing. See data/README.md.")
    for i, c in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] python {c}", flush=True)
        t = time.time()
        if subprocess.run([sys.executable, *c.split()], cwd=ROOT).returncode:
            sys.exit(f"This step failed: python {c}")
        print(f"    done in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()

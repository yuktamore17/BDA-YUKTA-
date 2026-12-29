"""Exact package versions, input checksums and the settings of every experiment, for the reproducibility record."""
import ast
import hashlib
import json
import platform
from importlib.metadata import distributions
from pathlib import Path

DATA = ["station_hour.csv", "recent_hourly.parquet", "gfs.parquet", "cpcb/hourly.parquet", "cpcb/aqi_wide.parquet", "era_old.parquet", "era_recent.parquet", "holdout.parquet", "published_dev.parquet", "published_final.parquet"]


def constants(path):
    """Upper-case constants assigned at the top level of a script, as written."""
    text = Path(path).read_text()
    return {t.id: ast.get_source_segment(text, n.value) for n in ast.parse(text).body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name) and t.id.isupper() and len(ast.get_source_segment(text, n.value)) < 600}


if __name__ == "__main__":
    names = sorted({f"{d.metadata['Name'].lower()}=={d.version}" for d in distributions() if d.metadata["Name"] and "bda" not in d.metadata["Name"].lower()})
    Path("requirements-lock.txt").write_text(f"# Python {platform.python_version()}\n" + "\n".join(names) + "\n")
    out = {}
    for f in DATA:
        p, h = Path("data") / f, hashlib.sha256()
        with p.open("rb") as x:
            while b := x.read(1 << 24):
                h.update(b)
        out[f] = {"bytes": p.stat().st_size, "sha256": h.hexdigest()}
    json.dump(out, open("results/data_checksums.json", "w"), indent=1)
    json.dump({str(p): c for p in sorted([*Path("aqi").glob("*.py"), *Path("scripts").glob("*.py")]) if (c := constants(p))}, open("results/experiment_settings.json", "w"), indent=1, ensure_ascii=False)
    print(len(names), "packages;", len(out), "files")

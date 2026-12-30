"""The runner names real scripts, and links between the documents work."""
import re
from pathlib import Path

import pytest

import run

ROOT = Path(__file__).resolve().parents[1]


def test_runner_covers_every_script():
    used = {c.split()[0] for c in run.commands("all")}
    assert all((ROOT / u).exists() for u in used)
    steps = {f"scripts/{p.name}" for p in (ROOT / "scripts").glob("[0-9]*.py")}
    assert steps - used == {"scripts/45_cleaning_effect.py"}  # needs an earlier copy of results/


@pytest.mark.parametrize("page", ["README.md", "RESULTS.md", "REPRODUCE.md", "CONTRIBUTING.md", "CHANGELOG.md", "data/README.md", "original/README.md"])
def test_local_links(page):
    text = (ROOT / page).read_text(encoding="utf-8")
    links = [u.split("#")[0] for u in re.findall(r"\]\(([^)\s]+)\)", text) if not u.startswith(("http", "#"))]
    assert not [u for u in links if u and not (ROOT / page).parent.joinpath(u).exists()]

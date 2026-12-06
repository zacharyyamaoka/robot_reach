"""Proposal 4's docs test: every snippet re-runs and must print what its committed .out says (a snapshot test).
WHY a normaliser: viser prints its banner (with a random port) to stdout; those lines are not the snippet's output."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SNIPPETS = sorted((Path(__file__).parent / "snippets").glob("*.py"))
NOISE = re.compile(r"^\s*[│╭╰╷╵]|^\(viser\)|^\s*$")


def normalised(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.splitlines() if not NOISE.search(line))


def run(path: Path) -> str:
    done = subprocess.run([sys.executable, str(path)], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    return normalised(done.stdout)


@pytest.mark.parametrize("path", SNIPPETS, ids=[p.stem for p in SNIPPETS])
def test_snippet_output_unchanged(path):
    expected = path.with_suffix(".out")
    got = run(path)
    if not expected.exists():  # first run writes the snapshot; review it, commit it
        expected.write_text(got + "\n")
    assert got == expected.read_text().rstrip("\n")

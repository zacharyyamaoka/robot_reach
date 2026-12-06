"""Every use-case page must run: the CI test for proposal 3 (pages are built from what ran; a page that raises is a
red test, never a stale page). Run from the repo root so `out/` resolves."""

import re
from pathlib import Path

import pytest
from session import Session

CASES = sorted((Path(__file__).parent / "use_cases").glob("[0-9][0-9]_*.py"))


def cells(path: Path) -> list[tuple[str, str, str]]:
    """`# %% label | caption` splits a use case into cells: (label, caption, code)."""
    parts = re.split(r"^# %% (.*)$", path.read_text(), flags=re.M)
    out = []
    for head, body in zip(parts[1::2], parts[2::2]):
        label, _, caption = head.partition(" | ")
        out.append((label.strip(), caption.strip(), body.strip("\n")))
    return out


@pytest.mark.parametrize("path", CASES, ids=[p.stem for p in CASES])
def test_use_case_runs(path):
    session = Session({})
    for label, caption, code in cells(path):
        session.cell(label, caption, code)
    assert session.cells and all(cell["statements"] for cell in session.cells)

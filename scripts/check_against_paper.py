"""Compares out/ with a copy of the paper's LaTeX sources.

usage: python -I scripts/check_against_paper.py <paper sources>

Macro and table files are compared without their first comment line, which names the script that
wrote them in the authors' working tree. The figure is compared as SVG without the ids and the date
that matplotlib writes. Run scripts/reproduce.sh first.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
paper = Path(sys.argv[1])
FILES = ["numbers.tex", "private.tex", "testlogs.tex", "replay.tex", "tab-private.tex", "tab-user.tex",
         "tab-leaderboard.tex", "tab-groups.tex", "turns.csv", "turns-detail.csv"]


def body(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("%")]


def svg(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    for pattern in (r'id="[^"]*"', r'xlink:href="#[^"]*"', r"url\(#[^)]*\)", r"<dc:date>[^<]*</dc:date>", r'clip-path="[^"]*"'):
        text = re.sub(pattern, "", text)
    return text


failed = 0
for name in FILES:
    same = body(ROOT / "out" / "generated" / name) == body(paper / "generated" / name)
    failed += not same
    print(("same     " if same else "DIFFERS  ") + "generated/" + name)
same = svg(ROOT / "out" / "figs" / "f1_question_limit.svg") == svg(paper / "figs" / "f1_question_limit.svg")
failed += not same
print(("same     " if same else "DIFFERS  ") + "figs/f1_question_limit.svg")
sys.exit(1 if failed else 0)

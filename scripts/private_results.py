"""Macros and a table for the private test results and the paired validation comparison.

Reads only data the organizers publish in their repository (docs/data/ of
https://github.com/serval-uni-lu/clarification-competition):

- private-leaderboard.csv: the private test leaderboard (2026-11-22, updated 2026-11-24),
- leaderboard.csv: the validation leaderboard,
- raw/*.jsonl: the per-task validation results of every entry.

Writes generated/private.tex (macros) and generated/tab-private.tex (Table I).

Usage, from the paper directory, with a checkout of the organizers' repository:

    python3 -I tools/private_results.py /path/to/clarification-competition

Standard library only. The bootstrap uses a fixed seed, so the output is reproducible.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
import random
import statistics
import subprocess
import sys
from collections import defaultdict

OURS = "WSEClarifier"
OKANAGAN = "Okanagan"
CLARIBRIDGE = "ClariBridge"
DISPLAY = {"LLMClarification": "Direct generation"}
DRAWS = 4000
SEED = 20261125
ONE_QUESTION = 0.955  # TDS / Pass@1 above this: at most one question on solved tasks
ORDINALS = [
    "zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
    "ninth", "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth",
    "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth",
]
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def load_board(path: str) -> dict[str, dict[str, str]]:
    with open(path, newline="") as handle:
        return {row["algorithm"]: row for row in csv.DictReader(handle)}


def is_baseline(row: dict[str, str]) -> bool:
    return row["is_baseline"].strip().lower() == "true"


def num(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else 0.0


def places(board: dict[str, dict[str, str]]) -> dict[str, int]:
    """Organizers' rule: order by mean TDS, then nDCG; a group leader's rank is shared when both
    means lie within each other's standard deviation; entries below the strongest baseline get
    no rank."""
    base = max((r for r in board.values() if is_baseline(r)), key=lambda r: (num(r, "tds"), num(r, "ndcg")))
    floor = (num(base, "tds"), num(base, "ndcg"))
    entries = sorted(
        (r for r in board.values() if not is_baseline(r)),
        key=lambda r: (-num(r, "tds"), -num(r, "ndcg")),
    )

    def tie(a, b, metric):
        diff = abs(num(a, metric) - num(b, metric))
        return diff <= num(a, metric + "_std") and diff <= num(b, metric + "_std")

    leaders: list[dict[str, str]] = []
    result: dict[str, int] = {}
    for row in entries:
        if (num(row, "tds"), num(row, "ndcg")) < floor:
            continue
        group = next(
            (i for i, lead in enumerate(leaders) if tie(row, lead, "tds") and tie(row, lead, "ndcg")),
            None,
        )
        if group is None:
            leaders.append(row)
            group = len(leaders) - 1
        result[row["algorithm"]] = group + 1
    return result


def load_raw(directory: str) -> dict[str, dict[tuple[str, str], tuple[int, int]]]:
    """Per algorithm: (task_id, prompt) -> (solved, questions)."""
    data: dict[str, dict[tuple[str, str], tuple[int, int]]] = {}
    for path in sorted(glob.glob(os.path.join(directory, "*.jsonl"))):
        rows = [json.loads(line) for line in open(path) if line.strip()]
        if not rows:
            continue
        data[rows[0]["algorithm"]] = {
            (r["task_id"], r["prompt"]): (1 if r["success"] else 0, len(r.get("clarification_history") or []))
            for r in rows
        }
    return data


def credit(solved: int, questions: int) -> float:
    return solved / math.log10(10 + questions)


def cluster_bootstrap(ours, other, keys, metric):
    """Mean difference ours - other over tasks, resampling the base problems."""
    groups: dict[str, list[float]] = defaultdict(list)
    for key in keys:
        a, b = ours[key], other[key]
        diff = credit(*a) - credit(*b) if metric == "tds" else a[0] - b[0]
        groups[key[0]].append(diff)
    ids = sorted(groups)
    total = sum(len(v) for v in groups.values())
    point = sum(sum(v) for v in groups.values()) / total
    rng = random.Random(SEED)
    draws = []
    for _ in range(DRAWS):
        sample = [groups[rng.choice(ids)] for _ in ids]
        draws.append(sum(sum(v) for v in sample) / sum(len(v) for v in sample))
    draws.sort()
    low, high = draws[int(0.025 * DRAWS)], draws[int(0.975 * DRAWS)]
    positive = sum(1 for d in draws if d > 0) / DRAWS
    return point, low, high, positive


def fmt(value: float, digits: int = 3) -> str:
    text = f"{value:.{digits}f}"
    if text.startswith("-"):
        text = "0." + "0" * digits if float(text) == 0 else "$-$" + text[1:]
    return text


def macro(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}\\xspace}}"


def main() -> None:
    repo = sys.argv[1]
    data_dir = os.path.join(repo, "docs", "data")
    private = load_board(os.path.join(data_dir, "private-leaderboard.csv"))
    public = load_board(os.path.join(data_dir, "leaderboard.csv"))
    raw = load_raw(os.path.join(data_dir, "raw"))
    try:
        commit = subprocess.run(
            ["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"

    private_place = places(private)
    public_place = places(public)
    ranked = sorted(private_place, key=lambda name: private_place[name])
    winner, fifth = ranked[0], ranked[4]
    participants = [r for r in private.values() if not is_baseline(r)]

    # Change from validation to private test, for entries on both leaderboards.
    both = [n for n, r in private.items() if not is_baseline(r) and n in public]
    change = {n: num(private[n], "tds") - num(public[n], "tds") for n in both}
    others = [change[n] for n in both if n != OURS]
    larger = sum(1 for n in both if n != OURS and change[n] < change[OURS])

    # Entries that ask more than one question on solved tasks.
    def discount(row):
        return num(row, "tds") / num(row, "pass_at_1") if num(row, "pass_at_1") else 1.0

    multi = [n for n in ranked if discount(private[n]) < ONE_QUESTION]
    top_one = 0
    for name in ranked:
        if discount(private[name]) < ONE_QUESTION:
            break
        top_one += 1

    # Paired validation comparison with the validation runner-up.
    runner_up = sorted(
        (n for n, r in public.items() if not is_baseline(r) and n != OURS),
        key=lambda n: -num(public[n], "tds"),
    )[0]
    ours_raw, other_raw = raw[OURS], raw[runner_up]
    keys = sorted(set(ours_raw) & set(other_raw))
    he = [k for k in keys if k[0].startswith("HumanEval")]
    mbpp = [k for k in keys if not k[0].startswith("HumanEval")]
    tds = cluster_bootstrap(ours_raw, other_raw, keys, "tds")
    pass_he = cluster_bootstrap(ours_raw, other_raw, he, "pass")
    pass_mbpp = cluster_bootstrap(ours_raw, other_raw, mbpp, "pass")

    lines = [
        "% GENERATED by tools/private_results.py from docs/data/ of the organizers' repository"
        f" at commit {commit}. Do not edit.",
        macro("privNEntries", str(len(participants))),
        macro("privNRanked", str(len(private_place))),
        macro("privRankOurs", ORDINALS[private_place[OURS]]),
        macro("privTdsOurs", fmt(num(private[OURS], "tds"))),
        macro("privTdsStdOurs", fmt(num(private[OURS], "tds_std"))),
        macro("privPassOurs", f"{100 * num(private[OURS], 'pass_at_1'):.1f}"),
        macro("privNameWinner", winner),
        macro("privTdsWinner", fmt(num(private[winner], "tds"))),
        macro("privTdsOkanagan", fmt(num(private[OKANAGAN], "tds"))),
        macro("privDropOurs", fmt(-change[OURS])),
        macro("privNOthers", str(len(others))),
        macro("privDropMedian", fmt(-statistics.median(others))),
        macro("privNDropLarger", WORDS[larger]),
        macro("privDropWinner", fmt(-change[winner])),
        macro("privNameFifth", fifth),
        macro("privDropFifth", fmt(-change[fifth])),
        macro("privNMulti", WORDS[len(multi)]),
        macro("privNTopOneQ", WORDS[top_one]),
        macro("privClariBridgeVal", ORDINALS[public_place[CLARIBRIDGE]]),
        macro("privClariBridgePriv", ORDINALS[private_place[CLARIBRIDGE]]),
        macro("privDropClariBridge", fmt(-change[CLARIBRIDGE])),
        macro("valNameRunnerUp", runner_up),
        macro("valNPaired", str(len(keys))),
        macro("valNBootstrap", f"{DRAWS:,}"),
        macro("valDeltaTds", fmt(tds[0])),
        macro("valLoTds", fmt(tds[1])),
        macro("valHiTds", fmt(tds[2])),
        macro("valProbTds", f"{tds[3]:.2f}"),
        macro("valDeltaHE", fmt(100 * pass_he[0], 1)),
        macro("valLoHE", fmt(100 * pass_he[1], 1)),
        macro("valHiHE", fmt(100 * pass_he[2], 1)),
        macro("valDeltaMBPP", fmt(100 * pass_mbpp[0], 1)),
        macro("valLoMBPP", fmt(100 * pass_mbpp[1], 1)),
        macro("valHiMBPP", fmt(100 * pass_mbpp[2], 1)),
    ]
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "generated")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "private.tex"), "w") as handle:
        handle.write("\n".join(lines) + "\n")

    # Table I: the five best private entries, our entry, ClariBridge, then the baselines.
    def questions(name):
        rows = raw.get(name)
        return f"{sum(q for _s, q in rows.values()) / len(rows):.2f}" if rows else "--"

    def row(name, bold=False):
        p, v = private[name], public.get(name)
        label = DISPLAY.get(name, name) + (" (ours)" if name == OURS else "")
        cells = [
            str(private_place.get(name, "--")),
            fmt(num(p, "tds")),
            str(public_place.get(name, "--")) if v else "--",
            fmt(num(v, "tds")) if v else "--",
            questions(name),
        ]
        if bold:
            label = f"\\textbf{{{label}}}"
            cells[1] = f"\\textbf{{{cells[1]}}}"
        return " & ".join([label, *cells]) + " \\\\"

    shown = ranked[:5] + [OURS, CLARIBRIDGE]
    shown = sorted(dict.fromkeys(shown), key=lambda n: private_place[n])
    baselines = sorted((n for n, r in private.items() if is_baseline(r)), key=lambda n: -num(private[n], "tds"))
    table = [
        f"% GENERATED by tools/private_results.py (organizers' repository at commit {commit}). Do not edit.",
        "\\begin{tabular}{@{}lrrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{2}{c}{Private test} & \\multicolumn{3}{c}{Validation} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(l){4-6}",
        "Entry & Pl. & TDS & Pl. & TDS & Q \\\\",
        "\\midrule",
        *[row(n, bold=(n == OURS)) for n in shown],
        "\\midrule",
        *[row(n) for n in baselines],
        "\\bottomrule",
        "\\end{tabular}",
    ]
    with open(os.path.join(out_dir, "tab-private.tex"), "w") as handle:
        handle.write("\n".join(table) + "\n")
    print("\n".join(lines))
    print("\n".join(table))


if __name__ == "__main__":
    main()

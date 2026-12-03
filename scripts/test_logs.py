"""Macros on how the simulated user answered our questions, on validation and on the private test.

Reads
- results/private_test/wse_clarifier_results.jsonl.gz: the organizers' log of our private test run,
- docs/data/raw/*.jsonl of the organizers' repository: the per-task validation logs of every
  entry, of which this script uses ours and the winner's.

Each entry of `clarification_history` is [question, requirement id or "none", rating, answer];
the rating (1 to 3) is the simulated user's own judgement of the question.

Writes generated/testlogs.tex (macros) and generated/tab-user.tex (Table II).

Usage, with a checkout of the organizers' repository (scripts/fetch_organizers.sh):

    python -I scripts/test_logs.py organizers/harness

Standard library only.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
TEST_LOG = os.path.join(ROOT, "results", "private_test", "wse_clarifier_results.jsonl.gz")
OURS_VAL = "wse_clarifier_results.jsonl"
WINNER_VAL = "assumption_driven_clarification.jsonl"

# What the leading entries do with the answer, read from the docstrings of their submitted
# files in clarify/algorithms/ of the organizers' repository.
BINDS = {  # the answer becomes checks that select or repair the returned code
    "WSEClarifier": "ours",
    "ClariBridge": "compare candidates against grounded evidence from the exchange",
    "CrossCheckClarification": "calls the answer settles become checks; checks select the final",
    "ContrastiveClarifier": "compile the answer into checks that choose and repair the final code",
    "InfoGainClarifier": "the final program is picked with asserts written from the answer",
}
WRITES = {  # the code is written from the task and the answer, without checks from the answer
    "AssumptionDrivenClarification": "final fresh generation from requirement, question and answer",
    "ZarutskiyClarifier": "writes one final version from the task plus the question and answer",
    "StructuredClarifier": "several implementations from the answer, keeps the one the others agree with",
    "ReqForge": "implementations sampled from the text and the answer, largest agreeing group",
}

# A question that describes a draft and asks whether that is intended: ours ("my current
# version"), the winner's ("my current understanding") and ContrastiveClarifier's ("my draft").
READ_BACK = re.compile(r"^About \S+: my (current version|current understanding|draft)\b")
# An answer that confirms the described behavior.
CONFIRMS = re.compile(
    r"^\W*(yes|yep|yeah|correct|exactly|that.s (what|exactly|right|correct)|that matches|i intend)", re.I
)


def load(path: str) -> list[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def credit(row: dict) -> float:
    questions = len(row["clarification_history"] or [])
    return (1.0 if row["success"] else 0.0) / math.log10(10 + questions)


def share(part: int, whole: int) -> float:
    return 100.0 * part / whole if whole else 0.0


def first_read_backs(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["clarification_history"] and READ_BACK.match(r["clarification_history"][0][0])]


def user_profile(rows: list[dict]) -> dict[str, float]:
    """How the simulated user treated read-back questions: rated good, confirmed, solved after."""
    all_read_backs = [h for r in rows for h in (r["clarification_history"] or []) if READ_BACK.match(h[0])]
    first = first_read_backs(rows)
    confirmed = [r for r in first if CONFIRMS.match(r["clarification_history"][0][3])]
    corrected = [r for r in first if not CONFIRMS.match(r["clarification_history"][0][3])]
    return {
        "good": share(sum(h[2] == "3" for h in all_read_backs), len(all_read_backs)),
        "rated_one": share(sum(r["clarification_history"][0][2] == "1" for r in first), len(first)),
        "confirmed": share(len(confirmed), len(first)),
        "solved_confirmed": share(sum(r["success"] for r in confirmed), len(confirmed)),
        "solved_corrected": share(sum(r["success"] for r in corrected), len(corrected)),
        "solved": share(sum(r["success"] for r in rows), len(rows)),
    }


def by_first_rating(rows: list[dict]) -> dict[str, float]:
    """All runs split by the rating of their first question: share, solved, confirmed, per benchmark."""
    first_one = [r for r in rows if r["clarification_history"] and r["clarification_history"][0][2] == "1"]
    higher = [r for r in rows if r["clarification_history"] and r["clarification_history"][0][2] in ("2", "3")]
    confirmed_one = [r for r in first_one if CONFIRMS.match(r["clarification_history"][0][3])]
    corrected_one = [r for r in first_one if not CONFIRMS.match(r["clarification_history"][0][3])]
    humaneval = [r for r in rows if r["task_id"].startswith("HumanEval/")]
    mbpp = [r for r in rows if r["task_id"].startswith("Mbpp/")]
    humaneval_higher = [r for r in higher if r["task_id"].startswith("HumanEval/")]
    return {
        "share_one": share(len(first_one), len(rows)),
        "solved_one": share(sum(r["success"] for r in first_one), len(first_one)),
        "confirmed_one": share(len(confirmed_one), len(first_one)),
        "solved_confirmed_one": share(sum(r["success"] for r in confirmed_one), len(confirmed_one)),
        "solved_corrected_one": share(sum(r["success"] for r in corrected_one), len(corrected_one)),
        "share_higher": share(len(higher), len(rows)),
        "solved_higher": share(sum(r["success"] for r in higher), len(higher)),
        "share_humaneval": share(len(humaneval), len(rows)),
        "solved_humaneval": share(sum(r["success"] for r in humaneval), len(humaneval)),
        "solved_humaneval_higher": share(sum(r["success"] for r in humaneval_higher), len(humaneval_higher)),
        "solved_mbpp": share(sum(r["success"] for r in mbpp), len(mbpp)),
        "solved": share(sum(r["success"] for r in rows), len(rows)),
        "declined": float(sum(h[3].strip().lower().startswith("irrelevant question") for r in rows for h in (r["clarification_history"] or []))),
    }


def fmt(value: float, digits: int = 0) -> str:
    return f"{value:.{digits}f}"


def macro(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}\\xspace}}"


def tds_by_entry(path: str) -> dict[str, float]:
    with open(path, newline="", encoding="utf-8") as handle:
        return {row["algorithm"]: float(row["tds"]) for row in csv.DictReader(handle)}


def median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def signed(value: float) -> str:
    text = f"{value:.3f}"
    return "$-$" + text[1:] if text.startswith("-") else text


def main() -> None:
    raw_dir = os.path.join(sys.argv[1], "docs", "data", "raw")
    data_dir = os.path.join(sys.argv[1], "docs", "data")
    val_tds = tds_by_entry(os.path.join(data_dir, "leaderboard.csv"))
    test_tds = tds_by_entry(os.path.join(data_dir, "private-leaderboard.csv"))
    loss = {name: val_tds[name] - test_tds[name] for name in [*BINDS, *WRITES]}
    binds = [loss[n] for n in BINDS]
    writes = [loss[n] for n in WRITES]
    test = load(TEST_LOG)
    ours_val = load(os.path.join(raw_dir, OURS_VAL))
    winner_val = load(os.path.join(raw_dir, WINNER_VAL))

    variants = {(r["task_id"], r["prompt"]) for r in test}
    problems = {r["task_id"] for r in test}
    samples = {r["sample_id"] for r in test}

    # Ratings of our first read-back question on the private test, and what followed.
    first = first_read_backs(test)
    rated = defaultdict(list)
    for r in first:
        rated[r["clarification_history"][0][2]].append(r)
    one, two = rated["1"], rated["2"]
    conf_one = [r for r in one if CONFIRMS.match(r["clarification_history"][0][3])]
    conf_two = [r for r in two if CONFIRMS.match(r["clarification_history"][0][3])]

    # The same task variant, rated 1 in one run and 2 in another.
    per_variant = defaultdict(lambda: {"1": [], "2": []})
    for r in one + two:
        per_variant[(r["task_id"], r["prompt"])][r["clarification_history"][0][2]].append(r)
    mixed = {k: v for k, v in per_variant.items() if v["1"] and v["2"]}
    mean_one = sum(sum(x["success"] for x in v["1"]) / len(v["1"]) for v in mixed.values()) / len(mixed)
    mean_two = sum(sum(x["success"] for x in v["2"]) / len(v["2"]) for v in mixed.values()) / len(mixed)

    # Rough estimate: runs rated 1 on a mixed variant solved as often as the same variant's
    # runs rated 2, with the questions they actually asked.
    total = sum(credit(r) for r in test)
    gain = 0.0
    for v in mixed.values():
        rate = sum(x["success"] for x in v["2"]) / len(v["2"])
        for r in v["1"]:
            gain += (rate - (1.0 if r["success"] else 0.0)) / math.log10(10 + len(r["clarification_history"]))
    tds = total / len(test)
    tds_if = (total + gain) / len(test)

    # Questions that describe a draft against questions about a gap or a conflict, on the test.
    asked = [h for r in test for h in (r["clarification_history"] or [])]
    read_back_q = [h for h in asked if READ_BACK.match(h[0])]
    open_q = [h for h in asked if not READ_BACK.match(h[0])]

    val = user_profile(ours_val)
    tst = user_profile(test)
    win = user_profile(winner_val)
    second = sum(len(r["clarification_history"] or []) > 1 for r in test)
    vr = by_first_rating(ours_val)
    tr = by_first_rating(test)
    direct_drop = val_tds["LLMClarification"] - test_tds["LLMClarification"]

    lines = [
        "% GENERATED by scripts/test_logs.py from results/private_test/ and the organizers' docs/data/raw/. Do not edit.",
        macro("testNRuns", f"{len(test):,}"),
        macro("testNVariants", f"{len(variants):,}"),
        macro("testNProblems", str(len(problems))),
        macro("testNSamples", ["zero", "one", "two", "three", "four", "five"][len(samples)]),
        macro("testNFirstReadBack", f"{len(first):,}"),
        macro("testShareRatedOne", fmt(share(len(one), len(first)))),
        macro("testShareConfOne", fmt(share(len(conf_one), len(one)))),
        macro("testSolvedConfOne", fmt(share(sum(r["success"] for r in conf_one), len(conf_one)))),
        macro("testSolvedConfTwo", fmt(share(sum(r["success"] for r in conf_two), len(conf_two)))),
        macro("testNMixed", str(len(mixed))),
        macro("testSolvedMixedOne", fmt(100 * mean_one)),
        macro("testSolvedMixedTwo", fmt(100 * mean_two)),
        macro("testTds", f"{tds:.3f}"),
        macro("testTdsIf", f"{tds_if:.3f}"),
        macro("testReadBackGood", fmt(share(sum(h[2] == "3" for h in read_back_q), len(read_back_q)), 1)),
        macro("testNReadBack", f"{len(read_back_q):,}"),
        macro("testOpenGood", fmt(share(sum(h[2] == "3" for h in open_q), len(open_q)))),
        macro("testNOpen", f"{len(open_q):,}"),
        macro("testShareSecond", fmt(share(second, len(test)))),
        macro("valUserGood", fmt(val["good"])),
        macro("valUserConfirmed", fmt(val["confirmed"])),
        macro("valUserSolvedConfirmed", fmt(val["solved_confirmed"])),
        macro("testUserConfirmed", fmt(tst["confirmed"])),
        macro("testUserSolvedConfirmed", fmt(tst["solved_confirmed"])),
        macro("winUserRatedOne", fmt(win["rated_one"])),
        macro("oursValRatedOne", fmt(val["rated_one"])),
        macro("winUserConfirmed", fmt(win["confirmed"])),
        macro("winUserSolvedConfirmed", fmt(win["solved_confirmed"])),
        macro("fieldNBinds", ["zero", "one", "two", "three", "four", "five", "six"][len(binds)]),
        macro("fieldNWrites", ["zero", "one", "two", "three", "four", "five", "six"][len(writes)]),
        macro("fieldBindsMin", signed(min(binds))),
        macro("fieldBindsMax", signed(max(binds))),
        macro("fieldBindsMedian", signed(median(binds))),
        macro("fieldWritesMin", signed(min(writes))),
        macro("fieldWritesMax", signed(max(writes))),
        macro("fieldWritesMedian", signed(median(writes))),
        macro("fieldNWritesGain", ["no", "one", "two", "three", "four"][sum(x < 0 for x in writes)]),
        macro("directDrop", f"{direct_drop:.3f}"),
        macro("winShareOne", fmt(by_first_rating(winner_val)["share_one"])),
        *[macro(f"{prefix}{name}", fmt(values[key])) for prefix, values in (("val", vr), ("test", tr)) for name, key in (
            ("ShareOne", "share_one"), ("SolvedOne", "solved_one"), ("ConfOne", "confirmed_one"),
            ("SolvedConfOneAll", "solved_confirmed_one"), ("SolvedCorrOne", "solved_corrected_one"),
            ("ShareHigher", "share_higher"), ("SolvedHigher", "solved_higher"),
            ("ShareHumanEval", "share_humaneval"), ("SolvedHumanEval", "solved_humaneval"),
            ("SolvedHumanEvalHigher", "solved_humaneval_higher"), ("SolvedMbpp", "solved_mbpp"),
            ("SolvedAll", "solved"), ("NDeclined", "declined"),
        )],
    ]
    out_dir = os.path.join(ROOT, "out", "generated")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "testlogs.tex"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

    # Table II: our runs split by the rating of the first question, validation against private test.
    def row(label: str, key: str) -> str:
        return f"{label} & {fmt(vr[key])} & {fmt(tr[key])} \\\\"

    table = [
        "% GENERATED by scripts/test_logs.py. Do not edit.",
        "\\begin{tabular}{@{}lrr@{}}",
        "\\toprule",
        "Runs of \\systemname, in \\% & Validation & Private test \\\\",
        "\\midrule",
        row("First question rated 2 or 3", "share_higher"),
        row("\\quad solved", "solved_higher"),
        row("First question rated 1", "share_one"),
        row("\\quad answer confirms the draft", "confirmed_one"),
        row("\\quad solved", "solved_one"),
        "\\midrule",
        row("HumanEval variants", "share_humaneval"),
        row("Solved, HumanEval variants", "solved_humaneval"),
        row("Solved, MBPP variants", "solved_mbpp"),
        row("Solved, all runs", "solved"),
        "\\bottomrule",
        "\\end{tabular}",
    ]
    with open(os.path.join(out_dir, "tab-user.tex"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(table) + "\n")
    print("\n".join(lines))
    print("\n".join(table))


if __name__ == "__main__":
    main()

"""Numbers and tables for the solution paper, written to ../../paper/generated/.

    python3 -I paper_assets/make_paper_assets.py

Sources, all copied into paper_assets/ so the export is reproducible offline:

- official/*.jsonl: the organizers' per-task results on the validation split (770 task variants,
  openai/gpt-4.1-mini, temperature 0.7), from docs/data/raw/ of
  github.com/serval-uni-lu/clarification-competition. Our file is the run of the submitted commit
  d8c2047 with max_clarification_turns = 2 (organizers' comment in pull request 23, 2026-11-07).
- official/leaderboard.csv: docs/data/leaderboard.csv of the same repository.
- lab/<run>/metrics.json: our own runs in WSE-research/clarification-challenge-lab,
  experiments/gpt41mini/. g82-v18-full and g82-v18-full-run2 are the submitted algorithm with one
  allowed question (version 21 with one question behaves exactly as version 18), directly through
  OpenAI; g82-v21-turns2-or is version 21 with two questions through OpenRouter.

Every number in the paper comes from here. Do not type results into the paper.
"""

from __future__ import annotations

import collections
import csv
import json
import math
import os
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
DATA = ROOT / "organizers" / "data"
OUT = ROOT / "out" / "generated"
OFFICIAL = ROOT / "organizers" / "official"
LAB = RESULTS / "lab"

OURS = "wse_clarifier_results.jsonl"
RUNNER_UP = "assumption_driven_clarification.jsonl"
BASELINES = {"direct": "direct_llm_results.jsonl", "okanagan": "okanagan_results.jsonl"}
# Leaderboard algorithm -> the organizers' per-task file of that run (docs/data/raw/).
RAW = {
    "WSEClarifier": OURS,
    "AssumptionDrivenClarification": RUNNER_UP,
    "ClariBridge": "clarifact_results.jsonl",
    "ContrastiveClarifier": "contrastive_clarifier_results.jsonl",
    "CrossCheckClarification": "crosscheck_clarify_results.jsonl",
    "Okanagan": "okanagan_results.jsonl",
    "ClarifyGPT": "clarifygpt_results.jsonl",
    "LLMClarification": "direct_llm_results.jsonl",
}

AFFIRMATIVE = re.compile(
    r"^\W*(yes|yeah|yep|correct|exactly|right|that'?s (right|correct|what i (want|intend|mean)))\b",
    re.I,
)


# An answer that confirms the described behavior, as the simulated user phrases it.
CONFIRMED = re.compile(
    r"^\W*(yes|yeah|yep|correct|exactly|right|that'?s (right|correct|what i (want|intend|mean)))\b"
    r"|matches the intended|is what i intend|that is correct|this is correct",
    re.I,
)


def load(name: str) -> list[dict]:
    with open(OFFICIAL / name) as lines:
        return [json.loads(line) for line in lines]


def squeeze(text: str) -> str:
    return "".join(text.split())


def load_lab(run: str) -> list[dict]:
    with open(LAB / run / "results.jsonl") as lines:
        return [json.loads(line) for line in lines]


def tds(rows: list[dict]) -> float:
    return sum(
        bool(r["success"]) / math.log10(10 + len(r["clarification_history"] or [])) for r in rows
    ) / len(rows)


def sign_test(a: int, b: int) -> float:
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def variant_index() -> dict[tuple[str, str], list[str]]:
    """(task id, squeezed prompt) -> the variant files that hold this validation task."""
    validation = set((DATA / "splits" / "validation.txt").read_text().split())
    index: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for path in sorted([*DATA.glob("humaneval/*.jsonl"), *DATA.glob("mbpp/*.jsonl")]):
        for line in path.open():
            row = json.loads(line)
            if row["task_id"] in validation:
                index[(row["task_id"], squeeze(row["prompt"]))].append(path.stem)
    return index


def group_of(variant: str) -> str:
    """The five groups of Table 2, by the defect the variant introduces."""
    name = variant.split("_", 1)[1]
    if name == "original":
        return "original"
    if "syntax_and_formatting" in name:
        return "syntax"
    if name.startswith("wu_") and "_and_" in name:
        return "combined"
    if "contradictory" in name:
        return "contradictory"
    if "incomplete" in name or "under-specification" in name:
        return "incomplete"
    return "ambiguous"  # Larbi and Wu ambiguous, Akli lexical vagueness and syntax/formatting


def by_group(rows: list[dict], index) -> dict[str, list[int]]:
    seen: collections.Counter = collections.Counter()
    out: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        key = (r["task_id"], squeeze(r["prompt"]))
        names = index[key]
        variant = names[seen[key] % len(names)]
        seen[key] += 1
        cell = out[group_of(variant)]
        cell[0] += 1
        cell[1] += bool(r["success"])
    return out


def paired(a_rows: list[dict], b_rows: list[dict]) -> tuple[int, int]:
    def keyed(rows):
        d = collections.defaultdict(list)
        for r in rows:
            d[(r["task_id"], squeeze(r["prompt"]))].append(bool(r["success"]))
        return d

    a, b = keyed(a_rows), keyed(b_rows)
    only_a = only_b = 0
    for key, xs in a.items():
        for x, y in zip(sorted(xs), sorted(b[key])):
            only_a += x and not y
            only_b += y and not x
    return only_a, only_b


def fmt3(x: float) -> str:
    return f"{x:.3f}"


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def benchmark_macros(macros: dict[str, str], rows: list[dict], prefix: str) -> None:
    """Per-benchmark view of one rounds file (validation: prefix t, training sample: prefix h).

    Shares are percent of tasks with one decimal; gains are differences of the rounded shares, so
    they agree with the shares the text prints."""

    def share(subset: list[dict], k: int) -> float:
        return round(100 * sum(r["rounds"][k]["solved"] for r in subset) / len(subset), 1)

    def signed(x: float) -> str:
        return f"$-${abs(x):.1f}" if x < 0 else f"{x:.1f}"

    he = [r for r in rows if r["task_id"].startswith("HumanEval")]
    mbpp = [r for r in rows if r["task_id"].startswith("Mbpp")]
    macros.update({
        f"{prefix}SolvedZeroHE": f"{share(he, 0):.1f}",
        f"{prefix}SolvedZeroMBPP": f"{share(mbpp, 0):.1f}",
        f"{prefix}GainOne": signed(share(rows, 1) - share(rows, 0)),
        f"{prefix}GainTwoHE": signed(share(he, 2) - share(he, 1)),
        f"{prefix}GainTwoMBPP": signed(share(mbpp, 2) - share(mbpp, 1)),
        f"{prefix}FirstGoodMBPP": pct(sum(r["ratings"][0] == "3" for r in mbpp if r["ratings"]) / len(mbpp)),
    })


def holdout_analysis(macros: dict[str, str], rounds_path: Path) -> None:
    """The same run of the submitted file with up to ten questions on the train holdout
    (holdout/make_holdout.py: 180 train task IDs, stratified like validation; the paper calls it a
    sample of training problems). Macros start with h."""
    rows = [json.loads(line) for line in open(rounds_path)]
    holdout_macros(macros, rows, "h")
    benchmark_macros(macros, rows, "h")
    # Final code whose hidden tests failed with MemoryError: the run capped every execution at
    # 2 GB instead of the organizers' 4 GB (the local Docker VM had 10 GB).
    results = next((rounds_path.parent / "runs").glob("*/results.jsonl"))
    macros["hMemoryErrors"] = str(sum("MemoryError" in (json.loads(line).get("test_result") or "") for line in open(results)))


def holdout_macros(macros: dict[str, str], rows: list[dict], prefix: str) -> None:
    n = len(rows)
    limit = max(len(r["rounds"]) for r in rows) - 1

    def solved(k: int) -> float:
        return sum(r["rounds"][k]["solved"] for r in rows) / n

    def tds_at(k: int) -> float:
        return sum(r["rounds"][k]["solved"] / math.log10(10 + r["rounds"][k]["questions"]) for r in rows) / n

    def asking(k: int) -> float:
        return sum(r["asked"] >= k for r in rows) / n

    values = {
        "nTasks": f"{n:,}",
        "nIds": str(len({r["task_id"] for r in rows})),
        "SolvedZero": pct(solved(0)),
        "SolvedOne": pct(solved(1)),
        "SolvedTwo": pct(solved(2)),
        "SolvedMax": pct(solved(limit)),
        "TdsZero": fmt3(tds_at(0)),
        "TdsOne": fmt3(tds_at(1)),
        "TdsTwo": fmt3(tds_at(2)),
        "TdsMax": fmt3(tds_at(limit)),
        "AskTwo": pct(asking(2)),
        "AskThree": pct(asking(3)),
        "MeanQuestions": f"{statistics.mean(r['asked'] for r in rows):.2f}",
    }
    # \hnTasks, \hSolvedTwo, ...: the 180 task IDs that the paper calls a sample of training problems
    macros.update({(prefix + "n" + k[1:] if k.startswith("n") else prefix + k): v for k, v in values.items()})


def turns_analysis(macros: dict[str, str], rounds_path: Path, run_dir: Path) -> None:
    """Metrics for every question limit k = 0..10 from one run with up to ten questions.

    rounds.jsonl is written by round_eval.py: for every task and every k, whether the code the
    submitted algorithm would return under limit k solves the task.
    """
    rows = [json.loads(line) for line in open(rounds_path)]
    benchmark_macros(macros, rows, "t")
    n = len(rows)
    limit = max(len(r["rounds"]) for r in rows) - 1
    table = []
    for k in range(limit + 1):
        solved = [r["rounds"][k]["solved"] for r in rows]
        questions = [r["rounds"][k]["questions"] for r in rows]
        tds_k = sum(s / math.log10(10 + q) for s, q in zip(solved, questions)) / n
        ndcg = 0.0
        for r, q in zip(rows, questions):
            hits = [x == "3" for x in r["ratings"][:q]]
            ideal = sum(math.log(2) / math.log(2 + t) for t in range(q))
            if ideal:
                ndcg += sum(math.log(2) / math.log(2 + t) for t, h in enumerate(hits) if h) / ideal
        asking = sum(r["asked"] >= k for r in rows) if k else 0
        good = sum(len(r["ratings"]) >= k and r["ratings"][k - 1] == "3" for r in rows) if k else 0
        gained = lost = 0
        if k:
            for r in rows:
                before, after = r["rounds"][k - 1]["solved"], r["rounds"][k]["solved"]
                gained += after and not before
                lost += before and not after
        table.append(
            {
                "k": k,
                "solved": sum(solved) / n,
                "tds": tds_k,
                "ndcg": ndcg / n,
                "asking": asking / n,
                "n_asking": asking,
                "good_share": good / asking if asking else 0.0,
                "gained": gained,
                "lost": lost,
                "mean_questions": statistics.mean(questions),
            }
        )
    with open(OUT / "turns.csv", "w") as out:
        out.write("k,solved,tds,ndcg,asking\n")
        for t in table:
            out.write(f"{t['k']},{t['solved']:.4f},{t['tds']:.4f},{t['ndcg']:.4f},{t['asking']:.4f}\n")
    with open(OUT / "turns-detail.csv", "w") as out:
        keys = list(table[0])
        out.write(",".join(keys) + "\n")
        for t in table:
            out.write(",".join(f"{t[x]:.4f}" if isinstance(t[x], float) else str(t[x]) for x in keys) + "\n")

    best = max(table[1:], key=lambda t: t["tds"])
    asked = collections.Counter(r["asked"] for r in rows)
    words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
    macros.update(
        tnTasks=str(n),
        tLimit=str(limit),
        tSolvedZero=pct(table[0]["solved"]),
        tSolvedOne=pct(table[1]["solved"]),
        tSolvedTwo=pct(table[2]["solved"]),
        tSolvedMax=pct(table[limit]["solved"]),
        tTdsZero=fmt3(table[0]["tds"]),
        tTdsOne=fmt3(table[1]["tds"]),
        tTdsTwo=fmt3(table[2]["tds"]),
        tTdsMax=fmt3(table[limit]["tds"]),
        tTdsBest=fmt3(best["tds"]),
        tBestK=words[best["k"]] if best["k"] < len(words) else str(best["k"]),
        tNdcgOne=fmt3(table[1]["ndcg"]),
        tNdcgMax=fmt3(table[limit]["ndcg"]),
        tAskTwo=pct(table[2]["asking"]) if limit >= 2 else "0",
        tAskThree=pct(table[3]["asking"]) if limit >= 3 else "0",
        tNAskTwo=str(table[2]["n_asking"]) if limit >= 2 else "0",
        tNAskMax=str(table[limit]["n_asking"]),
        tMeanQuestions=f"{statistics.mean(r['asked'] for r in rows):.2f}",
        tMedianQuestions=str(int(statistics.median(r["asked"] for r in rows))),
        tStoppedEarly=str(sum(c for q, c in asked.items() if q < limit)),
        tGainedTwo=str(table[2]["gained"]) if limit >= 2 else "0",
        tLostTwo=str(table[2]["lost"]) if limit >= 2 else "0",
        tGainedLater=str(sum(t["gained"] for t in table[3:])),
        tLostLater=str(sum(t["lost"] for t in table[3:])),
        tGainedOne=str(table[1]["gained"]),
        tLostOne=str(table[1]["lost"]),
        # Tasks that fail with the full budget although the code held after some earlier round
        # (k = 0 included) passed the hidden tests: the passing code was written, then replaced.
        tFailedMax=str(sum(not r["rounds"][limit]["solved"] for r in rows)),
        tFailedSolvedEarlier=str(sum(
            not r["rounds"][limit]["solved"] and any(x["solved"] for x in r["rounds"][:limit])
            for r in rows
        )),
    )
    later = [t["tds"] for t in table[2:]]
    macros.update(tTdsLaterMin=fmt3(min(later)), tTdsLaterMax=fmt3(max(later)))
    # Which defects draw a second question (variant files as in Table II).
    index = variant_index()
    seen: collections.Counter = collections.Counter()
    second = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        key = (r["task_id"], squeeze(r["prompt"]))
        names = index[key]
        group = group_of(names[seen[key] % len(names)])
        seen[key] += 1
        second[group][0] += 1
        second[group][1] += r["asked"] >= 2
    macros.update(
        tSecondOriginal=pct(second["original"][1] / second["original"][0]),
        tSecondContra=pct(second["contradictory"][1] / second["contradictory"][0]),
        tSecondCombined=pct(second["combined"][1] / second["combined"][0]),
    )
    metrics = json.load(open(next(run_dir.glob("runs/*/metrics.json"))))
    usage = metrics["operational"]["usage"]
    cost = sum(u["tokens_in"] * 0.40 + u["tokens_out"] * 1.60 for u in usage.values()) / 1e6
    macros.update(tCostRun=f"{cost:.2f}", tCallsPerTask=f"{metrics['operational']['llm_calls_per_task']:.0f}")
    for t in table:
        print(
            f"k={t['k']:2d} solved={t['solved']:.3f} tds={t['tds']:.3f} ndcg={t['ndcg']:.3f} "
            f"asking={t['n_asking']:3d} good={t['good_share']:.2f} +{t['gained']} -{t['lost']}"
        )
    print("questions asked:", sorted(asked.items()), "cost", round(cost, 2))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    macros: dict[str, str] = {}

    ours = load(OURS)
    n = len(ours)
    passes = sum(bool(r["success"]) for r in ours)
    asked = collections.Counter(len(r["clarification_history"]) for r in ours)
    one = [r for r in ours if len(r["clarification_history"]) == 1]
    two = [r for r in ours if len(r["clarification_history"]) == 2]
    first = [r["clarification_history"][0] for r in ours]
    describes = sum(q[0].startswith("About ") for q in first)
    confirmed = sum(bool(AFFIRMATIVE.match(q[3] or "")) for q in first)
    words = [len(h[0].split()) for r in ours for h in r["clarification_history"]]

    board = list(csv.DictReader(open(OFFICIAL / "leaderboard.csv")))
    entries = sorted(
        (r for r in board if r["is_baseline"] != "true"), key=lambda r: -float(r["tds"])
    )
    ours_row = next(r for r in entries if r["algorithm"] == "WSEClarifier")
    second_row = entries[1]
    base = {r["algorithm"]: r for r in board if r["is_baseline"] == "true"}

    macros.update(
        nTasks=str(n),
        nBaseTasks=str(len(set((DATA / "splits" / "validation.txt").read_text().split()))),
        tdsOurs=fmt3(tds(ours)),
        passOurs=pct(passes / n),
        passesOurs=str(passes),
        ndcgOurs=fmt3(float(ours_row["ndcg"])),
        costOurs=f"{float(ours_row['avg_cost_usd']) * 100:.2f}",
        costSecond=f"{float(second_row['avg_cost_usd']) * 100:.2f}",
        rankOurs="first",
        nEntries=str(len(entries)),
        tdsSecond=fmt3(float(second_row["tds"])),
        nameSecond=second_row["algorithm"],
        tdsOkanagan=fmt3(float(base["Okanagan"]["tds"])),
        tdsDirect=fmt3(float(base["LLMClarification"]["tds"])),
        nOneQ=str(asked[1]),
        nTwoQ=str(asked[2]),
        passOneQ=pct(sum(r["success"] for r in one) / len(one)),
        passTwoQ=pct(sum(r["success"] for r in two) / len(two)),
        nDescribe=str(describes),
        nGap=str(n - describes),
        nConfirmed=str(confirmed),
        wordsQuestion=str(round(statistics.median(words))),
        # Validation tasks whose simulated user also knows curated clarifications
        # (data/clarifications.jsonl); training tasks have none.
        nCurated=str(sum(bool(json.loads(line).get("clarifications")) for line in open(DATA / "clarifications.jsonl"))),
    )

    # The simulated user scores every question (QUALITY 3 = meets all five criteria and gets a
    # precise answer, 1 = fails one and gets only a terse hint). Pass rate by the first score.
    good = [r for r in ours if r["clarification_history"][0][2] == "3"]
    poor = [r for r in ours if r["clarification_history"][0][2] == "1"]
    macros.update(
        nFirstGood=str(len(good)),
        nFirstPoor=str(len(poor)),
        passFirstGood=pct(sum(r["success"] for r in good) / len(good)),
        passFirstPoor=pct(sum(r["success"] for r in poor) / len(poor)),
        nAllGood=str(sum(all(h[2] == "3" for h in r["clarification_history"]) for r in ours)),
        hqOurs=pct(sum(all(h[2] == "3" for h in r["clarification_history"]) for r in ours) / n),
        nSecondGood=str(sum(r["clarification_history"][1][2] == "3" for r in two)),
        nFirstPoorOnly=str(sum(len(r["clarification_history"]) == 1 for r in poor)),
        passFirstPoorOnly=pct(
            sum(r["success"] for r in poor if len(r["clarification_history"]) == 1)
            / sum(len(r["clarification_history"]) == 1 for r in poor)
        ),
        nFirstGoodOnly=str(sum(len(r["clarification_history"]) == 1 for r in good)),
        passFirstGoodOnly=pct(
            sum(r["success"] for r in good if len(r["clarification_history"]) == 1)
            / sum(len(r["clarification_history"]) == 1 for r in good)
        ),
    )

    # Ratings against curation. The simulated user can reveal a hidden requirement only where
    # curated clarifications exist. data/clarifications.jsonl and the official results are in the
    # same order; they are joined by line position, because (task_id, prompt) is not unique
    # (Mbpp/850 has two identical prompts with different curation).
    curation = [json.loads(line) for line in open(DATA / "clarifications.jsonl")]
    assert len(curation) == len(ours)
    assert all(c["task_id"] == r["task_id"] and c["prompt"] == r["prompt"] for c, r in zip(curation, ours))
    curated = [bool(c.get("clarifications")) for c in curation]
    first = [r["clarification_history"][0][2] for r in ours]
    plain = [r for r, cur in zip(ours, curated) if not cur]
    poor_curated = [r for r, cur, q in zip(ours, curated, first) if cur and q == "1"]
    good_curated = [r for r, cur, q in zip(ours, curated, first) if cur and q == "3"]
    macros.update(
        nNoCurated=str(len(plain)),
        passNoCurated=pct(sum(r["success"] for r in plain) / len(plain)),
        nFirstPoorNoCurated=str(sum(not cur and q == "1" for cur, q in zip(curated, first))),
        nFirstPoorCurated=str(len(poor_curated)),
        passFirstPoorCurated=pct(sum(r["success"] for r in poor_curated) / len(poor_curated)),
        passFirstGoodCurated=pct(sum(r["success"] for r in good_curated) / len(good_curated)),
    )

    a, b = paired(ours, load(RUNNER_UP))
    # Where it fails: kind of failure and the last answer of the failed tasks.
    failed = [r for r in ours if not r["success"]]
    wrong_value = sum("AssertionError" in (r["test_result"] or "") for r in failed)
    confirms_last = [
        r for r in failed if CONFIRMED.search(r["clarification_history"][-1][3] or "")
    ]
    first_yes = [r for r in ours if AFFIRMATIVE.match(r["clarification_history"][0][3] or "")]
    macros.update(
        nFailed=str(len(failed)),
        nFailedWrongValue=str(wrong_value),
        nFailedError=str(len(failed) - wrong_value),
        nFailedConfirmed=str(len(confirms_last)),
        nFailedCorrected=str(len(failed) - len(confirms_last)),
        nFailedHumanEval=str(sum(r["task_id"].startswith("HumanEval") for r in failed)),
        nFailedMbpp=str(sum(r["task_id"].startswith("Mbpp") for r in failed)),
        nHumanEval=str(sum(r["task_id"].startswith("HumanEval") for r in ours)),
        nMbpp=str(sum(r["task_id"].startswith("Mbpp") for r in ours)),
        passFirstYes=pct(sum(r["success"] for r in first_yes) / len(first_yes)),
    )

    second_rows = load(RUNNER_UP)
    for prefix, name in (("HumanEval", "HE"), ("Mbpp", "MBPP")):
        mine = [r for r in ours if r["task_id"].startswith(prefix)]
        theirs = [r for r in second_rows if r["task_id"].startswith(prefix)]
        macros[f"pass{name}Ours"] = pct(sum(r["success"] for r in mine) / len(mine))
        macros[f"pass{name}Second"] = pct(sum(r["success"] for r in theirs) / len(theirs))

    p = sign_test(a, b)
    macros.update(
        onlyOursSecond=str(a),
        onlySecond=str(b),
        pSecond="p < 0.001" if p < 0.001 else f"p = {p:.3f}",
    )

    # One allowed question: our two runs of the same algorithm with one question, through OpenAI.
    single = [json.load(open(LAB / run / "metrics.json"))["official"] for run in ("g82-v18-full", "g82-v18-full-run2")]
    macros.update(
        tdsOneTurnA=fmt3(single[0]["tds"]),
        tdsOneTurnB=fmt3(single[1]["tds"]),
        passOneTurnA=str(round(single[0]["pass_at_1"] * n)),
        passOneTurnB=str(round(single[1]["pass_at_1"] * n)),
        passOneTurnPctMean=pct(statistics.mean(s["pass_at_1"] for s in single)),
        ndcgOneTurnMean=fmt3(statistics.mean(s["ndcg"] for s in single)),
    )
    pairs = [paired(ours, load_lab(run)) for run in ("g82-v18-full", "g82-v18-full-run2")]
    macros.update(
        onlyTwoA=str(pairs[0][0]),
        onlyOneA=str(pairs[0][1]),
        pTwoA=f"{sign_test(*pairs[0]):.2f}",
        onlyTwoB=str(pairs[1][0]),
        onlyOneB=str(pairs[1][1]),
        pTwoB=f"{sign_test(*pairs[1]):.2f}",
    )
    macros.update(
        tdsGainSecond=fmt3(tds(ours) - statistics.mean(s["tds"] for s in single)),
        costRatio=f"{float(ours_row['avg_cost_usd']) / float(second_row['avg_cost_usd']):.0f}",
    )
    # Official passes that fail once the call wrapper is removed (strip_adapter.py, re-evaluated
    # with the organizers' evaluate_responses.py; summary in adapter/summary.json).
    wrapper = json.load(open(RESULTS / "adapter" / "summary.json"))["depends_on_wrapper"]
    dropped = collections.Counter((d["task_id"], squeeze(d["prompt"])) for d in wrapper)
    without = []
    for r in ours:
        key = (r["task_id"], squeeze(r["prompt"]))
        if r["success"] and dropped[key] > 0:
            dropped[key] -= 1
            r = {**r, "success": False}
        without.append(r)
    macros.update(
        nWrapperOnly=str(len(wrapper)),
        tdsNoWrapper=fmt3(tds(without)),
    )
    lab_two = json.load(open(LAB / "g82-v21-turns2-or" / "metrics.json"))
    macros.update(callsPerTask=f"{lab_two['operational']['llm_calls_per_task']:.0f}")


    # Table: the validation leaderboard, top entries and the organizers' baselines.
    shown = entries[:5]
    rows = []

    def row(label: str, r: dict, bold: bool = False) -> str:
        questions = statistics.mean(
            len(x["clarification_history"] or []) for x in load(RAW[r["algorithm"]])
        )
        cells = [f"{questions:.2f}", fmt3(float(r["tds"])), pct(float(r["pass_at_1"])), fmt3(float(r["ndcg"]))]
        if bold:
            cells = [cells[0]] + [f"\\textbf{{{c}}}" for c in cells[1:3]] + cells[3:]
        return f"{label} & {' & '.join(cells)} \\\\"

    for r in shown:
        mine = r["algorithm"] == "WSEClarifier"
        rows.append(row(r"\textbf{WSEClarifier (ours)}" if mine else r["algorithm"], r, mine))
    rows.append(r"\midrule")
    for key, label in (("Okanagan", "Okanagan"), ("ClarifyGPT", "ClarifyGPT"), ("LLMClarification", "Direct generation")):
        rows.append(row(label, base[key]))
    (OUT / "tab-leaderboard.tex").write_text(
        "% GENERATED by experiments/paper_assets/make_paper_assets.py. Do not edit.\n"
        "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nEntry & Q & TDS & Pass@1 & nDCG \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )

    # Table: pass rate per defect group.
    index = variant_index()
    runs = {
        "direct": by_group(load(BASELINES["direct"]), index),
        "okanagan": by_group(load(BASELINES["okanagan"]), index),
        "second": by_group(load(RUNNER_UP), index),
        "ours": by_group(ours, index),
    }
    labels = [
        ("original", "Original"),
        ("syntax", "Syntax and formatting"),
        ("ambiguous", "Ambiguous or vague"),
        ("incomplete", "Incomplete"),
        ("contradictory", "Contradictory"),
        ("combined", "Combined defects"),
    ]
    macros["nCombined"] = str(runs["ours"]["combined"][0])
    lines = []
    for key, label in labels:
        cells = [pct(runs[r][key][1] / runs[r][key][0]) for r in ("direct", "okanagan", "second", "ours")]
        best = max(range(4), key=lambda i: float(cells[i]))
        cells = [f"\\textbf{{{c}}}" if i == best else c for i, c in enumerate(cells)]
        lines.append(f"{label} & {runs['ours'][key][0]} & {' & '.join(cells)} \\\\")
    (OUT / "tab-groups.tex").write_text(
        "% GENERATED by experiments/paper_assets/make_paper_assets.py. Do not edit.\n"
        "\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\nDefect & $n$ & Direct & Okan. & Next & Ours \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )

    turns_dir = Path(os.environ.get("TURNS_RUN", RESULTS / "turns10"))
    if (turns_dir / "rounds.jsonl").exists():
        turns_analysis(macros, turns_dir / "rounds.jsonl", turns_dir)
    holdout_rounds = RESULTS / "holdout10" / "rounds.jsonl"
    if holdout_rounds.exists():
        holdout_analysis(macros, holdout_rounds)

    with open(OUT / "numbers.tex", "w") as tex:
        tex.write("% GENERATED by experiments/paper_assets/make_paper_assets.py. Do not edit.\n")
        for key, value in macros.items():
            tex.write(f"\\newcommand{{\\{key}}}{{{value}\\xspace}}\n")

    for key, value in macros.items():
        print(f"{key:22s} {value}")
    print(open(OUT / "tab-leaderboard.tex").read())
    print(open(OUT / "tab-groups.tex").read())


if __name__ == "__main__":
    main()

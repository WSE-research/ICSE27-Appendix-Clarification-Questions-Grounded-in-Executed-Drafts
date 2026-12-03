"""Candidate figures for the solution paper, in the house style of the paper-figures skill.

    cd paper && uv run --with matplotlib --with numpy python figs/make_figures.py [rounds.jsonl]

Data (all generated, nothing typed in):
- ../experiments/paper_assets/official/: the organizers' per-task results and leaderboard of the
  validation split (docs/data/ of serval-uni-lu/clarification-competition).
- ../experiments/paper_assets/runs/turns10/: our run of the submitted file with up to ten
  questions; rounds.jsonl from round_eval.py, results.jsonl from the lab runner. A preview path
  can be passed as the first argument while the run is still going.

Writes figs/<name>.pdf and .svg for:
  f1_question_limit   share solved, TDS and nDCG against the number of questions allowed
  f2_cost_tds         TDS against cost per task for every entry of the leaderboard
  f3_answer_length    share solved against the length of the first answer
  f4_selection        how often a correct candidate existed, and how often it was chosen
  f5_round_flips      tasks gained and lost by each further question
  f6_defect_rounds    how many questions each kind of defect draws
"""

from __future__ import annotations

import collections
import csv
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from orx_figstyle import (  # noqa: E402
    BASELINE,
    COLUMN,
    MUTED,
    PALETTE,
    figure,
    fraction_axis,
    label_ends,
    save,
    use_style,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OFFICIAL = ROOT / "organizers" / "official"
RUN = ROOT / "results" / "turns10"
DATA = ROOT / "organizers" / "data"
FIGS = ROOT / "out" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

OURS = "#0072B2"  # WSEClarifier keeps blue in every figure
OTHERS = BASELINE


def squeeze(text: str) -> str:
    return "".join(text.split())


def jsonl(path) -> list[dict]:
    with open(path) as lines:
        return [json.loads(line) for line in lines if line.strip()]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def defect_group(variant: str) -> str:
    name = variant.split("_", 1)[1]
    if name == "original":
        return "Original"
    if "syntax_and_formatting" in name:
        return "Syntax"
    if name.startswith("wu_") and "_and_" in name:
        return "Combined"
    if "contradictory" in name:
        return "Contradictory"
    if "incomplete" in name or "under-specification" in name:
        return "Incomplete"
    return "Ambiguous"


def variant_index() -> dict:
    validation = set((DATA / "splits" / "validation.txt").read_text().split())
    index = collections.defaultdict(list)
    for path in sorted(glob.glob(str(DATA / "humaneval" / "*.jsonl")) + glob.glob(str(DATA / "mbpp" / "*.jsonl"))):
        for row in jsonl(path):
            if row["task_id"] in validation:
                index[(row["task_id"], squeeze(row["prompt"]))].append(Path(path).stem)
    return index


# ---------------------------------------------------------------------------------------------


def holdout_curves(limit: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Solved, TDS and the share asking a k-th question on the train holdout: from its run if it
    exists, else the placeholder."""
    path = ROOT / "results" / "holdout10" / "rounds.jsonl"
    if path.exists():
        rows = jsonl(path)
        n = len(rows)
        ks = range(limit + 1)
        solved = np.array([sum(r["rounds"][k]["solved"] for r in rows) / n for k in ks])
        tds = np.array([sum(r["rounds"][k]["solved"] / math.log10(10 + r["rounds"][k]["questions"]) for r in rows) / n
                        for k in ks])
        asking = np.array([sum(r["asked"] >= k for r in rows) / n for k in ks])
        return solved, tds, asking, False
    estimate = json.load(open(HERE / "PLACEHOLDER_holdout_estimate.json"))
    print("WARNING: Fig. 2 shows the PLACEHOLDER estimate for the train holdout, not data")
    return np.array(estimate["solved"]), np.array(estimate["tds"]), np.array(estimate["asking"]), True


def f1_question_limit(rounds: list[dict]) -> None:
    n = len(rounds)
    limit = len(rounds[0]["rounds"]) - 1
    ks = np.arange(limit + 1)
    solved = np.array([sum(r["rounds"][k]["solved"] for r in rounds) / n for k in ks])
    tds = np.array(
        [sum(r["rounds"][k]["solved"] / math.log10(10 + r["rounds"][k]["questions"]) for r in rounds) / n for k in ks]
    )
    asking = np.array([sum(r["asked"] >= k for r in rounds) / n for k in ks])

    # SciencePlots, IEEE preset (Jonas, 2026-11-20); no LaTeX on the Mac, hence no-latex.
    # Top: solved and TDS, lines are labelled at their right end, and
    # markers after k = 2 are hollow because nothing changes there. Bottom: share of tasks that
    # ask a k-th question (every task asks a first one; k = 0 asks nothing).
    import matplotlib.pyplot as plt
    import scienceplots  # noqa: F401  registers the styles
    from matplotlib.lines import Line2D

    blue, orange = "#0072B2", "#E69F00"
    h_solved, h_tds, h_asking, placeholder = holdout_curves(limit)
    holdout = "training sample (placeholder)" if placeholder else "training sample"  # the paper's term
    dashed = (0, (3, 1.6))
    with plt.style.context(["science", "ieee", "no-latex"]):
        fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.5, 2.75), sharex=True,
                                     gridspec_kw={"height_ratios": [2.3, 1], "hspace": 0.08})
        early = ks <= 2
        handles = []
        for y, h, color, marker, name in ((solved, h_solved, blue, "o", "solved"), (tds, h_tds, orange, "s", "TDS")):
            ax.plot(ks, y, color=color, lw=1.0, ls="-", zorder=3)
            ax.plot(ks[early], y[early], ls="none", marker=marker, ms=3.4, color=color, zorder=4)
            ax.plot(ks[~early], y[~early], ls="none", marker=marker, ms=2.4, mfc="white", mec=color,
                    mew=0.7, zorder=4)
            ax.plot(ks, h, color=color, lw=1.0, ls=dashed, marker=marker, ms=2.4, mfc="white", mec=color,
                    mew=0.7, zorder=2)
            handles.append((Line2D([], [], color=color, lw=1.0, marker=marker, ms=3.4), f"{name}, validation"))
            handles.append((Line2D([], [], color=color, lw=1.0, ls=dashed, marker=marker, ms=2.4, mfc="white",
                                   mec=color, mew=0.7), f"{name}, {holdout}"))
        ax.legend([h for h, _ in handles], [t for _, t in handles], loc="lower right", bbox_to_anchor=(1.0, 0.09),
                  frameon=False, fontsize=6, handlelength=2.4, labelspacing=0.5)
        ax.set_ylim(0.4, 0.92)
        ax.set_yticks(np.arange(0.5, 0.91, 0.1))  # no 0.4 label next to the 1.0 below
        ax.set_ylabel("share or score")

        asked = ks >= 1
        width = 0.36
        bars = (("validation", asking, "#8C8C8C", -width / 2), (holdout, h_asking, "#D4D4D4", width / 2))
        small = ks >= 5  # too short to read, so the shares are written above them, vertically, on one line
        label_y = max(asking[small].max(), h_asking[small].max()) + 0.04
        for name, values, color, shift in bars:
            bx.bar(ks[asked] + shift, values[asked], width=width, color=color, edgecolor="#606060", lw=0.4,
                   label=name)
            for k in ks[small]:
                bx.text(k + shift, label_y, f"{values[k] * 100:.1f}%", fontsize=5, color="#505050",
                        ha="center", va="bottom", rotation=90)
        bx.legend(loc="upper right", frameon=False, fontsize=6, handlelength=1.2)
        bx.set_ylim(0, 1.15)  # headroom so the bar at k = 1 does not touch the frame
        bx.set_yticks([0, 0.5, 1.0])
        bx.set_ylabel("asking a\n$k$-th question")
        bx.set_xlim(-0.5, limit + 0.5)
        bx.set_xticks(ks)
        bx.xaxis.set_minor_locator(plt.NullLocator())
        bx.tick_params(axis="x", direction="out")  # inward ticks would cut into the short bars
        bx.set_xlabel("questions allowed $k$")
        for a in (ax, bx):
            a.grid(True, axis="y", color="#E0E0E0", lw=0.5)
            a.grid(False, axis="x")
            a.set_axisbelow(True)
            a.spines["right"].set_visible(False)
            a.spines["top"].set_visible(False)
            a.tick_params(which="both", top=False, right=False)
        fig.align_ylabels([ax, bx])
        fig.tight_layout(pad=0.2, h_pad=0.4)
        for ext in ("pdf", "svg"):
            fig.savefig(FIGS / f"f1_question_limit.{ext}")
        plt.close(fig)


def f2_cost_tds() -> None:
    board = list(csv.DictReader(open(OFFICIAL / "leaderboard.csv")))
    fig, ax = figure(width=COLUMN, ratio=0.72)
    for r in board:
        cost = float(r["avg_cost_usd"]) * 100
        tds = float(r["tds"])
        mine = r["algorithm"] == "WSEClarifier"
        base = r["is_baseline"] == "true"
        ax.scatter(
            cost, tds, s=28 if mine else 14, zorder=3,
            marker="o" if not base else "s",
            color=OURS if mine else ("white" if base else OTHERS),
            edgecolor=OURS if mine else BASELINE, linewidth=0.8,
        )
        if mine:
            ax.annotate("WSEClarifier", (cost, tds), xytext=(5, -3), textcoords="offset points", fontsize=7.5, color=OURS)
    ax.scatter([], [], marker="o", color=OTHERS, s=14, label="other entries")
    ax.scatter([], [], marker="s", color="white", edgecolor=BASELINE, s=14, label="organizers' baselines")
    ax.set_xscale("log")
    ax.set_xlabel("cost per task in US cents (log, lower is better)")
    ax.set_ylabel("TDS (higher is better)")
    ax.grid(True, axis="both")
    ax.legend(loc="lower right", frameon=False)
    save(fig, str(FIGS / "f2_cost_tds"))


def f3_answer_length() -> None:
    rows = jsonl(OFFICIAL / "wse_clarifier_results.jsonl")
    lengths = np.array([len(r["clarification_history"][0][3].split()) for r in rows])
    solved = np.array([bool(r["success"]) for r in rows])
    cuts = np.quantile(lengths, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(lengths, cuts, right=True)
    centres, rates, lows, highs = [], [], [], []
    for b in range(5):
        mask = bins == b
        k, n = int(solved[mask].sum()), int(mask.sum())
        lo, hi = wilson(k, n)
        centres.append(float(np.median(lengths[mask])))
        rates.append(k / n)
        lows.append(lo)
        highs.append(hi)
    fig, ax = figure(width=COLUMN, ratio=0.62)
    ax.fill_between(centres, lows, highs, color=OURS, alpha=0.18, linewidth=0)
    ax.plot(centres, rates, marker="o", color=OURS)
    ax.set_xlabel("words in the first answer (median per fifth)")
    ax.set_ylabel("share of tasks solved")
    fraction_axis(ax, full=False)
    ax.set_ylim(0.7, 1.0)
    save(fig, str(FIGS / "f3_answer_length"))


def f4_selection(results: list[dict]) -> None:
    """Last round: was some written candidate correct, and was the chosen one correct?"""
    groups = {"HumanEval": [0, 0, 0], "MBPP": [0, 0, 0]}
    for r in results:
        cands = r.get("candidate_correct") or {}
        dataset = "HumanEval" if r["task_id"].startswith("HumanEval") else "MBPP"
        any_ok = any(cands.values()) if cands else bool(r["success"])
        if r["success"]:
            groups[dataset][0] += 1
        elif any_ok:
            groups[dataset][1] += 1
        else:
            groups[dataset][2] += 1
    labels = ["chosen candidate correct", "a correct candidate was not chosen", "no candidate correct"]
    colors = [PALETTE["green"], PALETTE["orange"], PALETTE["red"]]
    fig, ax = figure(width=COLUMN, ratio=0.62)
    x = np.arange(len(groups))
    width = 0.26
    for i, (label, color) in enumerate(zip(labels, colors)):
        values = [groups[g][i] / max(sum(groups[g]), 1) for g in groups]
        ax.bar(x + (i - 1) * width, values, width=width, color=color, label=label)
    ax.set_xticks(x, list(groups))
    ax.set_ylabel("share of tasks")
    fraction_axis(ax)
    ax.legend(loc="upper right", frameon=False)
    save(fig, str(FIGS / "f4_selection"))


def f5_round_flips(rounds: list[dict]) -> None:
    limit = len(rounds[0]["rounds"]) - 1
    ks = np.arange(1, limit + 1)
    gained = [sum(r["rounds"][k]["solved"] and not r["rounds"][k - 1]["solved"] for r in rounds) for k in ks]
    lost = [sum(r["rounds"][k - 1]["solved"] and not r["rounds"][k]["solved"] for r in rounds) for k in ks]
    fig, ax = figure(width=COLUMN, ratio=0.62)
    ax.bar(ks, gained, width=0.6, color=PALETTE["green"], label="solved only after this question")
    ax.bar(ks, [-v for v in lost], width=0.6, color=PALETTE["red"], label="solved before, lost after it")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(ks)
    ax.set_xlabel("question number")
    ax.set_ylabel("tasks")
    ax.yaxis.set_major_formatter(lambda v, _: f"{abs(int(v))}")
    ax.legend(loc="upper right", frameon=False)
    save(fig, str(FIGS / "f5_round_flips"))


def f6_defect_rounds(rounds: list[dict]) -> None:
    index = variant_index()
    seen = collections.Counter()
    by = collections.defaultdict(list)
    for r in rounds:
        key = (r["task_id"], squeeze(r["prompt"]))
        names = index.get(key) or ["x_original"]
        variant = names[seen[key] % len(names)]
        seen[key] += 1
        by[defect_group(variant)].append(r["asked"])
    order = ["Original", "Syntax", "Ambiguous", "Incomplete", "Contradictory", "Combined"]
    order = [g for g in order if by[g]]
    fig, ax = figure(width=COLUMN, ratio=0.62)
    x = np.arange(len(order))
    width = 0.27
    for i, (threshold, color) in enumerate(((2, PALETTE["cyan"]), (3, OURS), (5, PALETTE["black"]))):
        ax.bar(x + (i - 1) * width, [sum(a >= threshold for a in by[g]) / len(by[g]) for g in order],
               width=width, color=color, label=f"at least {threshold} questions")
    short = {"Original": "orig.", "Syntax": "syntax", "Ambiguous": "ambig.", "Incomplete": "incompl.",
             "Contradictory": "contra.", "Combined": "comb."}
    ax.set_xticks(x, [short[g] for g in order])
    ax.set_ylabel("share of tasks")
    fraction_axis(ax)
    ax.legend(loc="upper left", frameon=False)
    save(fig, str(FIGS / "f6_defect_rounds"))


def main() -> None:
    use_style()
    f2_cost_tds()
    f3_answer_length()
    rounds_path = Path(sys.argv[1]) if len(sys.argv) > 1 else RUN / "rounds.jsonl"
    if rounds_path.exists():
        rounds = jsonl(rounds_path)
        results = jsonl(rounds_path.parent / "results.jsonl") if (rounds_path.parent / "results.jsonl").exists() else jsonl(
            next(rounds_path.parent.glob("runs/*/results.jsonl"))
        )
        print(f"run data: {len(rounds)} tasks from {rounds_path}")
        f1_question_limit(rounds)
        f4_selection(results)
        f5_round_flips(rounds)
        f6_defect_rounds(rounds)


if __name__ == "__main__":
    main()

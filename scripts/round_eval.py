"""Evaluate, for every task of a run with up to K questions, the code WSEClarifier would return
under every smaller limit k = 0..K. This is how results/*/rounds.jsonl was made.

Why one run suffices: the submitted algorithm decides to ask again only from what happened so
far (`env.can_ask()` and the disagreement of its candidates), never from how many questions are
left. A run with limit k is therefore the first k rounds of the run with limit K, and the code
it returns is the code chosen after round min(k, questions asked).

The run logs every intermediate code version in its `trace`, but as raw code. The submitted
file returns `finish(code)`, which adds the import prelude, the call wrapper and a lowercase
alias, so this script rebuilds exactly that string for every round and evaluates it with the
organizers' evaluator, as the official run does.

Needs a checkout of the organizers' harness with its dependencies installed and Docker running
(the evaluator executes the code in a container):

    python scripts/round_eval.py <harness checkout> \
        results/turns10/runs/g83-submitted-turns10-or/results.jsonl turns10-rounds.jsonl val
    python scripts/round_eval.py <harness checkout> \
        results/holdout10/runs/g84-holdout-turns10-submitted-openrouter/results.jsonl \
        holdout10-rounds.jsonl train
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ALGORITHM = Path(__file__).resolve().parent.parent / "algorithm" / "wse_clarifier.py"
LIMIT = 10
SPLITS = {"train": "train.txt", "val": "validation.txt"}


def load_algorithm():
    spec = importlib.util.spec_from_file_location("submitted", ALGORITHM)
    module = importlib.util.module_from_spec(spec)
    sys.modules["submitted"] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def code_after(trace: list[dict], k: int, asked: int) -> tuple[int | None, str | None]:
    """The version and code the algorithm holds after round min(k, asked)."""
    target = min(k, asked)
    chosen = None
    for event in trace:
        if event.get("kind") in ("generate", "update", "selection") and event.get("code"):
            if event.get("round", 0) <= target:
                chosen = event
    return (chosen["version"], chosen["code"]) if chosen else (None, None)


def main(harness: str, results_path: str, out_path: str, split: str = "val") -> None:
    sys.path.insert(0, os.path.abspath(harness))
    from clarify.data import load_split
    from clarify.runtime import init_evalplus_evaluator

    module = load_algorithm()
    algorithm = module.WSEClarifier()
    examples = load_split(os.path.join(harness, "data", "splits", SPLITS[split]))
    benchmark = {(e["task_id"], e["prompt"]): e for e in examples}
    evaluator = init_evalplus_evaluator(examples)
    rows = [json.loads(line) for line in open(results_path)]

    def one(row: dict) -> dict:
        example = benchmark[(row["task_id"], row["prompt"])]
        task = module.Task.from_problem(example)
        instance = evaluator.partial(example)
        asked = len(row["clarification_history"] or [])
        cache: dict[str, bool] = {}
        rounds = []
        for k in range(LIMIT + 1):
            version, code = code_after(row.get("trace") or [], k, asked)
            returned = algorithm.finish(task, code)
            digest = hashlib.sha1(returned.encode()).hexdigest()
            if digest not in cache:
                try:
                    ok, _ = instance.evaluate(None, returned)
                except Exception:
                    ok = False
                cache[digest] = bool(ok)
            rounds.append({"k": k, "questions": min(k, asked), "version": version, "solved": cache[digest]})
        return {
            "task_id": row["task_id"],
            "prompt": row["prompt"],
            "asked": asked,
            "ratings": [h[2] for h in row["clarification_history"] or []],
            "final_success": row["success"],
            "rounds": rounds,
        }

    with ThreadPoolExecutor(max_workers=8) as pool, open(out_path, "w") as out:
        for i, result in enumerate(pool.map(one, rows), 1):
            out.write(json.dumps(result) + "\n")
            if i % 50 == 0:
                print(f"{i}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])

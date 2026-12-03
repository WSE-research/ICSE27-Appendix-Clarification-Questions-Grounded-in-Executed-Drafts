"""Evaluate, for every task of a run with up to K questions, the code WSEClarifier would return
under every smaller limit k = 0..K.

Why one run suffices: the submitted algorithm decides to ask again only from what happened so
far (`env.can_ask()` and the disagreement of its candidates), never from how many questions are
left. A run with limit k is therefore the first k rounds of the run with limit K, and the code
it returns is the code chosen after round min(k, questions asked).

The runner already evaluates every intermediate code version, but as raw code. The submitted
file returns `finish(code)`, which adds the import prelude, the call wrapper and a lowercase
alias, so this script rebuilds exactly that string for every round and evaluates it with the
organizers' evaluator, as the official run does.

Runs inside the lab image (clarification-lab:local-litellm):

    docker run --rm -v <runs>:/runs -v <this file>:/opt/lab/round_eval.py:ro \
        -v <submitted file>:/opt/lab/lab/algorithms/wse_clarifier_submitted_d8c2047.py:ro \
        clarification-lab:local-litellm python -u /opt/lab/round_eval.py \
        /runs/turns10/runs/g83-submitted-turns10-or/results.jsonl /runs/turns10/rounds.jsonl

A third argument selects the split (default val; the train holdout uses train).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from lab import sandbox
from lab.runner import evaluator_for, load_benchmark

# Same code execution as the run itself: subprocesses instead of the SDK's Docker calls.
sandbox.install()

UPSTREAM = os.environ.get("UPSTREAM_DIR", "/opt/upstream")
ALGORITHM = "/opt/lab/lab/algorithms/wse_clarifier_submitted_d8c2047.py"
LIMIT = 10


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


def main(results_path: str, out_path: str, split: str = "val") -> None:
    module = load_algorithm()
    algorithm = module.WSEClarifier()
    benchmark = {(e["task_id"], e["prompt"]): e for e in load_benchmark(UPSTREAM, split)}
    evaluator = evaluator_for(split, list(benchmark.values()))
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
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "val")

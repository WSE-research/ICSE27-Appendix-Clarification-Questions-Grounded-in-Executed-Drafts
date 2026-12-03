"""Draw the paper's holdout from the train split, composed like the validation split.

    python -I results/holdout/make_holdout.py

Needs the organizers' data (scripts/fetch_organizers.sh) and the evalplus package.

Rules, and why:

1. Population: the whole official train split (1,048 task IDs), which is disjoint from the
   validation split.
2. Unit: the task ID. All variants of a problem go in together, as in the validation split,
   so no problem appears in the sample with only some of its defects.
3. Strata: the validation split has 90 task IDs, 30 from HumanEval, 29 from MBPP with EvalPlus
   tests (MBPP+), and 31 from MBPP whose hidden tests are the original MBPP asserts. The
   sample keeps these three strata in the same proportion, because the benchmark sets the
   kind of task and the test source sets how strict "solved" is.
4. Size: twice the validation split (180 task IDs), so that the standard error of a share of
   solved tasks is about 1/sqrt(2) of the validation split's.
5. Fixed in advance: a fixed seed, and the manifest records the hashes of the inputs and of
   the sample, so the sample cannot be redrawn after seeing results.

Writes results/holdout/paper_holdout.txt (task IDs) and results/holdout/manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from evalplus.data import get_mbpp_plus

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPLITS = ROOT / "organizers" / "data" / "splits"
SEED = 20261120
FACTOR = 2


def ids(path: Path) -> set[str]:
    return set(path.read_text().split())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(task_id: str) -> tuple[str, int]:
    dataset, number = task_id.split("/", 1)
    return dataset, int(number)


def stratum(task_id: str, mbpp_plus: set[str]) -> str:
    if task_id.startswith("HumanEval"):
        return "humaneval"
    return "mbpp_plus" if task_id in mbpp_plus else "mbpp_original"


def main() -> None:
    train, validation = ids(SPLITS / "train.txt"), ids(SPLITS / "validation.txt")
    assert not train & validation
    mbpp_plus = set(get_mbpp_plus())

    population: dict[str, list[str]] = {"humaneval": [], "mbpp_plus": [], "mbpp_original": []}
    for task_id in sorted(train, key=key):
        population[stratum(task_id, mbpp_plus)].append(task_id)
    in_validation = {s: sum(stratum(t, mbpp_plus) == s for t in validation) for s in population}

    rng = random.Random(SEED)
    sample = {s: sorted(rng.sample(population[s], FACTOR * n), key=key) for s, n in in_validation.items()}

    holdout = sorted((t for group in sample.values() for t in group), key=key)
    (HERE / "paper_holdout.txt").write_text("\n".join(holdout) + "\n")
    manifest = {
        "seed": SEED,
        "factor": FACTOR,
        "population": {s: len(v) for s, v in population.items()},
        "validation": in_validation,
        "holdout": {s: len(v) for s, v in sample.items()},
        "inputs_sha256": {p.name: sha(p) for p in (SPLITS / "train.txt", SPLITS / "validation.txt")},
        "holdout_sha256": sha(HERE / "paper_holdout.txt"),
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("population", "validation", "holdout")}, indent=1))


if __name__ == "__main__":
    main()

# Replication Package: WSEClarifier, Clarification Questions Grounded in Executed Drafts

This is the replication package for the solution paper *WSEClarifier: Clarification Questions Grounded in Executed Drafts*, written by team WiSE for the Clarification Challenge of the ICSE 2027 Competition Track. Every number, table and figure of the paper can be regenerated from the stored results in about two seconds, **without an API key and without running any model**.

WSEClarifier writes five drafts of the requested function, runs them, and asks the simulated user whether the best draft's results on a few calls are what the user intends. It turns the answer into executable checks, ranks newly written candidates by them, and asks a second question only while the candidates still behave differently. It ranked first in the organizers' validation run and ninth on their private test, for which the organizers had replaced the simulated user and revised its rating rules. The paper traces that drop to the closing sentence of the question.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
sh scripts/reproduce.sh
```

On the first run, `scripts/fetch_organizers.sh` clones the organizers' repository into `organizers/` (see [The Organizers' Data](#the-organizers-data)). The macros and tables land in `out/generated/`, the figures in `out/figs/`. Python 3.15 is the tested version. The macros need only the standard library. The figures need the packages in `requirements.txt`.

To compare the output with a copy of the paper's LaTeX sources:

```bash
python -I scripts/check_against_paper.py <paper sources>
```

The check compares every macro and table file line by line, leaving out the first comment line, which names the generating script and so differs between the paper's copy and this package. It compares the figure as SVG without the ids and the date that matplotlib writes.

## What the Generator Rebuilds

| Artifact | Paper | Script | Output |
|---|---|---|---|
| Validation results, cost, and the run with up to ten questions | Sections II, V | `make_paper_assets.py` | `generated/numbers.tex` |
| Table I, the private leaderboard, and the drop from validation | Sections V, VI | `private_results.py` | `generated/private.tex`, `generated/tab-private.tex` |
| Table II and the private test logs, split by the rating of the first question | Section VI-A, VI-B | `test_logs.py` | `generated/testlogs.tex`, `generated/tab-user.tex` |
| The winner's replay, the re-rating with the winner's closing sentence, and the TDS estimate | Sections VI-B, VI-C | `replay_macros.py` | `generated/replay.tex` |
| Figure 2, solved share and TDS for up to ten questions | Section V-B | `make_figures.py` | `figs/f1_question_limit.{pdf,svg}` |

Figure 1, the overview of the system, is drawn in TikZ in the paper and not generated. `make_paper_assets.py` and `make_figures.py` also write tables and figures of earlier drafts that the paper no longer includes.

## Directory Structure

```
├── requirements.txt           # what the figures need
├── algorithm/
│   └── wse_clarifier.py       # the submitted algorithm, as it is in the organizers' repository
├── scripts/
│   ├── reproduce.sh           # every number, table and figure of the paper
│   ├── fetch_organizers.sh    # the organizers' published data, pinned to one commit
│   ├── check_against_paper.py # regenerated files against the paper's sources
│   ├── make_paper_assets.py, private_results.py, test_logs.py, replay_macros.py, make_figures.py
│   ├── orx_figstyle.py        # figure style and print-size audit
│   ├── round_eval.py          # how results/*/rounds.jsonl was made (needs the organizers' harness and Docker)
│   ├── replay_run.sh          # the winner's replay on the private test (needs an API key)
│   └── replay_rate.py         # the re-rating of our first questions (needs an API key)
└── results/
    ├── private_test/          # the organizers' log of our submitted file on the private test
    ├── winner_replay/         # the winner replayed on the private test, and the re-rated questions
    ├── lab/                   # our own validation runs of the submitted algorithm
    ├── turns10/               # the submitted algorithm with up to ten questions, validation split
    ├── holdout10/             # the same on 180 training problems (the paper's training sample)
    ├── holdout/               # how the training sample was drawn, and its task ids
    └── adapter/               # a note on the algorithm's wrapper, read by make_paper_assets.py
```

## Our Results

| Folder | What it holds | Source |
|---|---|---|
| `results/private_test/` | 4,242 runs: 1,414 tasks of the private test split, three runs each, with every question, the user's rating and answer, and whether the hidden tests passed | sent to each team by the organizers |
| `results/winner_replay/win_*.jsonl.gz` | the winner, AssumptionDrivenClarification, run once on every private task with the test settings | our replay, through OpenRouter |
| `results/winner_replay/rated.jsonl.gz` | our first read-back questions of the first private test run, rated again by the new user, once unchanged and once with the winner's closing sentence | our re-rating, through OpenRouter |
| `results/lab/` | the submitted algorithm on the 770 validation tasks, twice with one question and once with two | our runs |
| `results/turns10/`, `results/holdout10/` | the submitted algorithm with up to ten questions, with the code after every question | our runs |

Each entry of `clarification_history` in the logs is `[question, requirement id or "none", rating 1 to 3, answer]`.

## The Organizers' Data

The task data, the per-task results of every entry on the validation split, and both leaderboards come from the organizers' repository, [serval-uni-lu/clarification-competition](https://github.com/serval-uni-lu/clarification-competition), at commit `3611715`. This package does not copy them. `scripts/fetch_organizers.sh` clones the repository into `organizers/harness/`, which git ignores, checks out that commit, and collects the result files in `organizers/official/`.

## Running the System Yourself

The same repository holds the organizers' harness. It runs an entry against the simulated user, executes the returned code in a sandbox and scores it. The private test split, the revised rating rules and the new user's prompts were released with commit `dcddf26` on 2026-12-02. A complete rerun needs a checkout of that commit or a later one, Docker for the sandbox, and an OpenRouter key in `OPENROUTER_API_KEY`.

The submitted algorithm ships with the harness as `clarify/algorithms/wse_clarifier.py` and is also in `algorithm/` here. The private test used `openrouter/openai/gpt-4.1-mini` as the coding model, `openrouter/openai/gpt-6-luna` as the simulated user, `--refuse_low_quality_questions True`, and two allowed questions for our entry, one for the winner. `scripts/replay_run.sh` runs one entry this way:

```bash
sh scripts/replay_run.sh <harness checkout> win clarify/algorithms/assumption_driven_clarification.py 1
sh scripts/replay_run.sh <harness checkout> ours clarify/algorithms/wse_clarifier.py 2
```

`scripts/replay_rate.py` repeats the re-rating of our first questions. The winner's replay together with the re-rating cost about 4.40 USD on OpenRouter. One pass of our own entry over the private test would cost about 11 USD, judging by the costs in the organizers' log.

## License

The code and our results are released under the MIT license (see `LICENSE`). `scripts/orx_figstyle.py` comes from [alphaXiv OpenResearch](https://github.com/alphaXiv/OpenResearch) and keeps its MIT license (`scripts/LICENSE-orx_figstyle.txt`). The organizers' data and harness are under their own MIT license and are not part of this repository.

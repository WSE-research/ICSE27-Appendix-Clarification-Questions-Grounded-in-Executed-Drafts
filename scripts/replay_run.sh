#!/bin/sh
# Replay one algorithm on the private test split with the organizers' harness and their test settings.
# usage: scripts/replay_run.sh <harness checkout> <name> <algorithm path inside the harness> <questions allowed>
# The harness is github.com/serval-uni-lu/clarification-competition (see README). Needs OPENROUTER_API_KEY.
set -e
harness=$1; name=$2; algo=$3; turns=$4
out=$(cd "$(dirname "$0")/.." && pwd)/out/replay; mkdir -p "$out"
cd "$harness"
python generate_responses.py "$algo" --split data/splits/test.txt --clarification_path data/clarifications_test.jsonl \
  --output_path "$out/${name}_gen.jsonl" --max_workers 12 --max_clarification_turns "$turns" --num_samples 1 \
  --refuse_low_quality_questions True \
  --language_model openrouter/openai/gpt-4.1-mini --clarification_model openrouter/openai/gpt-6-luna
python evaluate_responses.py --split data/splits/test.txt --max_workers 12 --output_path "$out/${name}_results.jsonl" \
  --generation_path "$out/${name}_gen.jsonl" --force_rerun

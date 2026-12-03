#!/bin/sh
# Regenerates every number, table and figure of the paper into out/. No API key needed.
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
[ -d organizers/official ] || sh scripts/fetch_organizers.sh
python -I scripts/make_paper_assets.py > out.log 2>&1 || { cat out.log; exit 1; }
python -I scripts/private_results.py organizers/harness >> out.log 2>&1
python -I scripts/test_logs.py organizers/harness >> out.log 2>&1
python -I scripts/replay_macros.py >> out.log 2>&1
python -I scripts/make_figures.py >> out.log 2>&1
mv out.log out/generate.log
echo "written to out/generated/ and out/figs/"

#!/bin/sh
# Fetches the organizers' published data that the generators read: the task data and the per-task
# results of every entry on the validation split, the public and the private leaderboard.
# Everything comes from github.com/serval-uni-lu/clarification-competition at commit 3611715.
# The checkout lands in organizers/harness/ (not part of this repository).
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
dest=$root/organizers
commit=3611715
if [ ! -d "$dest/harness/.git" ]; then
  git clone --quiet https://github.com/serval-uni-lu/clarification-competition "$dest/harness"
fi
git -C "$dest/harness" checkout --quiet "$commit"
rm -rf "$dest/official" "$dest/data"
mkdir -p "$dest/official"
cp "$dest/harness/docs/data/raw/"*.jsonl "$dest/official/"
cp "$dest/harness/docs/data/leaderboard.csv" "$dest/official/"
ln -s harness/data "$dest/data"
echo "organizers' data at $commit in $dest"

#!/bin/bash
# Measures: whether the Mac host tests of the newest port work pass on a real Apple chip (GitHub's Macs are virtual and have no Neural Engine or ray-tracing hardware).
# Branches: kali113/hayt ab/everything, ab/new-mfg (3x/4x Redstone), ab/more-pic. Needs git, Xcode command line tools, rustup.
# Takes about 30 minutes (estimate). Never starts the game, asks nothing. Exit 1 if any branch fails.
set -uo pipefail
DIR="$HOME/hayt-mac-batch/scout"
mkdir -p "$DIR" && cd "$DIR" || exit 1
[ -d hayt ] || git clone -q https://github.com/kali113/hayt hayt || exit 1
git -C hayt fetch -q origin || exit 1
bad=0
for branch in ab/everything ab/new-mfg ab/more-pic; do
  echo "== $branch"
  git -C hayt checkout -q --detach "origin/$branch" || { echo "FAILED to check out"; bad=1; continue; }
  (cd hayt && CARGO_TARGET_DIR="$DIR/target" sh tools/tests/run-host.sh > "$DIR/${branch#ab/}.log" 2>&1) \
    && echo "passed" || { echo "FAILED, last lines:"; tail -25 "$DIR/${branch#ab/}.log"; bad=1; }
done 2>&1 | tee "$DIR/result.txt"
grep -q FAILED "$DIR/result.txt" && bad=1
exit $bad

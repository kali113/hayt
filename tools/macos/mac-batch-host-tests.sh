#!/bin/bash
# Measures: whether the Mac host tests of the newest port work pass on a real Apple chip (GitHub's Macs are virtual and have no Neural Engine or ray-tracing hardware).
# Branches: kali113/hayt ab/everything-next (safe finds, not yet built on any Mac), ab/everything-risky, ab/new-mfg, ab/more-pic. Needs git, Xcode command line tools, rustup.
# Takes about 40 minutes (estimate). Never starts the game, asks nothing. Exit 1 if any branch fails.
set -uo pipefail
DIR="$HOME/hayt-mac-batch/scout"
mkdir -p "$DIR" && cd "$DIR" || exit 1
[ -d hayt ] || git clone -q https://github.com/kali113/hayt hayt || exit 1
git -C hayt fetch -q origin || exit 1
# `prepare` only downloads. Branch names as arguments run just those.
[ "${1-}" = prepare ] && exit 0
branches=${*:-ab/everything-next ab/everything-risky ab/new-mfg ab/more-pic}
: > "$DIR/failed.txt"
bad=0
# Some tests compile Metal shaders, which needs Xcode's separate Metal Toolchain.
xcrun -f metal >/dev/null 2>&1 || echo "No Metal Toolchain (those tests will fail). Get it with: xcodebuild -downloadComponent MetalToolchain"
for branch in $branches; do
  echo "== $branch"
  git -C hayt checkout -q --detach "origin/$branch" || { echo "FAILED to check out"; echo "$branch" >> "$DIR/failed.txt"; continue; }
  (cd hayt && env -u CARGO_TARGET_DIR sh tools/tests/run-host.sh > "$DIR/${branch#ab/}.log" 2>&1) \
    && echo "passed" || { echo "FAILED, last lines:"; tail -25 "$DIR/${branch#ab/}.log"; echo "$branch" >> "$DIR/failed.txt"; }
done 2>&1 | tee "$DIR/result.txt"
grep -q FAILED "$DIR/result.txt" && bad=1
exit $bad

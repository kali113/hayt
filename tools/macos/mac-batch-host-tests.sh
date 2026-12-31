#!/bin/bash
# The Mac host tests of the branches that have not run on a real chip, one branch per call so that they can run side by side.
# Needs git, Xcode command line tools, rustup. Never starts the game, asks nothing. Exit 1 if the branch fails.
#   prepare BRANCH...  downloads and checks out every branch (one at a time).
#   BRANCH             runs that branch's tests.
set -uo pipefail
DIR="$HOME/hayt-mac-batch/scout"
tree() { echo "$DIR/wt/${1#ab/}"; }
if [ "${1-}" = prepare ]; then
    shift
    mkdir -p "$DIR/wt" && cd "$DIR" || exit 1
    [ -d hayt ] || git clone -q https://github.com/kali113/hayt hayt || exit 1
    git -C hayt fetch -q --prune origin || exit 1
    git -C hayt worktree prune
    for branch in "$@"; do
        t=$(tree "$branch")
        rm -f "$t.ready"
        git -C hayt rev-parse -q --verify "origin/$branch" > /dev/null || { echo "$branch is not on the fork"; continue; }
        if [ -e "$t/.git" ]; then
            git -C "$t" checkout -q --force --detach "origin/$branch" || continue
        else
            git -C hayt worktree add -q --force --detach "$t" "origin/$branch" || continue
        fi
        # One at a time, so that two builds never install a toolchain at once.
        (cd "$t" && cargo --version > /dev/null) || continue
        : > "$t.ready"
        echo "$branch at $(git -C "$t" rev-parse --short HEAD)"
    done
    exit 0
fi
branch=${1?branch}
t=$(tree "$branch")
[ -e "$t.ready" ] || { echo "error: $branch was not checked out"; exit 1; }
cd "$t" || exit 1
echo "$branch at $(git rev-parse --short HEAD)"
# Some tests compile Metal shaders, which needs Xcode's separate Metal Toolchain.
xcrun -f metal > /dev/null 2>&1 || echo "No Metal Toolchain (those tests will fail). Get it with: xcodebuild -downloadComponent MetalToolchain"
env -u CARGO_TARGET_DIR sh tools/tests/run-host.sh

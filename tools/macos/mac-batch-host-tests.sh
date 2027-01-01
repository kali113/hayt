#!/bin/bash
# The Mac host tests of the branches that have not run on a real chip, side by side. It takes the setup and the test list
# from each branch's tools/tests/run-host.sh. Needs git, Xcode command line tools, rustup. Never starts the game.
#   prepare BRANCH...  downloads and checks out every branch (one at a time).
#   side BRANCH        setup, then every test that does not measure time, several at once.
#   crates BRANCH      the Rust tests of every crate, on this Mac's own processor and graphics chip.
#   With test paths after BRANCH, side and alone run only those: a branch whose other tests another branch covers.
#   alone BRANCH       the tests that measure speed and the ones that failed, one at a time. Exit 1 if one fails.
set -uo pipefail
DIR="$HOME/hayt-mac-batch/scout"
# Tests that report speeds: a busy Mac would skew the numbers. Every other test only passes or fails, so it runs
# beside the rest, and runs again alone if it failed.
TIMED="neural-bench"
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
        # One at a time, so that no build later waits for another's toolchain install or download.
        (cd "$t" && cargo --version > /dev/null && cargo fetch -q) || continue
        : > "$t.ready"
        echo "$branch at $(git -C "$t" rev-parse --short HEAD)"
    done
    exit 0
fi

mode=${1?side, alone or crates}
branch=${2?branch}
shift 2
only="$*"
t=$(tree "$branch")
out="$t.out"
[ -e "$t.ready" ] || { echo "error: $branch was not checked out"; exit 1; }
cd "$t" || exit 1
echo "$branch at $(git rev-parse --short HEAD)"

if [ "$mode" = crates ]; then
    # A log outside $out, which "side" on the same branch removes.
    # Some tests write files with fixed names in the temporary folder, so branches testing side by side need one each.
    own=$(mktemp -d "${TMPDIR:-/tmp}/b.XXXXXX") || exit 1
    TMPDIR="$own" env -u CARGO_TARGET_DIR cargo test --workspace --locked --no-fail-fast > "$t.crates.log" 2>&1
    rc=$?
    rm -rf "$own"
    grep -E "FAILED|panicked at|^error|could not compile" "$t.crates.log" | head -40
    echo "test programs that passed: $(grep -c '^test result: ok' "$t.crates.log")"
    exit $rc
fi

tests=$(sed -n '/^for test_script in/,/^do$/p' tools/tests/run-host.sh | grep -o 'tools/tests/[A-Za-z0-9._-]*\.sh')
[ -z "$only" ] || tests=$only
[ -n "$tests" ] || { echo "error: no test list in run-host.sh"; exit 1; }

timed() {
    case " $(echo $TIMED) " in
    *" $(basename "$1" .sh) "*) return 0 ;;
    esac
    return 1
}

# One test, with its output in a log of its own. A failure is noted in failed.txt.
one() {
    log="$out/$(basename "$1" .sh).log"
    start=$(date +%s)
    sh "$1" > "$log" 2>&1 || echo "$1" >> "$out/failed.txt"
    echo "$(($(date +%s) - start)) s $(basename "$1")" >> "$out/times.txt"
}

if [ "$mode" = side ]; then
    rm -rf "$out"
    mkdir -p "$out"
    : > "$out/failed.txt"
    # Some tests compile Metal shaders, which needs Xcode's separate Metal Toolchain.
    xcrun -f metal > /dev/null 2>&1 || echo "No Metal Toolchain (those tests will fail). Get it with: xcodebuild -downloadComponent MetalToolchain"
    # The branch's own setup, up to its test list, keeping what it builds for the tests.
    {
        # The resolver test means a Mac with a current Mast: naming the installed one leaves its age out of it.
        sed -e "/^trap 'rm -rf/d" -e '/^for test_script in/,$d' \
            -e 's|^sh tools/tests/config-resolver\.sh$|HAYT_MAST_DIR=/Applications/Mast.app &|' tools/tests/run-host.sh
        # Only what that setup exports, not your whole environment.
        for v in $(sed -n 's/^ *export \([A-Z_][A-Z0-9_]*\)=.*/\1/p' tools/tests/run-host.sh) TMP; do
            printf 'printf "export %s=%%s\\n" "$(printf "%%q" "${%s-}" 2>/dev/null || echo "${%s-}")" >> "$BATCH_ENV"\n' "$v" "$v" "$v"
        done
    } > tools/tests/.batch-setup.sh
    if ! BATCH_ENV="$out/env.sh" env -u CARGO_TARGET_DIR bash tools/tests/.batch-setup.sh; then
        [ -n "$only" ] || exit 1
        # An old base can fail a test of something else in its setup; the branch's own checks still say something.
        echo "the setup of $branch failed; running its own checks without it"
        echo : > "$out/env.sh"
    fi
    . "$out/env.sh"
    export -f one
    export out
    for test in $tests; do
        timed "$test" || echo "$test"
    done | xargs -P 8 -I{} bash -c 'one "$1"' _ {}
    echo "failed while others ran (run again alone): $(tr '\n' ' ' < "$out/failed.txt")"
    echo "slowest tests: $(sort -rn "$out/times.txt" | head -8 | tr '\n' ';')"
    exit 0
fi

# alone: no setup left means it failed, so the whole of run-host.sh runs.
if [ ! -s "$out/env.sh" ]; then
    [ -z "$only" ] || { echo "error: the setup of $branch failed"; exit 1; }
    exec env -u CARGO_TARGET_DIR sh tools/tests/run-host.sh
fi
. "$out/env.sh"
again=$(cat "$out/failed.txt")
: > "$out/failed.txt"
for test in $tests; do
    if timed "$test" || echo "$again" | grep -qx "$test"; then
        echo "== $test"
        one "$test"
        if grep -qx "$test" "$out/failed.txt"; then
            echo "error: $test failed, last lines:"
            tail -20 "$out/$(basename "$test" .sh).log"
        fi
    fi
done
[ -z "${TMP-}" ] || case "$TMP" in */hayt-run-host.*) rm -rf "$TMP" ;; esac
[ ! -s "$out/failed.txt" ]

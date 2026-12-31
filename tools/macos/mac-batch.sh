#!/bin/sh
# Everything that needs a real Mac, in one run. It never starts the game.
# All at once, with more work queued than there are cores: the game translated and compiled from nothing, and the tests
# of the branches that have not run on a real chip. Tests that measure time, and any that failed, run one at a time after.
# Each part has its own log in ~/hayt-mac-batch/logs, and all of it goes to one file to send back.
#   sh tools/macos/mac-batch.sh ["/path/to/game.exe"]
set -u
repo=$(cd "$(dirname "$0")/../.." && pwd)
results="$HOME/hayt-mac-batch-results.txt"
logs="$HOME/hayt-mac-batch/logs"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# Ctrl-C has to stop the parts running in the background too.
trap 'trap "" TERM; kill 0; exit 130' INT TERM
unset CARGO_TARGET_DIR

exe=${1-}
if [ -z "$exe" ]; then
    printf 'Drag the game .exe here and press Return (or just Return to skip the game part): '
    # Without -r, the backslashes Terminal adds when a file is dragged in are undone.
    read exe || exe=
fi
if [ -n "$exe" ] && [ ! -f "$exe" ]; then
    echo "No file at: $exe (the game part is skipped)"
    exe=
fi
if [ -n "$exe" ]; then
    exe=$(cd "$(dirname "$exe")" && pwd)/$(basename "$exe")
fi
cd "$repo" || exit 1
mkdir -p "$logs"
rm -f "$logs"/*.log

say() { echo "$*" | tee -a "$results"; }

# part ID NAME command...   Runs a command into its own log, then adds it to the results in one piece.
# With show=1 the output is also printed while it runs.
part() {
    id=$1
    name=$2
    shift 2
    log="$logs/$id.log"
    echo ">>> started: $name"
    start=$(date +%s)
    if [ "${show:-0}" = 1 ]; then
        { "$@" 2>&1; echo $? > "$tmp/$id.rc"; } | tee "$log"
    else
        "$@" > "$log" 2>&1
        echo $? > "$tmp/$id.rc"
    fi
    rc=$(cat "$tmp/$id.rc")
    took=$(($(date +%s) - start))
    until mkdir "$tmp/lock" 2>/dev/null; do sleep 1; done
    {
        echo ""
        echo "=== $name"
        # The end of a long output is where errors and totals are.
        if [ "$rc" != 0 ]; then
            grep -m 40 'error' "$log" | sed "s|$HOME|~|g"
        fi
        tail -n 120 "$log" | sed "s|$HOME|~|g"
        echo "--- $name: exit $rc, $took s"
    } >> "$results"
    rmdir "$tmp/lock"
    echo ">>> finished: $name (exit $rc, $took s)"
    return "$rc"
}

begun=$(date +%s)
: > "$results"
say "hayt mac batch, $(date)"
say "commit $(git rev-parse --short HEAD 2>/dev/null)"
say "$(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) / 1073741824)) GB, macOS $(sw_vers -productVersion)"
# Keeps the Mac awake until this script ends.
caffeinate -i -w $$ &

branches="ab/everything ab/everything-risky ab/heap-compact ab/path-tracing"
# Toolchain and downloads first, one at a time, so that no build waits for another's.
cargo --version > /dev/null
cargo fetch -q
# shellcheck disable=SC2086
part get "download the branches" bash tools/macos/mac-batch-host-tests.sh prepare $branches

if [ -n "$exe" ]; then
    (
        # Without the release profile's whole-program step, which runs on one core: this build only compiles the game.
        part build-native "build native" env CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
            cargo build --release -p hayt-native || exit 1
        # A home of its own gives an empty object cache, so everything is compiled and nothing of yours is removed.
        mkdir -p "$tmp/home"
        show=1
        part compile "translate and compile the game from nothing, beside the tests (not started)" \
            env HOME="$tmp/home" ./target/release/hayt-native lift-dll "$exe" --out "$tmp/translate"
    ) &
    game=$!
fi

pids=
for branch in $branches; do
    part "${branch#ab/}" "tests of $branch, several at once" bash tools/macos/mac-batch-host-tests.sh side "$branch" &
    pids="$pids $!"
done
part contact "contact shadow and sun ray pipelines (ab/path-tracing)" \
    sh tools/macos/mac-batch-contact.sh "$HOME/hayt-mac-batch/scout/wt/path-tracing" &
pids="$pids $!"

for pid in $pids; do
    wait "$pid"
done
if [ -n "$exe" ]; then
    wait $game
    say "$(grep -E '^hayt-native: [0-9]+ s,' "$logs/compile.log" 2>/dev/null)"
else
    say ""
    say "=== game part skipped: no .exe given"
fi

# From here on, one thing at a time: the Mac is meant to be quiet.
echo ">>> now the tests that measure time, one at a time (low CPU is expected)"
for branch in $branches; do
    part "${branch#ab/}-alone" "tests of $branch that measure time or failed, one at a time" \
        bash tools/macos/mac-batch-host-tests.sh alone "$branch"
done

say ""
say "Done in $((($(date +%s) - begun) / 60)) minutes. Send back: $results"

#!/bin/sh
# Everything that needs a real Mac, in one run. It never starts the game.
# All at once, with more work queued than there are cores: the game translated and compiled from nothing, and the tests
# of the branches that have not run on a real chip. Tests that measure speed, and any that failed, run one at a time after.
# Each part has its own log in ~/hayt-mac-batch/logs, and all of it goes to one file to send back.
#   sh tools/macos/mac-batch.sh ["/path/to/game.exe"]
set -u
repo=$(cd "$(dirname "$0")/../.." && pwd)
results="$HOME/hayt-mac-batch-results.txt"
logs="$HOME/hayt-mac-batch/logs"
tmp=$(mktemp -d)
mkdir "$tmp/running"
load="$logs/load.txt"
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
    : > "$tmp/running/$id"
    start=$(date +%s)
    if [ "${show:-0}" = 1 ]; then
        { "$@" 2>&1; echo $? > "$tmp/$id.rc"; } | tee "$log"
    else
        "$@" > "$log" 2>&1
        echo $? > "$tmp/$id.rc"
    fi
    rc=$(cat "$tmp/$id.rc")
    rm -f "$tmp/running/$id"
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

# Every 5 s: how busy the processors are, memory pressure (1 is normal), swap, and the parts running.
cores=$(sysctl -n hw.ncpu)
(
    t=0
    while [ -d "$tmp/running" ]; do
        cpu=$(ps -A -o %cpu= 2>/dev/null | awk -v n="$cores" '{ s += $1 } END { printf "%d", s / n }')
        pressure=$(sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null)
        swap=$(sysctl -n vm.swapusage 2>/dev/null | sed 's/.*used = \([^ ]*\).*/\1/')
        echo "${t}s cpu ${cpu}% pressure ${pressure} swap ${swap} : $(ls "$tmp/running" 2>/dev/null | tr '\n' ' ')"
        t=$((t + 5))
        sleep 5
    done
) > "$load" &
sampler=$!

branches="ab/everything ab/everything-risky ab/heap-compact ab/path-tracing"
# Toolchain and downloads first, one at a time, so that no build waits for another's.
cargo --version > /dev/null
cargo fetch -q
# shellcheck disable=SC2086
part get "download the branches" bash tools/macos/mac-batch-host-tests.sh prepare $branches

if [ -n "$exe" ]; then
    (
        # The lighter whole-program step, on many cores: the full one runs mostly on one. Turning it off does not
        # link on macOS.
        part build-native "build native" env CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
            cargo build --release -p hayt-native || exit 1
        # A home of its own gives an empty object cache, so everything is compiled and nothing of yours is removed.
        # It is kept when this part fails, so that the next run only does what is left.
        home="$HOME/hayt-mac-batch/compile-home"
        mkdir -p "$home"
        show=1
        part compile "translate and compile the game from nothing, beside the tests (not started)" \
            env HOME="$home" ./target/release/hayt-native lift-dll "$exe" --out "$tmp/translate" || exit 1
        rm -rf "$HOME/hayt-mac-batch/compile-home"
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
    say "$(grep -E '^hayt-native: ([0-9]+ s,|slowest:)' "$logs/compile.log" 2>/dev/null)"
else
    say ""
    say "=== game part skipped: no .exe given"
fi

# From here on, one thing at a time: the Mac is meant to be quiet.
echo ">>> now the speed tests and any that failed, one at a time (low CPU is expected)"
for branch in $branches; do
    part "${branch#ab/}-alone" "tests of $branch that measure speed or failed, one at a time" \
        bash tools/macos/mac-batch-host-tests.sh alone "$branch"
done

kill "$sampler" 2>/dev/null
say ""
say "=== load every 5 s"
cat "$load" >> "$results"
say ""
say "Done in $((($(date +%s) - begun) / 60)) minutes. Send back: $results"

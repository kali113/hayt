#!/bin/sh
# Everything that needs a real Mac, in one run. It never starts the game.
# What can overlap runs at the same time: the game's translation and compile, the branch tests and the x3 checks.
# Anything that measures speed runs alone at the end. A test that failed while others ran is run again alone.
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
    printf 'Drag the game .exe here and press Return (or just Return to skip the game parts): '
    # Without -r, the backslashes Terminal adds when a file is dragged in are undone.
    read exe || exe=
fi
if [ -n "$exe" ] && [ ! -f "$exe" ]; then
    echo "No file at: $exe (the game parts are skipped)"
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

# Downloads together. The toolchain is installed first, so that two builds never install it at once.
cargo --version > /dev/null
part get-host "download: branch tests" bash tools/macos/mac-batch-host-tests.sh prepare &
d1=$!
part get-x3 "download: x3 checks" sh tools/macos/mac-batch-x3check.sh prepare &
d2=$!
part get-intersector "download: intersector check" sh tools/macos/mac-batch-intersector.sh prepare &
d3=$!
wait $d1; wait $d2; wait $d3

# The side builds get a part of the cores, so that the game's compile (which watches memory) keeps room.
side=$(($(sysctl -n hw.ncpu) / 3))
[ "$side" -ge 2 ] || side=2

# Lane 1: the branch tests. Lane 2: the x3 checks, then the intersector build.
(
    export CARGO_BUILD_JOBS=$side
    part host "Mac tests of the newest branches on a real chip" bash tools/macos/mac-batch-host-tests.sh
) &
lane1=$!
(
    export CARGO_BUILD_JOBS=$side
    part x3 "x3 frame generation checks on made-up pictures" sh tools/macos/mac-batch-x3check.sh
    part build-intersector "intersector check: build" sh tools/macos/mac-batch-intersector.sh build
) &
lane2=$!

# Lane 3, here: native, then the game.
native=./target/release/hayt-native
failed=
part build-native "build native" cargo build --release -p hayt-native
part build-bridge "build metal bridge" sh tools/macos/build-metal-bridge.sh target/metal none
part bridge-check "bridge check" "$native" bridge-check || failed="$failed bridge-check"
part draw-clear "draw on the graphics chip (clear)" "$native" proof-b || failed="$failed draw-clear"
part draw-triangle "draw on the graphics chip (triangle)" "$native" proof-b-draw --out "$tmp/proof.ppm" ||
    failed="$failed draw-triangle"
if [ -n "$exe" ]; then
    part imports "what the game needs that native lacks (exit 1 means something is missing)" \
        "$native" check-imports "$exe" --dll-dir "$(dirname "$exe")"
    show=1
    part translate "translate and compile the game (not started; timed while the tests ran)" \
        sh tools/macos/native-translate.sh "$exe"
    show=0
else
    say ""
    say "=== game parts skipped: no .exe given"
fi

echo ">>> waiting for the tests"
wait $lane1 || failed="$failed host"
wait $lane2
grep -q '^0$' "$tmp/x3.rc" 2>/dev/null || failed="$failed x3"

# From here on, one thing at a time.
for id in $failed; do
    case $id in
    bridge-check) part "$id-alone" "bridge check, again alone" "$native" bridge-check ;;
    draw-clear) part "$id-alone" "draw (clear), again alone" "$native" proof-b ;;
    draw-triangle) part "$id-alone" "draw (triangle), again alone" "$native" proof-b-draw --out "$tmp/proof.ppm" ;;
    host)
        branches=$(cat "$HOME/hayt-mac-batch/scout/failed.txt" 2>/dev/null)
        # shellcheck disable=SC2086
        part "$id-alone" "branch tests that failed, again alone" bash tools/macos/mac-batch-host-tests.sh $branches
        ;;
    x3) part "$id-alone" "x3 checks, again alone" sh tools/macos/mac-batch-x3check.sh ;;
    esac
done

part intersector "intersector speed (runs alone) and same answer on a made-up scene" \
    sh tools/macos/mac-batch-intersector.sh

if grep -q detile "$HOME/hayt-mac-batch/bcpack/result.txt" 2>/dev/null; then
    say ""
    say "=== speed timings skipped: already measured, in ~/hayt-mac-batch/bcpack/result.txt"
else
    part bcpack "BCPack texture unpacking and changed-byte compare speed (runs alone)" \
        bash tools/macos/mac-batch-bcpack.sh
fi

say ""
say "Done in $((($(date +%s) - begun) / 60)) minutes. Send back: $results"

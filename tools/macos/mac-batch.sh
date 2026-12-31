#!/bin/sh
# Everything that needs a real Mac, in one run. It never starts the game.
# Each part runs on its own, so one failing does not stop the rest, and all
# output goes to one file to send back.
#   sh tools/macos/mac-batch.sh ["/path/to/game.exe"]
set -u
repo=$(cd "$(dirname "$0")/../.." && pwd)
results="$HOME/hayt-mac-batch-results.txt"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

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

say() { echo "$*" | tee -a "$results"; }

# part NAME command...
part() {
    name=$1
    shift
    say ""
    say "=== $name"
    start=$(date +%s)
    { "$@" 2>&1; echo $? > "$tmp/rc"; } | tee "$tmp/out"
    # The end of a long output is where errors and totals are.
    if [ "$(cat "$tmp/rc")" != 0 ]; then
        grep -m 40 'error' "$tmp/out" | sed "s|$HOME|~|g" >> "$results"
    fi
    tail -n 120 "$tmp/out" | sed "s|$HOME|~|g" >> "$results"
    say "--- $name: exit $(cat "$tmp/rc"), $(($(date +%s) - start)) s"
}

: > "$results"
say "hayt mac batch, $(date)"
say "commit $(git rev-parse --short HEAD 2>/dev/null)"
say "$(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) / 1073741824)) GB, macOS $(sw_vers -productVersion)"

native=./target/release/hayt-native
part "build native" cargo build --release -p hayt-native
part "build metal bridge" sh tools/macos/build-metal-bridge.sh target/metal none
part "bridge check" "$native" bridge-check
part "draw on the graphics chip (clear)" "$native" proof-b
part "draw on the graphics chip (triangle)" "$native" proof-b-draw --out "$tmp/proof.ppm"

if [ -n "$exe" ]; then
    part "what the game needs that native lacks (exit 1 means something is missing)" \
        "$native" check-imports "$exe" --dll-dir "$(dirname "$exe")"
    part "translate and compile the game (not started)" sh tools/macos/native-translate.sh "$exe"
else
    say ""
    say "=== game parts skipped: no .exe given"
fi

if grep -q detile "$HOME/hayt-mac-batch/bcpack/result.txt" 2>/dev/null; then
    say ""
    say "=== speed timings skipped: already measured, in ~/hayt-mac-batch/bcpack/result.txt"
else
    part "BCPack texture unpacking and changed-byte compare speed (about 10 minutes)" \
        bash tools/macos/mac-batch-bcpack.sh
fi

part "intersector speed and same answer on a made-up scene (a few minutes)" \
    sh tools/macos/mac-batch-intersector.sh

part "x3 frame generation checks on made-up pictures (a few minutes)" \
    sh tools/macos/mac-batch-x3check.sh

part "Mac tests of the newest branches on a real chip (about 40 minutes)" \
    bash tools/macos/mac-batch-host-tests.sh

say ""
say "Done. Send back: $results"

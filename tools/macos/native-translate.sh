#!/bin/sh
# Translates and compiles a game's .exe for hayt-native and times it. It never
# starts the game. Finished files are kept, so a stopped run carries on.
#   sh tools/macos/native-translate.sh ["/path/to/game.exe"]
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
exe=${1-}
if [ -z "$exe" ]; then
    printf 'Drag the game .exe into this window, then press Return: '
    # Without -r, the backslashes Terminal adds when a file is dragged in are undone.
    read exe
fi
[ -f "$exe" ] || { echo "No file at: $exe" >&2; exit 1; }
exe=$(cd "$(dirname "$exe")" && pwd)/$(basename "$exe")

cd "$repo"
cargo build --release -p hayt-native

out="$HOME/hayt-native-translate"
log="$HOME/hayt-native-translate.log"
mkdir -p "$out"
start=$(date +%s)
# caffeinate keeps the Mac from sleeping while this runs.
if { caffeinate -i ./target/release/hayt-native lift-dll "$exe" --out "$out" 2>&1; echo "exit $?"; } | tee "$log" \
    && grep -q '^exit 0$' "$log"; then
    rm -rf "$out"
    result="finished"
else
    result="stopped with an error (generated files left in $out)"
fi
echo "$result after $(( ($(date +%s) - start) / 60 )) minutes" | tee -a "$log"
echo "Log: $log"
[ "$result" = finished ]

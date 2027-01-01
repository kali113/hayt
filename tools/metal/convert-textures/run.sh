#!/bin/sh
# Measures: textures converted once and loaded by Metal's fast loading (MTLIO), against today's untile and
# BCPack unpack: load time, processor time, size on disk. Never starts the game, uploads nothing, asks nothing.
# Needs Xcode Command Line Tools and rustup. A few minutes; uses every core and about 3 GB of disk, freed after.
set -eu
repo=$(cd "$(dirname "$0")/../../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
results="$HOME/hayt-convert-textures.txt"
cd "$repo"
xcrun clang -O3 -mcpu=native -fobjc-arc -Wall tools/metal/convert-textures/mtlio.m -o "$work/mtlio" \
    -framework Foundation -framework Metal -framework ImageIO -framework CoreGraphics
cargo build -q --release -p hayt-formats --example convert_today
# Through a file, not a pipe, so a failure stops the script.
"$work/mtlio" "$work" > "$work/out.txt" || { cat "$work/out.txt"; exit 1; }
cat "$work/out.txt"
target/release/examples/convert_today "$work" > "$work/today.txt"
cat "$work/today.txt"
cat "$work/out.txt" "$work/today.txt" > "$results"
echo
echo "Saved to $results"

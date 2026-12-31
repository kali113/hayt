#!/bin/sh
# The x3 frame generation's settle step and car passes on made-up pictures, on a real chip (branch ab/x3-combined).
# Needs Xcode Command Line Tools and Rust. A few minutes. Never starts the game.
set -eu
d="$HOME/hayt-mac-batch/x3check"
mkdir -p "$d"
cd "$d"
[ -d hayt ] || git clone -q https://github.com/kali113/hayt hayt
git -C hayt fetch -q origin ab/x3-combined
# `prepare` only downloads.
[ "${1-}" = prepare ] && exit 0
git -C hayt checkout -q --detach FETCH_HEAD
if (cd hayt && env -u CARGO_TARGET_DIR sh tools/tests/fg-settle.sh) > "$d/result.txt" 2>&1; then
    grep -E "car |checks passed|fg-settle" "$d/result.txt"
else
    echo FAILED
    tail -25 "$d/result.txt"
    exit 1
fi
